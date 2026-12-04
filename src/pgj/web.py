"""PGJ V3 FastAPI backend: collector-compatible ingress + teacher review workbench."""

from __future__ import annotations

import base64
import json
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answer_key import CurriculumCatalog, render_teacher_review_markdown, validate_answer_key
from .drafter import draft_answer_key_from_blank_page, materialize_question_figures
from .service import build_exception_list
from .storage import PGJStore
from .visual_audit import locate_question_and_exceptions, render_highlighted_question_crop
from .vlm import VLMClient
from .worker import GradingWorker

SESSION_COOKIE = "pgj_session"
UI_HTML_PATH = Path(__file__).parent / "ui.html"


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class CaptureEventBody(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    captured_at: str = Field(min_length=1, max_length=64)
    roster_sha256: str = ""
    original: str
    pages: list[str] = Field(default_factory=list)


class OverrideBody(BaseModel):
    verdict: Literal["correct", "incorrect"]
    note: str = Field(default="", max_length=500)


class BatchOverrideItem(BaseModel):
    submission_id: str
    field_id: str


class BatchOverrideBody(BaseModel):
    items: list[BatchOverrideItem]
    verdict: Literal["correct", "incorrect"]
    note: str = Field(default="", max_length=500)


class AnswerKeyApproveBody(BaseModel):
    answer_key: dict[str, Any]
    approve: bool = False


def _effective_runs_with_overrides(subs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return shallow run copies with teacher_verdict overrides applied so top KPIs stay live."""
    effective: list[dict[str, Any]] = []
    for s in subs:
        run = s["run"]
        ovs = s.get("overrides") or {}
        if not ovs:
            effective.append(run)
            continue
        recs = {}
        for fid, rec in run["records"].items():
            if fid in ovs:
                recs[fid] = {**rec, "verdict": ovs[fid]["teacher_verdict"]}
            else:
                recs[fid] = rec
        effective.append({**run, "records": recs})
    return effective


def create_app(
    data_dir: Path | str = "data/runtime",
    *,
    vlm_client_factory: Any = None,
    enable_worker: bool = True,
) -> FastAPI:
    store = PGJStore(Path(data_dir))

    def get_vlm() -> VLMClient:
        if vlm_client_factory is not None:
            return vlm_client_factory()
        return VLMClient()

    worker = GradingWorker(store, get_vlm)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_worker:
            worker.start()
        try:
            yield
        finally:
            if enable_worker:
                worker.stop()

    app = FastAPI(title="PGJ V3", version="3.0.0", lifespan=lifespan)
    app.state.store = store
    app.state.worker = worker

    def require_teacher(request: Request) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE)
        teacher = store.get_teacher_by_session(token)
        if not teacher:
            raise HTTPException(status_code=401, detail="未登录或会话已过期")
        return teacher

    def require_device(request: Request) -> dict[str, Any]:
        auth = request.headers.get("Authorization", "")
        raw_token = auth[7:].strip() if auth.startswith("Bearer ") else ""
        grant = store.verify_device_token(raw_token)
        if not grant:
            raise HTTPException(status_code=401, detail="采集设备凭证无效或已撤销")
        return grant

    # --- Health & UI ---
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": "3.0.0", "mode": "pgj-v3"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    # --- Teacher Auth (compatible with legacy /api/auth/*) ---
    @app.post("/api/auth/login")
    def login(body: LoginBody, response: Response) -> dict[str, Any]:
        teacher = store.authenticate_teacher(body.username, body.password)
        if not teacher:
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        token = store.create_session(teacher["id"])
        response.set_cookie(
            key=SESSION_COOKIE,
            value=token,
            httponly=True,
            samesite="lax",
            path="/",
        )
        return {"teacher": teacher}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, Any]:
        store.delete_session(request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    def me(request: Request) -> dict[str, Any]:
        return {"teacher": require_teacher(request)}

    # --- Legacy Collector Compatible Routes (/api/capture-device/*) ---
    @app.get("/api/capture-device/roster")
    def device_roster(request: Request) -> list[dict[str, Any]]:
        grant = require_device(request)
        return [store.get_class_roster(grant["class_id"])]

    @app.post("/api/capture-device/events")
    def device_accept_event(body: CaptureEventBody, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        try:
            orig_bytes = base64.b64decode(body.original, validate=True)
            page_bytes = [base64.b64decode(p, validate=True) for p in body.pages]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="照片 Base64 编码无效") from exc
        res = store.record_capture_event(
            event_id=body.event_id,
            teacher_id=grant["teacher_id"],
            class_id=grant["class_id"],
            device_id=grant["device_id"],
            captured_at=body.captured_at,
            roster_sha256=body.roster_sha256,
            original_bytes=orig_bytes,
            page_bytes_list=page_bytes,
        )
        if not res["duplicate"]:
            worker.wake()
        return res

    @app.get("/api/capture-device/events/{identifier}")
    def device_event_status(identifier: str, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        ev = store.get_capture_event(identifier, class_id=grant["class_id"])
        if not ev:
            raise HTTPException(status_code=404, detail="采集事件不存在")
        return ev

    @app.get("/api/capture-device/updates")
    def device_updates(request: Request, after: int = 0, source_entry: bool = False) -> dict[str, Any]:
        grant = require_device(request)
        return store.list_capture_updates(class_id=grant["class_id"], after=after)

    @app.get("/api/capture-device/feedback")
    def device_feedback(request: Request) -> dict[str, Any]:
        grant = require_device(request)
        return {"class_id": grant["class_id"], "assignments": []}

    @app.get("/api/capture-device/cleanup")
    def device_cleanup(request: Request) -> dict[str, Any]:
        require_device(request)
        return {"items": []}

    @app.get("/api/capture-device/ota")
    def device_ota(request: Request) -> dict[str, Any]:
        require_device(request)
        return {"available": False, "version": None}

    @app.post("/api/capture-device/ota/report")
    def device_ota_report(request: Request) -> dict[str, Any]:
        require_device(request)
        return {"ok": True}

    # --- Teacher: Classes & Summary ---
    @app.get("/api/classes")
    def list_classes(request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        return {"classes": store.list_classes_for_teacher(teacher["id"])}

    @app.get("/api/classes/{class_id}/summary")
    def class_summary(class_id: str, request: Request, page: int | None = None) -> dict[str, Any]:
        teacher = require_teacher(request)
        allowed = {c["id"] for c in store.list_classes_for_teacher(teacher["id"])}
        if class_id not in allowed:
            raise HTTPException(status_code=403, detail="无权查看该班级")
        subs = store.list_submissions_for_teacher(teacher["id"], class_id=class_id, page=page)
        exc = build_exception_list(_effective_runs_with_overrides(subs))
        cat = CurriculumCatalog.load("curriculum-g2a.json")

        # Per-page, per-field, and per-student statistics
        students_map = store.get_students_map(teacher["id"])
        page_stats: dict[int, dict[str, Any]] = {}
        student_agg: dict[str, dict[str, Any]] = {}
        field_totals: Counter[tuple[int, str]] = Counter()
        field_errors: Counter[tuple[int, str]] = Counter()
        field_uncertain: Counter[tuple[int, str]] = Counter()
        field_wrong_literals: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
        field_meta: dict[tuple[int, str], dict[str, Any]] = {}
        sample_error_sub: dict[tuple[int, str], str] = {}
        kp_errors: Counter[str] = Counter()
        comp_errors: Counter[str] = Counter()

        ak_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
        for sub in subs:
            pg = int(sub["page"])
            wb = sub["workbook_id"]
            if (wb, pg) not in ak_cache:
                ak_cache[(wb, pg)] = store.get_answer_key(wb, pg)
            ak = ak_cache[(wb, pg)]
            if ak:
                rule_by_fid = {fid: r for r in ak.get("rules", []) for fid in r["field_ids"]}
                for q_idx, q in enumerate(ak.get("questions", []), start=1):
                    q_display = q.get("title") or f"第{q_idx}题"
                    for f in q.get("fields", []):
                        fid = f["field_id"]
                        r = rule_by_fid.get(fid, {})
                        plabel = f.get("prompt_label") or str(r.get("basis", ""))[:50]
                        qtext = f"第{pg}页 {q_display}：{plabel}" if plabel else f"第{pg}页 {q_display}"
                        field_meta.setdefault(
                            (pg, fid),
                            {
                                "question_id": q["question_id"],
                                "question_title": q_display,
                                "prompt_label": plabel,
                                "question_text": qtext,
                                "expected": str(r.get("expected", "")) if r.get("kind") == "integer" else (
                                    "/".join(str(x) for x in r.get("accepted", [])) if r.get("kind") == "choice" else ""
                                ),
                                "knowledge_ids": list(r.get("knowledge_ids", [])),
                                "competency_ids": list(r.get("competency_ids", [])),
                            },
                        )

            stu_key = sub["student_id"] or sub["id"]
            stu_info = students_map.get(stu_key, {"number": "", "name": stu_key, "label": stu_key})
            sa = student_agg.setdefault(
                stu_key,
                {
                    "student_id": stu_key,
                    "student_number": stu_info["number"],
                    "student_name": stu_info["name"],
                    "student_label": stu_info["label"],
                    "pages_count": 0,
                    "clean_pages": 0,
                    "total_fields": 0,
                    "incorrect_fields": 0,
                    "uncertain_fields": 0,
                    "wrong_questions": [],
                    "weak_kps": Counter(),
                },
            )
            sa["pages_count"] += 1

            ps = page_stats.setdefault(
                pg,
                {"page": pg, "submissions": 0, "clean": 0, "incorrect_fields": 0, "uncertain_fields": 0, "total_fields": 0},
            )
            ps["submissions"] += 1
            ovs = sub["overrides"]
            sub_has_exc = False
            for fid, rec in sub["run"]["records"].items():
                if rec["status"] == "blank":
                    continue
                ps["total_fields"] += 1
                sa["total_fields"] += 1
                field_totals[(pg, fid)] += 1
                eff_verdict = ovs[fid]["teacher_verdict"] if fid in ovs else rec["verdict"]
                meta = field_meta.get((pg, fid), {})
                rec_kps = rec.get("knowledge_ids") or meta.get("knowledge_ids", [])
                rec_comps = rec.get("competency_ids") or meta.get("competency_ids", [])
                if eff_verdict == "incorrect":
                    sub_has_exc = True
                    ps["incorrect_fields"] += 1
                    sa["incorrect_fields"] += 1
                    sa["wrong_questions"].append(meta.get("question_text", f"第{pg}页"))
                    field_errors[(pg, fid)] += 1
                    sample_error_sub.setdefault((pg, fid), sub["id"])
                    lit = str(rec.get("literal", "")).strip() or "(空)"
                    field_wrong_literals[(pg, fid)][lit] += 1
                    for kp in rec_kps:
                        kp_errors[kp] += 1
                        sa["weak_kps"][cat.knowledge.get(kp, kp)] += 1
                    for cp in rec_comps:
                        comp_errors[cp] += 1
                elif eff_verdict == "uncertain":
                    sub_has_exc = True
                    ps["uncertain_fields"] += 1
                    sa["uncertain_fields"] += 1
                    field_uncertain[(pg, fid)] += 1
            if not sub_has_exc:
                ps["clean"] += 1
                sa["clean_pages"] += 1

        # Build index of all graded fields by knowledge / competency for related-question lookup
        fields_by_tag: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for key, meta in field_meta.items():
            if field_totals[key] == 0:
                continue
            for kp in meta.get("knowledge_ids", []):
                fields_by_tag[kp].append(key)
            for cp in meta.get("competency_ids", []):
                fields_by_tag[cp].append(key)

        top_error_fields = []
        for (pg, fid), err_cnt in field_errors.most_common(15):
            den = field_totals[(pg, fid)]
            meta = field_meta.get((pg, fid), {})
            kps = meta.get("knowledge_ids", [])
            comps = meta.get("competency_ids", [])
            samples = [
                f"{lit}（{cnt}人）" for lit, cnt in field_wrong_literals[(pg, fid)].most_common(3)
            ]

            # Find related questions sharing same knowledge point or competency
            rel_candidates: dict[tuple[int, str], set[str]] = defaultdict(set)
            for kp in kps:
                for other_key in fields_by_tag.get(kp, []):
                    if other_key != (pg, fid):
                        rel_candidates[other_key].add(cat.knowledge.get(kp, kp))
            for cp in comps:
                for other_key in fields_by_tag.get(cp, []):
                    if other_key != (pg, fid):
                        rel_candidates[other_key].add(cat.competencies.get(cp, cp))

            related_questions = []
            for other_key, shared in rel_candidates.items():
                o_den = field_totals[other_key]
                o_err = field_errors[other_key]
                o_meta = field_meta.get(other_key, {})
                related_questions.append(
                    {
                        "page": other_key[0],
                        "field_id": other_key[1],
                        "question_text": o_meta.get("question_text", f"第{other_key[0]}页·{other_key[1]}"),
                        "error_count": o_err,
                        "denominator": o_den,
                        "error_rate": round(o_err / o_den, 4) if o_den else 0.0,
                        "shared_tags": sorted(shared),
                    }
                )
            related_questions.sort(key=lambda x: (-x["error_rate"], -x["error_count"], x["page"], x["field_id"]))

            sub_id = sample_error_sub.get((pg, fid))
            qid = meta.get("question_id", "")
            top_error_fields.append(
                {
                    "page": pg,
                    "field_id": fid,
                    "field": f"P{pg}·{fid}",
                    "question_id": qid,
                    "prompt_label": meta.get("prompt_label", ""),
                    "question_text": meta.get("question_text", f"第{pg}页·{fid}"),
                    "expected": meta.get("expected", ""),
                    "count": err_cnt,
                    "denominator": den,
                    "error_rate": round(err_cnt / den, 4) if den else 0.0,
                    "uncertain_count": field_uncertain[(pg, fid)],
                    "typical_wrong_answers": samples,
                    "knowledge_tags": [{"id": k, "title": cat.knowledge.get(k, k)} for k in kps],
                    "competency_tags": [{"id": c, "title": cat.competencies.get(c, c)} for c in comps],
                    "sample_highlight_url": f"/api/submissions/{sub_id}/highlight/{qid}" if sub_id and qid else None,
                    "related_questions": related_questions[:4],
                }
            )

        top_error_knowledge = [
            {"knowledge_id": k, "title": cat.knowledge.get(k, k), "count": v}
            for k, v in kp_errors.most_common(10)
        ]
        top_error_competencies = [
            {"competency_id": c, "title": cat.competencies.get(c, c), "count": v}
            for c, v in comp_errors.most_common(10)
        ]

        student_stats = []
        for sa in student_agg.values():
            tot = sa["total_fields"]
            ok_cnt = max(0, tot - sa["incorrect_fields"] - sa["uncertain_fields"])
            student_stats.append(
                {
                    "student_id": sa["student_id"],
                    "student_number": sa["student_number"],
                    "student_name": sa["student_name"],
                    "student_label": sa["student_label"],
                    "pages_count": sa["pages_count"],
                    "clean_pages": sa["clean_pages"],
                    "total_fields": tot,
                    "incorrect_fields": sa["incorrect_fields"],
                    "uncertain_fields": sa["uncertain_fields"],
                    "accuracy": round(ok_cnt / tot, 4) if tot else 1.0,
                    "wrong_questions": sa["wrong_questions"][:3],
                    "weak_knowledge": [k for k, _ in sa["weak_kps"].most_common(3)],
                }
            )
        student_stats.sort(key=lambda x: (-x["incorrect_fields"], -x["uncertain_fields"], x["student_number"] or x["student_label"]))

        return {
            "class_id": class_id,
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "page_stats": [page_stats[p] for p in sorted(page_stats)],
            "top_error_fields": top_error_fields,
            "top_error_knowledge": top_error_knowledge,
            "top_error_competencies": top_error_competencies,
            "student_stats": student_stats,
        }

    # --- Teacher: Answer Keys (AI draft + text review, never auto-approved) ---
    @app.get("/api/answer-keys")
    def list_answer_keys(request: Request, workbook_id: str | None = None) -> dict[str, Any]:
        require_teacher(request)
        return {"answer_keys": store.list_answer_keys(workbook_id=workbook_id)}

    @app.get("/api/answer-keys/{page}")
    def get_answer_key(page: int, request: Request, workbook_id: str = "WB-G2A-2025") -> dict[str, Any]:
        require_teacher(request)
        ak = store.get_answer_key(workbook_id, page)
        if not ak:
            raise HTTPException(status_code=404, detail="答案表不存在")
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        blank_sha = ak.get("blank_photo_sha256") or ak.get("draft_meta", {}).get("source_sha256")
        has_blank = bool(blank_sha and store.photo_path(str(blank_sha)).is_file())
        return {
            "answer_key": ak,
            "review_markdown": render_teacher_review_markdown(ak, catalog=cat),
            "catalog": {"knowledge": cat.knowledge, "competencies": cat.competencies},
            "blank_image_url": f"/api/answer-keys/{page}/blank-image?workbook_id={workbook_id}" if has_blank else None,
        }

    @app.get("/api/answer-keys/{page}/blank-image")
    def get_answer_key_blank_image(
        page: int,
        request: Request,
        workbook_id: str = "WB-G2A-2025",
    ) -> Response:
        require_teacher(request)
        ak = store.get_answer_key(workbook_id, page)
        if not ak:
            raise HTTPException(status_code=404, detail="答案表不存在")
        blank_sha = ak.get("blank_photo_sha256") or ak.get("draft_meta", {}).get("source_sha256")
        if not blank_sha:
            raise HTTPException(status_code=404, detail="未关联空白原页图")
        p = store.photo_path(str(blank_sha))
        if not p.is_file():
            raise HTTPException(status_code=404, detail="空白原页图文件缺失")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/answer-keys/figures/{figure_sha}.jpg")
    def get_answer_key_figure(figure_sha: str, request: Request) -> Response:
        require_teacher(request)
        if not figure_sha.isalnum() or len(figure_sha) > 80:
            raise HTTPException(status_code=400, detail="配图标识无效")
        p = store.photo_path(figure_sha)
        if not p.is_file():
            raise HTTPException(status_code=404, detail="原题配图不存在")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/answer-keys/draft")
    async def draft_answer_key(
        request: Request,
        page: int = Form(...),
        workbook_id: str = Form("WB-G2A-2025"),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        require_teacher(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=422, detail="上传文件为空")
        blank_sha, saved_path = store.store_photo_bytes(raw)
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        drafter_vlm = vlm_client_factory() if vlm_client_factory else VLMClient.for_drafter()
        ak, errors = draft_answer_key_from_blank_page(
            drafter_vlm, saved_path, page=page, workbook_id=workbook_id, catalog=cat
        )
        ak["blank_photo_sha256"] = blank_sha
        materialize_question_figures(saved_path, ak, store)
        # Always saved as draft; teacher must explicitly review and approve
        ak["status"] = "draft"
        store.save_answer_key(ak, approved_by=None)
        return {
            "answer_key": ak,
            "validation_errors": errors,
            "review_markdown": render_teacher_review_markdown(ak, catalog=cat),
        }

    @app.put("/api/answer-keys/{page}")
    def update_or_approve_answer_key(
        page: int,
        body: AnswerKeyApproveBody,
        request: Request,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        ak = dict(body.answer_key)
        ak["page"] = page
        ak["status"] = "teacher_approved" if body.approve else "draft"
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        errors = validate_answer_key(ak, catalog=cat)
        if errors:
            raise HTTPException(status_code=422, detail={"validation_errors": errors})
        store.save_answer_key(ak, approved_by=teacher["username"] if body.approve else None)
        return {"answer_key": ak, "status": ak["status"]}

    # --- Teacher: Centralized Exception Review (Grouped by page -> question -> field order) ---
    @app.get("/api/review/exceptions")
    def review_exceptions(
        request: Request,
        class_id: str | None = None,
        page: int | None = None,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        subs = store.list_submissions_for_teacher(teacher["id"], class_id=class_id, page=page)
        exc = build_exception_list(_effective_runs_with_overrides(subs))

        # Build field ordering and rubric info per (workbook_id, page)
        students_map = store.get_students_map(teacher["id"])
        ak_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
        cards: list[dict[str, Any]] = []
        grouped_by_field: dict[tuple[int, int, int, str, str], dict[str, Any]] = {}

        for sub in subs:
            wb, pg = sub["workbook_id"], int(sub["page"])
            if (wb, pg) not in ak_cache:
                ak_cache[(wb, pg)] = store.get_answer_key(wb, pg)
            ak = ak_cache[(wb, pg)]
            stu_key = sub["student_id"] or sub["id"]
            stu_label = students_map.get(stu_key, {}).get("label") or stu_key

            fid_info: dict[str, dict[str, Any]] = {}
            if ak:
                rule_by_fid = {fid: r for r in ak.get("rules", []) for fid in r["field_ids"]}
                for q_idx, q in enumerate(ak.get("questions", [])):
                    q_display = q.get("title") or f"第 {q_idx + 1} 题"
                    for f_idx, f in enumerate(q.get("fields", [])):
                        fid = f["field_id"]
                        r = rule_by_fid.get(fid, {})
                        expected_text = (
                            f"{r.get('expected')}（{r.get('basis', '')}）"
                            if r.get("kind") == "integer"
                            else (
                                f"{' / '.join(str(x) for x in r.get('accepted', []))}（{r.get('basis', '')}）"
                                if r.get("kind") == "choice"
                                else str(r.get("basis", ""))
                            )
                        )
                        fid_info[fid] = {
                            "q_idx": q_idx,
                            "f_idx": f_idx,
                            "question_id": q["question_id"],
                            "question_title": q_display,
                            "prompt_label": f.get("prompt_label", ""),
                            "expected_text": expected_text,
                        }

            grouped_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for fid, rec in sub["run"]["records"].items():
                if rec["status"] == "blank":
                    continue
                if rec["verdict"] in ("uncertain", "incorrect"):
                    info = fid_info.get(
                        fid,
                        {
                            "q_idx": 999,
                            "f_idx": 999,
                            "question_id": "page",
                            "question_title": f"第 {pg} 页",
                            "prompt_label": "",
                            "expected_text": "",
                        },
                    )
                    ov = sub["overrides"].get(fid)
                    eff_state = ov["teacher_verdict"] if ov else rec["verdict"]
                    hl_url = f"/api/submissions/{sub['id']}/highlight/{info['question_id']}?field_id={fid}&state={eff_state}&mode=focus"
                    q_hl_url = f"/api/submissions/{sub['id']}/highlight/{info['question_id']}?field_id={fid}&state={eff_state}&mode=question"
                    item = {
                        "submission_id": sub["id"],
                        "student_id": sub["student_id"],
                        "student_label": stu_label,
                        "page": pg,
                        "question_id": info["question_id"],
                        "question_title": info["question_title"],
                        "field_id": fid,
                        "prompt_label": info["prompt_label"],
                        "expected_text": info["expected_text"],
                        "status": rec["status"],
                        "literal": rec["literal"],
                        "machine_verdict": rec["verdict"],
                        "effective_verdict": eff_state,
                        "reason": rec["reason"],
                        "teacher_verdict": ov["teacher_verdict"] if ov else None,
                        "teacher_note": ov["teacher_note"] if ov else "",
                        "highlight_url": hl_url,
                        "question_highlight_url": q_hl_url,
                        "full_photo_url": f"/api/submissions/{sub['id']}/photo",
                    }
                    grouped_sub[info["question_id"]].append(item)

                    gkey = (pg, info["q_idx"], info["f_idx"], info["question_id"], fid)
                    if gkey not in grouped_by_field:
                        grouped_by_field[gkey] = {
                            "page": pg,
                            "question_id": info["question_id"],
                            "question_title": info["question_title"],
                            "field_id": fid,
                            "prompt_label": info["prompt_label"],
                            "expected_text": info["expected_text"],
                            "items": [],
                        }
                    grouped_by_field[gkey]["items"].append(item)

            for qid, items in grouped_sub.items():
                cards.append(
                    {
                        "submission_id": sub["id"],
                        "class_id": sub["class_id"],
                        "student_id": sub["student_id"],
                        "student_label": stu_label,
                        "page": pg,
                        "question_id": qid,
                        "question_title": items[0]["question_title"],
                        "highlight_url": items[0]["highlight_url"],
                        "full_photo_url": f"/api/submissions/{sub['id']}/photo",
                        "fields": items,
                    }
                )

        # Sort groups strictly in workbook order: page -> question -> field
        ordered_groups = []
        for gkey in sorted(grouped_by_field.keys()):
            g = grouped_by_field[gkey]
            g["items"].sort(key=lambda x: x["student_label"])
            ordered_groups.append(g)

        return {
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "groups": ordered_groups,
            "cards": cards,
        }

    @app.post("/api/review/batch-override")
    def batch_override_fields(body: BatchOverrideBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        updated = 0
        for item in body.items:
            sub = store.get_submission(item.submission_id, teacher_id=teacher["id"])
            if not sub or item.field_id not in sub["run"]["records"]:
                continue
            store.save_field_override(
                submission_id=item.submission_id,
                field_id=item.field_id,
                teacher_verdict=body.verdict,
                teacher_note=body.note,
                reviewed_by=teacher["username"],
            )
            updated += 1
        return {"updated": updated, "verdict": body.verdict}

    @app.get("/api/submissions/{submission_id}/photo")
    def submission_photo(submission_id: str, request: Request) -> Response:
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"])
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        p = store.photo_path(sub["photo_sha256"])
        if not p.is_file():
            raise HTTPException(status_code=404, detail="原图文件缺失")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/submissions/{submission_id}/highlight/{question_id}")
    def submission_highlight(
        submission_id: str,
        question_id: str,
        request: Request,
        field_id: str | None = None,
        state: str | None = None,
        mode: str | None = None,
    ) -> Response:
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"])
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        photo = store.photo_path(sub["photo_sha256"])
        if not photo.is_file():
            raise HTTPException(status_code=404, detail="原图文件缺失")

        ak = store.get_answer_key(sub["workbook_id"], sub["page"])
        qtitle = ""
        targets: list[dict[str, str]] = []
        field_states: dict[str, str] = {}
        if ak:
            q = next((x for x in ak.get("questions", []) if x["question_id"] == question_id), None)
            if q:
                qtitle = q.get("title", "")
                for f in q.get("fields", []):
                    fid = f["field_id"]
                    rec = sub["run"]["records"].get(fid)
                    if rec and rec["verdict"] in ("uncertain", "incorrect"):
                        ov = sub["overrides"].get(fid)
                        eff = ov["teacher_verdict"] if ov else rec["verdict"]
                        field_states[fid] = eff
                        targets.append(
                            {
                                "field_id": fid,
                                "prompt_label": f.get("prompt_label", ""),
                                "literal": rec.get("literal", ""),
                            }
                        )

        if not targets:
            return Response(photo.read_bytes(), media_type="image/jpeg")

        boxes_cache = store.data_dir / "highlights" / f"{submission_id}_{question_id}_boxes.json"
        boxes: dict[str, Any] | None = None
        if boxes_cache.is_file():
            try:
                boxes = json.loads(boxes_cache.read_text(encoding="utf-8"))
            except Exception:
                boxes = None

        if boxes is None:
            try:
                boxes, _ = locate_question_and_exceptions(
                    get_vlm(),
                    photo,
                    question_id=question_id,
                    question_title=qtitle,
                    targets=targets,
                )
                boxes_cache.write_text(json.dumps(boxes, ensure_ascii=False), encoding="utf-8")
            except Exception:
                return Response(photo.read_bytes(), media_type="image/jpeg")

        focus_to_draw = boxes.get("focus_boxes") or {}
        if field_id and field_id in focus_to_draw:
            focus_to_draw = {field_id: focus_to_draw[field_id]}
        if field_id and state in ("correct", "incorrect", "uncertain"):
            field_states[field_id] = state

        eff_mode = mode if mode in ("focus", "question") else ("focus" if field_id else "question")
        rendered = render_highlighted_question_crop(
            photo,
            question_box=boxes.get("question_box"),
            focus_boxes=focus_to_draw,
            field_states=field_states,
            default_state=state if state in ("correct", "incorrect", "uncertain") else "incorrect",
            mode=eff_mode,
        )
        return Response(rendered, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/submissions/{submission_id}/fields/{field_id}/override")
    def override_field(
        submission_id: str,
        field_id: str,
        body: OverrideBody,
        request: Request,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"])
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        if field_id not in sub["run"]["records"]:
            raise HTTPException(status_code=404, detail="空号不存在")
        return store.save_field_override(
            submission_id=submission_id,
            field_id=field_id,
            teacher_verdict=body.verdict,
            teacher_note=body.note,
            reviewed_by=teacher["username"],
        )

    return app

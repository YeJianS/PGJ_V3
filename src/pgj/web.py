"""PGJ V3 FastAPI backend: collector-compatible ingress + teacher review workbench."""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answer_key import CurriculumCatalog, render_teacher_review_markdown, validate_answer_key
from .drafter import draft_answer_key_from_blank_page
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


class AnswerKeyApproveBody(BaseModel):
    answer_key: dict[str, Any]
    approve: bool = False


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
        runs = [s["run"] for s in subs]
        exc = build_exception_list(runs)

        kp_errors: Counter[str] = Counter()
        field_errors: Counter[str] = Counter()
        for sub in subs:
            ovs = sub["overrides"]
            for fid, rec in sub["run"]["records"].items():
                eff_verdict = ovs[fid]["teacher_verdict"] if fid in ovs else rec["verdict"]
                if eff_verdict == "incorrect":
                    field_errors[f"P{sub['page']}·{fid}"] += 1
                    for kp in rec.get("knowledge_ids", []):
                        kp_errors[kp] += 1

        return {
            "class_id": class_id,
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "top_error_fields": [{"field": k, "count": v} for k, v in field_errors.most_common(10)],
            "top_error_knowledge": [{"knowledge_id": k, "count": v} for k, v in kp_errors.most_common(10)],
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
        return {"answer_key": ak, "review_markdown": render_teacher_review_markdown(ak, catalog=cat)}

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
        _, saved_path = store.store_photo_bytes(raw)
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        ak, errors = draft_answer_key_from_blank_page(
            get_vlm(), saved_path, page=page, workbook_id=workbook_id, catalog=cat
        )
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

    # --- Teacher: Centralized Exception Review (Question crop + red focus box + 1-click override) ---
    @app.get("/api/review/exceptions")
    def review_exceptions(
        request: Request,
        class_id: str | None = None,
        page: int | None = None,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        subs = store.list_submissions_for_teacher(teacher["id"], class_id=class_id, page=page)
        runs = [s["run"] for s in subs]
        exc = build_exception_list(runs)

        cards: list[dict[str, Any]] = []
        for sub in subs:
            ak = store.get_answer_key(sub["workbook_id"], sub["page"])
            fid_to_q: dict[str, tuple[str, str, str]] = {}
            if ak:
                for q in ak.get("questions", []):
                    for f in q.get("fields", []):
                        fid_to_q[f["field_id"]] = (
                            q["question_id"],
                            q.get("title", ""),
                            f.get("prompt_label", ""),
                        )

            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for fid, rec in sub["run"]["records"].items():
                if rec["status"] == "blank":
                    continue
                if rec["verdict"] in ("uncertain", "incorrect"):
                    qid, qtitle, plabel = fid_to_q.get(fid, ("page", "", ""))
                    ov = sub["overrides"].get(fid)
                    grouped[qid].append(
                        {
                            "field_id": fid,
                            "prompt_label": plabel,
                            "question_title": qtitle,
                            "status": rec["status"],
                            "literal": rec["literal"],
                            "machine_verdict": rec["verdict"],
                            "reason": rec["reason"],
                            "teacher_verdict": ov["teacher_verdict"] if ov else None,
                            "teacher_note": ov["teacher_note"] if ov else "",
                        }
                    )

            for qid, items in grouped.items():
                cards.append(
                    {
                        "submission_id": sub["id"],
                        "class_id": sub["class_id"],
                        "student_id": sub["student_id"],
                        "page": sub["page"],
                        "question_id": qid,
                        "question_title": items[0]["question_title"],
                        "highlight_url": f"/api/submissions/{sub['id']}/highlight/{qid}",
                        "full_photo_url": f"/api/submissions/{sub['id']}/photo",
                        "fields": items,
                    }
                )

        return {
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "cards": cards,
        }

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
    def submission_highlight(submission_id: str, question_id: str, request: Request) -> Response:
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"])
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        photo = store.photo_path(sub["photo_sha256"])
        if not photo.is_file():
            raise HTTPException(status_code=404, detail="原图文件缺失")

        cache_path = store.data_dir / "highlights" / f"{submission_id}_{question_id}.jpg"
        if cache_path.is_file():
            return Response(cache_path.read_bytes(), media_type="image/jpeg")

        ak = store.get_answer_key(sub["workbook_id"], sub["page"])
        qtitle = ""
        targets: list[dict[str, str]] = []
        if ak:
            q = next((x for x in ak.get("questions", []) if x["question_id"] == question_id), None)
            if q:
                qtitle = q.get("title", "")
                for f in q.get("fields", []):
                    fid = f["field_id"]
                    rec = sub["run"]["records"].get(fid)
                    if rec and rec["verdict"] in ("uncertain", "incorrect"):
                        targets.append(
                            {
                                "field_id": fid,
                                "prompt_label": f.get("prompt_label", ""),
                                "literal": rec.get("literal", ""),
                            }
                        )

        if not targets:
            return Response(photo.read_bytes(), media_type="image/jpeg")

        try:
            boxes, _ = locate_question_and_exceptions(
                get_vlm(),
                photo,
                question_id=question_id,
                question_title=qtitle,
                targets=targets,
            )
            rendered = render_highlighted_question_crop(
                photo,
                question_box=boxes["question_box"],
                focus_boxes=boxes["focus_boxes"],
            )
            cache_path.write_bytes(rendered)
            return Response(rendered, media_type="image/jpeg")
        except Exception:
            # Graceful fallback to full original photo; display locator never breaks review
            return Response(photo.read_bytes(), media_type="image/jpeg")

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

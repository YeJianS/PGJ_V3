"""PGJ V3 FastAPI backend: collector-compatible ingress + teacher review workbench."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import json
import logging
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .answer_groups import answer_group_templates, answer_groups
from .answer_key import (
    CurriculumCatalog,
    disambiguate_single_slot_labels,
    format_integer_expected,
    render_teacher_review_markdown,
    validate_answer_key,
)
from .answer_scope import has_omissions
from .collector_feedback import (
    device_summary,
    omitted_labels,
    question_numbers,
    student_verdicts,
)
from .drafter import (
    draft_answer_key_from_blank_page,
    materialize_question_figures,
    normalize_blank_image_bytes,
)
from .report_bank import rule_answer
from .report_data import REPORT_SCAN_STATES, class_report_data, visible_scan_run
from .response_units import UnitPlan, group_reference, override_key, project_units, unit_plan
from .service import _sha256_json, build_exception_list, needs_teacher, visible_field
from .storage import PRECHECK_FAILED, UNASSIGNED_WORKBOOK_ID, PGJStore, ReviewConflict
from .visual_audit import (
    ReviewImageCache,
    ScanBoxCache,
    locate_blank_page_slots,
    scan_region,
)
from .vlm import VLMClient
from .worker import GradingWorker, inspect_blank_source_page

SESSION_COOKIE = "pgj_session"
UI_HTML_PATH = Path(__file__).parent / "ui.html"


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class ChangePasswordBody(BaseModel):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=6, max_length=64)


class CaptureEventBody(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    captured_at: str = Field(min_length=1, max_length=64)
    roster_sha256: str = ""
    original: str
    pages: list[str] = Field(default_factory=list)
    manual_class_id: str | None = Field(default=None, min_length=1, max_length=100)
    manual_pages: list[int] | None = Field(default=None)


class ManualCaptureEventBody(CaptureEventBody):
    manual_class_id: str = Field(min_length=1, max_length=100)


class SourceBatchOpenBody(BaseModel):
    batch_id: str = Field(min_length=1, max_length=128)
    # Only existing batches from before workbook selection may omit this.
    workbook_id: str | None = Field(default=None, min_length=1, max_length=64)


class SourceSpreadBody(BaseModel):
    position: int = Field(ge=0)
    captured_at: str = Field(min_length=1, max_length=64)
    original: str = ""
    pages: list[str] = Field(default_factory=list)


class OverrideBody(BaseModel):
    member_ids: list[str] | None = None
    verdict: Literal["correct", "incorrect", "uncertain"]
    note: str = Field(default="", max_length=500)


class BatchOverrideItem(BaseModel):
    member_ids: list[str] | None = None
    submission_id: str
    field_id: str


class BatchOverrideBody(BaseModel):
    items: list[BatchOverrideItem]
    verdict: Literal["correct", "incorrect"]
    note: str = Field(default="", max_length=500)


class AnswerKeyApproveBody(BaseModel):
    answer_key: dict[str, Any]
    approve: bool = False


class SlotAnchorsUpdateBody(BaseModel):
    anchors: dict[str, list[float]]


class ReassignAnswerKeyBody(BaseModel):
    workbook_id: str = "WB-G2A-2025"
    target_workbook_id: str = UNASSIGNED_WORKBOOK_ID
    target_page: int | None = None


class ResolveCapturePageBody(BaseModel):
    class_id: str | None = None
    student_id: str | None = None
    workbook_id: str | None = None
    page: int | None = None
    force_unmarked: bool | None = None


class RequeuePageBody(BaseModel):
    workbook_id: str = "WB-G2A-2025"
    page: int


class CorrectPageBody(BaseModel):
    page: int = Field(strict=True, ge=1, le=9999)


class DiscardDuplicateBody(BaseModel):
    class_id: str
    student_id: str
    workbook_id: str
    page: int = Field(strict=True, ge=1)


class ReassignSubmissionBody(BaseModel):
    student_id: str
    class_id: str | None = None
    include_sibling_pages: bool = True


class WorkbookBody(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    grade: int = Field(default=2, ge=1, le=9)
    curriculum_file: str = "curriculum-g2a.json"
    prefix_tag: str = Field(default="", max_length=32)


class ClassWorkbooksBody(BaseModel):
    workbook_ids: list[str]
    default_workbook_id: str | None = None


class StudentImportBody(BaseModel):
    text: str = ""
    rows: list[list[str]] = Field(default_factory=list)


class StudentUpdateBody(BaseModel):
    seat_no: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=64)


class DeviceCreateBody(BaseModel):
    device_id: str = Field(min_length=1, max_length=64)
    class_id: str = Field(min_length=1, max_length=64)
    allowed_class_ids: list[str] = Field(default_factory=list)
    unlabeled_class_id: str | None = None


class DeviceUpdateClassesBody(BaseModel):
    class_id: str = Field(min_length=1, max_length=64)
    allowed_class_ids: list[str] = Field(default_factory=list)
    unlabeled_class_id: str | None = None


class AdminCreateTeacherBody(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    display_name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=6, max_length=64)
    is_admin: bool = False


class AdminResetPasswordBody(BaseModel):
    password: str = Field(min_length=6, max_length=64)


class AdminCreateClassBody(BaseModel):
    teacher_id: str | None = None
    name: str = Field(min_length=1, max_length=64)
    workbook_id: str = "WB-G2A-2025"


class RenameClassBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    teacher_id: str | None = None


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
                recs[fid] = {**rec, "verdict": ovs[fid]["teacher_verdict"], "review_required": False}
            else:
                recs[fid] = rec
        effective.append({**run, "records": recs})
    return effective


def create_app(
    data_dir: Path | str = "data/runtime",
    *,
    vlm_client_factory: Any = None,
    enable_worker: bool = True,
    prelocate_reviews: bool = False,
    objective_readers: Any = None,
) -> FastAPI:
    store = PGJStore(Path(data_dir))

    def get_vlm() -> VLMClient:
        if vlm_client_factory is not None:
            return vlm_client_factory()
        if objective_readers is not None:
            # Capture prechecks and review localization must not silently use a legacy provider.
            return objective_readers.primary
        return VLMClient()

    drafting_lock = threading.Lock()
    drafting_jobs: dict[tuple[str, int], dict[str, Any]] = {}
    drafter_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pgj-drafter")

    def _run_background_draft(workbook_id: str, page: int, blank_sha: str, saved_path: Path) -> None:
        from .time_utils import beijing_now_iso

        started_at = beijing_now_iso()
        with drafting_lock:
            drafting_jobs[(workbook_id, page)] = {
                "workbook_id": workbook_id,
                "page": page,
                "status": "drafting",
                "started_at": started_at,
                "error": "",
            }
        try:
            wbs = {w["id"]: w for w in store.list_workbooks()}
            wb_meta = wbs.get(workbook_id, {})
            cur_file = str(wb_meta.get("curriculum_file") or "curriculum-g2a.json")
            cat = CurriculumCatalog.load(cur_file)
            drafter_vlm = vlm_client_factory() if vlm_client_factory else VLMClient.for_drafter()
            ak, errors = draft_answer_key_from_blank_page(
                drafter_vlm, saved_path, page=page, workbook_id=workbook_id, catalog=cat
            )
            if not ak.get("questions"):
                raise RuntimeError(f"AI 起草未返回有效题目（validation_errors={errors}）")
            if wb_meta.get("grade"):
                ak["grade"] = int(wb_meta["grade"])
            ak["blank_photo_sha256"] = str(blank_sha)
            materialize_question_figures(saved_path, ak, store)
            ak["status"] = "draft"
            store.save_answer_key(ak, approved_by=None)
            with drafting_lock:
                drafting_jobs[(workbook_id, page)] = {
                    "workbook_id": workbook_id,
                    "page": page,
                    "status": "done",
                    "started_at": started_at,
                    "finished_at": beijing_now_iso(),
                    "validation_errors": errors,
                    "error": "",
                }
        except Exception as exc:
            with drafting_lock:
                drafting_jobs[(workbook_id, page)] = {
                    "workbook_id": workbook_id,
                    "page": page,
                    "status": "failed",
                    "started_at": started_at,
                    "finished_at": beijing_now_iso(),
                    "error": f"{type(exc).__name__}: {exc}",
                }

    def _save_blank_placeholder_and_enqueue_draft(
        workbook_id: str,
        page: int,
        blank_sha: str,
        saved_path: Path,
        *,
        auto_draft: bool = True,
    ) -> dict[str, Any]:
        from .answer_key import SCHEMA_VERSION as _AK_SCHEMA

        existing = store.get_answer_key(workbook_id, page)
        if not existing:
            store.save_answer_key(
                {
                    "schema": _AK_SCHEMA,
                    "workbook_id": workbook_id,
                    "page": int(page),
                    "status": "draft",
                    "blank_photo_sha256": blank_sha,
                    "questions": [],
                    "rules": [],
                },
                approved_by=None,
            )
        else:
            existing["blank_photo_sha256"] = blank_sha
            store.save_answer_key(existing, approved_by=None)

        if not auto_draft or workbook_id == UNASSIGNED_WORKBOOK_ID:
            return {"status": "unassigned", "workbook_id": workbook_id, "page": int(page)}

        key = (workbook_id, int(page))
        with drafting_lock:
            cur = drafting_jobs.get(key)
            if cur and cur.get("status") == "drafting":
                return {"status": "drafting", "workbook_id": workbook_id, "page": int(page), "already_running": True}
            drafting_jobs[key] = {"workbook_id": workbook_id, "page": int(page), "status": "drafting"}
        drafter_pool.submit(_run_background_draft, workbook_id, int(page), str(blank_sha), saved_path)
        return {"status": "drafting", "workbook_id": workbook_id, "page": int(page)}

    def _process_source_spread_pages(wb_id: str, pages: list[tuple[str, str]]) -> None:
        try:
            client = get_vlm()

            inspected: list[tuple[str, Path, dict[str, Any]]] = []
            for sha, path_str in pages:
                p = Path(path_str)
                if not p.is_file():
                    continue
                try:
                    info = inspect_blank_source_page(client, p)
                except Exception:
                    info = {"page": None, "is_empty_non_question_page": False}
                inspected.append((sha, p, info))

            for sha, p, info in inspected:
                if info.get("is_empty_non_question_page"):
                    continue
                pg = info.get("page")
                if not pg:
                    unassigned_pg = store.allocate_unassigned_page(pg)
                    _save_blank_placeholder_and_enqueue_draft(
                        UNASSIGNED_WORKBOOK_ID, unassigned_pg, sha, p, auto_draft=False
                    )
                    continue
                existing = store.get_answer_key(wb_id, int(pg))
                if existing and existing.get("status") == "teacher_approved":
                    # Never overwrite an already teacher-approved answer key; detach for teacher review
                    unassigned_pg = store.allocate_unassigned_page(int(pg))
                    _save_blank_placeholder_and_enqueue_draft(
                        UNASSIGNED_WORKBOOK_ID, unassigned_pg, sha, p, auto_draft=False
                    )
                    continue
                _save_blank_placeholder_and_enqueue_draft(wb_id, int(pg), sha, p, auto_draft=True)
        except Exception as exc:
            logging.warning("Source spread processing failed (%s)", type(exc).__name__)

    locator_factory = get_vlm if objective_readers is not None else vlm_client_factory or VLMClient.for_display_locator
    scan_boxes = ScanBoxCache(store.data_dir / "highlights", locator_factory)

    review_images = ReviewImageCache(store.data_dir / "highlights" / "jpeg")
    # Feed one question at a time, leaving the second locator available for interactive use.
    warm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-warm")
    stopping = threading.Event()

    def enqueue_review(submission_id: str, teacher_id: str) -> None:
        warm_pool.submit(warm_review, submission_id, teacher_id, prelocate_reviews)

    worker = GradingWorker(store, get_vlm, on_graded=enqueue_review, objective_readers=objective_readers)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_worker:
            worker.start()
        try:
            yield
        finally:
            if enable_worker:
                worker.stop()
            stopping.set()
            warm_pool.shutdown(wait=True, cancel_futures=True)
            scan_boxes.close()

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

    @app.post("/api/auth/change-password")
    def change_password(body: ChangePasswordBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        if not store.authenticate_teacher(teacher["username"], body.old_password):
            raise HTTPException(status_code=400, detail="原密码不正确")
        store.reset_teacher_password(teacher["id"], body.new_password)
        return {"ok": True}

    # --- Legacy Collector Compatible Routes (/api/capture-device/*) ---
    def _grant_allowed_class_ids(grant: dict[str, Any]) -> list[str]:
        raw = grant.get("allowed_class_ids") or []
        return list(dict.fromkeys([str(grant["class_id"]), *(str(c) for c in raw if c)]))

    @app.get("/api/capture-device/roster")
    @app.get("/api/device/roster")
    def device_roster(request: Request, all_classes: bool = False) -> list[dict[str, Any]]:
        grant = require_device(request)
        classes = _grant_allowed_class_ids(grant) if all_classes else [grant["class_id"]]
        return [store.get_class_roster(cid) for cid in classes]

    @app.post("/api/capture-device/events")
    def device_accept_event(body: CaptureEventBody, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        if body.manual_class_id is not None and body.manual_class_id not in _grant_allowed_class_ids(grant):
            raise HTTPException(status_code=403, detail="设备未授权此班级")
        manual_pages: list[int] | None = None
        if body.manual_pages is not None:
            cleaned_pages = sorted({int(p) for p in body.manual_pages})
            if not cleaned_pages or len(cleaned_pages) > 2 or any(p < 1 or p > 999 for p in cleaned_pages):
                raise HTTPException(status_code=422, detail="指定批改页须为 1–2 个有效页码")
            manual_pages = cleaned_pages
        try:
            orig_bytes = base64.b64decode(body.original, validate=True)
            page_bytes = [base64.b64decode(p, validate=True) for p in body.pages]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="照片 Base64 编码无效") from exc
        try:
            res = store.record_capture_event(
                event_id=body.event_id, teacher_id=grant["teacher_id"], class_id=grant["class_id"],
                device_id=grant["device_id"], captured_at=body.captured_at, roster_sha256=body.roster_sha256,
                original_bytes=orig_bytes, page_bytes_list=page_bytes,
                device_token_hash=grant["token_hash"],
                manual_class_id=body.manual_class_id,
                manual_pages=manual_pages,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not res["duplicate"]:
            store.increment_device_upload(grant["device_id"], grant["teacher_id"])
            worker.wake()
        return res

    # Older servers ignore unknown JSON fields. A distinct URL prevents silent auto-routing.
    @app.post("/api/capture-device/events/manual")
    def device_accept_manual_event(body: ManualCaptureEventBody, request: Request) -> dict[str, Any]:
        return device_accept_event(body, request)

    @app.get("/api/capture-device/events/{identifier}")
    def device_event_status(identifier: str, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        ev = store.get_capture_event(
            identifier, class_id=grant["class_id"], device_id=grant["device_id"],
            allowed_class_ids=set(_grant_allowed_class_ids(grant)),
        )
        if not ev:
            raise HTTPException(status_code=404, detail="采集事件不存在")
        return ev

    def board_class(grant: dict[str, Any], class_id: str | None) -> str:
        if class_id is None:
            return str(grant["class_id"])
        if class_id not in _grant_allowed_class_ids(grant):
            raise HTTPException(status_code=403, detail="设备未授权此班级")
        return class_id

    @app.get("/api/capture-device/updates")
    async def device_updates(request: Request, after: int = 0, class_id: str | None = None) -> dict[str, Any]:
        grant = await asyncio.to_thread(require_device, request)
        cid = board_class(grant, class_id)
        if after and enable_worker:
            deadline = asyncio.get_running_loop().time() + 5
            while asyncio.get_running_loop().time() < deadline:
                if await asyncio.to_thread(store.get_feedback_revision, cid) != after:
                    break
                await asyncio.sleep(0.25)
        return await asyncio.to_thread(store.list_capture_updates, class_id=cid, after=after)

    @app.get("/api/capture-device/feedback")
    @app.get("/api/device/feedback")
    def device_feedback(request: Request, response: Response, class_id: str | None = None) -> dict[str, Any]:
        grant = require_device(request)
        response.headers["Cache-Control"] = "no-store"
        return store.build_device_feedback(board_class(grant, class_id))

    def project_submission(sub: dict, plan: UnitPlan | None = None) -> dict:
        """Resolve counts and geometry from the same immutable grading record."""
        run = sub["run"]
        if "answer_units" not in run and plan is None and run.get("frozen_inputs", {}).get("answer_key_sha256"):
            key = store.get_answer_key(sub["workbook_id"], sub["page"])
            plan = unit_plan(key if key and key.get("status") == "teacher_approved" else None)
            if "display_questions" not in run and plan.digest == run["frozen_inputs"]["answer_key_sha256"]:
                run = {**run, "display_questions": plan.questions}
        records = run["records"]
        if any(r.get("evidence_kind") == "digits" for r in records.values()):
            try:
                from .objective_views import unsafe_digit_fields

                unsafe = unsafe_digit_fields(run.get("display_questions", []), records)
            except ImportError:
                unsafe = {f for f, rec in records.items() if rec.get("evidence_kind") == "digits"}
            if unsafe:
                # A prior page-wide grid and its cached crops can be wrong together.
                # Discard geometry for presentation only. Keep grades and raw evidence.
                run = {**run, "records": {f: ({**r, "unsafe_digits": True} if f in unsafe else r)
                                            for f, r in records.items()}}
        run, overrides = project_units(run, sub["overrides"], plan)
        return {**sub, "run": run, "overrides": overrides}

    def project_submissions(subs: list[dict]) -> tuple[list[dict], dict]:
        keys = {(wb, page): store.get_answer_key(wb, page)
                for wb, page in {(s["workbook_id"], int(s["page"])) for s in subs}}
        plans = {key: unit_plan(ak) for key, ak in keys.items()}
        versions = {}
        for (wb, page), key in keys.items():
            if key:
                # The oldest scans have no digest. Keep their question labels but
                # don't infer a joint response or attach a new reference answer.
                versions[wb, page, ""] = {"questions": key.get("questions", [])}
                versions[wb, page, plans[wb, page].digest] = key
        return [project_submission(s, plans[s["workbook_id"], int(s["page"])]) for s in subs], versions

    def scan_questions(sub: dict[str, Any]) -> list[dict[str, Any]]:
        if "display_questions" in sub["run"]:
            return sub["run"]["display_questions"]
        key = store.get_answer_key(sub["workbook_id"], sub["page"])
        frozen = sub["run"].get("frozen_inputs", {}).get("answer_key_sha256")
        return key["questions"] if key and (not frozen or frozen == _sha256_json(key)) else []

    def question_targets(question: dict[str, Any], records: dict[str, Any],
                         verdicts: dict[str, str]) -> list[dict[str, str]]:
        # Include original exceptions even after correction, so color edits reuse identical geometry.
        targets = []
        for field in question["fields"]:
            fid = field["field_id"]
            if fid in records and (verdicts[fid] != "correct" or records[fid].get("verdict") != "correct"):
                targets.append({"field_id": fid, "prompt_label": field.get("prompt_label", ""),
                                "literal": records[fid].get("literal", "")})
        return targets

    def evidence_boxes(records: dict, fields: list[str]) -> dict:
        # Coordinates from verified inputs only, never fetched from another submission.
        # A table or illustration only locates the question, not an exact bracket.
        if not fields or any(not records.get(fid, {}).get("evidence_box") for fid in fields):
            return {}
        boxes = {fid: [round(x * 1000) for x in records[fid]["evidence_box"]] for fid in fields}
        if all(records[fid]["evidence_kind"] in ("table", "figure") for fid in fields):
            return {"question_box": boxes[fields[0]], "focus_boxes": {}, "exif_transposed": True}
        return {"focus_boxes": boxes, "exif_transposed": True}

    def review_states(sub: dict[str, Any]) -> dict[str, str]:
        states = student_verdicts(sub["run"], {k: v["teacher_verdict"] for k, v in sub["overrides"].items()})
        return {k: "uncertain" if v == "review" else v for k, v in states.items()}

    def field_geometry(records: dict, fid: str, slots: dict, cached: dict) -> dict:
        """Choose the same answer location for a teacher crop and a student's full page."""
        rec = records.get(fid, {})
        if rec.get("member_ids"):
            if not slots:
                return {}
            from .review_context import group_region

            region = group_region(rec["member_ids"], slots)
            if not region:
                return {}
            scope, box = region
            return {"focus_boxes": {fid: box}, "exif_transposed": True, "nearby": scope == "nearby"}
        if rec.get("unsafe_digits") or slots.get(fid, (None,))[0] == "result":
            # An old digit grid is not a fallback, even if the cached crop exists.
            scope, box = slots.get(fid, (None, None))
            if box and scope in ("field", "nearby", "result"):
                return {"focus_boxes": {fid: box}, "exif_transposed": True, "nearby": scope != "field",
                        "result_context": True}
            return {}
        evidence = evidence_boxes(records, [fid])
        if fid in evidence.get("focus_boxes", {}):
            return evidence
        scope, box = slots.get(fid, (None, None))
        if scope == "question":
            return {"question_box": box, "exif_transposed": True, "context_only": True}
        # A printed opening takes priority over a legacy box spanning adjacent rows.
        written = scope == "line" and records.get(fid, {}).get("method") == "written_line"
        if scope != "field" and not written and fid in (cached.get("focus_boxes") or {}):
            return cached
        if box:
            return {"focus_boxes": {fid: box}, "exif_transposed": True, "nearby": scope == "nearby"}
        return evidence

    def focus_geometry(sub: dict, photo: Path, question: dict, targets: list, fid: str,
                       *, slots: dict, cache_only: bool = False, whole: bool = False) -> dict:
        record = sub["run"]["records"].get(fid, {})
        if record.get("member_ids") or record.get("unsafe_digits") or slots.get(fid, (None,))[0] == "result":
            boxes = field_geometry(sub["run"]["records"], fid, slots, {})
            if boxes and not whole:
                return boxes
            region = review_neighborhood(sub, photo, fid, question_only=whole or bool(record.get("member_ids")))
            if region:
                focus = boxes.get("focus_boxes", {}).get(fid)
                if not focus:
                    return {"question_box": region, "exif_transposed": True, "context_only": True}
                if (region[0] <= focus[0] and region[1] <= focus[1]
                        and region[2] >= focus[2] and region[3] >= focus[3]):
                    return {**boxes, "question_box": region}
            return boxes
        if record.get("source") == "drawing":
            # A printed bracket or generated locator cannot measure a freehand line.
            return evidence_boxes(sub["run"]["records"], [fid])
        args = (photo, sub["id"], question["question_id"], question.get("title", ""), targets)
        cached = scan_boxes.get(*args, wait=False, cache_only=True)
        boxes = field_geometry(sub["run"]["records"], fid, slots, cached)
        if whole:
            if boxes.get("context_only"):
                return boxes
            if not cached and not boxes and not cache_only:
                cached = scan_boxes.get(*args, wait=True)
            region = cached.get("question_box")
            focus = (boxes.get("focus_boxes") or {}).get(fid)
            if region and focus and boxes.get("exif_transposed"):
                from PIL import Image

                # A legacy question box is in raw pixels. Fall back to a marked page
                # if rotated or if the old crop would hide the selected answer.
                with Image.open(photo) as img:
                    if (img.getexif().get(274, 1) == 1 and region[0] <= focus[0] and region[1] <= focus[1]
                            and region[2] >= focus[2] and region[3] >= focus[3]):
                        boxes = {**boxes, "question_box": region}
            return boxes or cached
        if boxes:
            return boxes
        # A blank anchor is only an approximate neighborhood, never a verified answer.
        # Read existing anchors only. Do not invoke the paid blank-page locator.
        region = review_neighborhood(sub, photo, fid)
        if region:
            return {"question_box": region, "exif_transposed": True, "context_only": True}
        if cached or cache_only:
            return cached
        return scan_boxes.get(*args, wait=True)

    def warm_review(submission_id: str, teacher_id: str, allow_locator: bool,
                    sub: dict[str, Any] | None = None) -> None:
        try:
            review_images.expire_old_images()
            if sub is None:
                sub = store.get_submission(submission_id, teacher_id=teacher_id)
                if sub:
                    sub = project_submission(sub)
            if not sub:
                return
            photo = store.photo_path(sub["photo_sha256"])
            records = sub["run"]["records"]
            states = review_states(sub)
            # Include automatic mistakes hidden from the default teacher queue.
            slots = aligned_slots(sub, photo) if any(s != "correct" for s in states.values()) else {}
            for question in scan_questions(sub):
                if stopping.is_set() or not photo.is_file():
                    return
                targets = question_targets(question, records, states)
                fields = [t["field_id"] for t in targets
                          if needs_teacher(records[t["field_id"]])
                          and t["field_id"] not in sub["overrides"]]
                if not fields:
                    continue
                for fid in fields:
                    boxes = focus_geometry(sub, photo, question, targets, fid, slots=slots,
                                           cache_only=not allow_locator)
                    if boxes:
                        review_images.render(photo, boxes, states, fid, "focus")
        except Exception as exc:
            logging.warning("Review image warmup failed (%s)", type(exc).__name__)

    def device_scan(identifier: str, request: Request) -> tuple[dict[str, Any], Path]:
        grant = require_device(request)
        rec = store.get_device_scan_record(identifier, allowed_class_ids=set(_grant_allowed_class_ids(grant)))
        if not rec:
            raise HTTPException(status_code=404, detail="扫描记录不存在")
        photo = store.photo_path(rec["photo_sha256"])
        if not photo.is_file():
            raise HTTPException(status_code=404, detail="扫描原图缺失")
        return (project_submission(rec) if rec["kind"] == "submission" else rec), photo

    def scan_detail(rec: dict[str, Any], photo: Path, *, cache_only: bool) -> dict[str, Any]:
        """Project current verdicts onto a page already authorized by the caller."""
        identifier = rec["id"]
        detail = {
            "submission_id": identifier, "page": rec["page"], "photo_sha256": rec["photo_sha256"],
            "summary": "教师已批，照片已存档", "source": "teacher_marked_archive",
            "marks": [], "unlocated": [], "incorrect_questions": [], "review_questions": [],
        }
        if rec["kind"] == "archive":
            return detail

        questions = scan_questions(rec)
        verdicts = student_verdicts(rec["run"], rec["overrides"])
        numbers = question_numbers(questions, verdicts)
        labels = {f: f"第{n}题" if n else "题号待核" for f, n in numbers.items()}
        for question in questions:
            for index, field in enumerate(question["fields"], 1):
                fid = field["field_id"]
                if field.get("member_ids") and fid in labels:
                    labels[fid] += f"第{index}个解答位"
        summary = device_summary(rec["run"], questions, verdicts)
        detail.update({key: summary[key] for key in ("summary", "incorrect_questions", "review_questions", "omission")
                       if key in summary})
        reviewed = rec["overrides"] or any(r.get("prior_reviews") for r in rec["run"]["records"].values())
        detail["source"] = "teacher_review" if reviewed else "machine"
        missing = {fid for fid, verdict in verdicts.items() if verdict != "correct"}
        slots = aligned_slots(rec, photo) if missing else {}
        raw_axes_match = None
        for question in questions:
            fields = [f["field_id"] for f in question["fields"] if f["field_id"] in missing]
            if not fields:
                continue
            targets = question_targets(question, rec["run"]["records"], verdicts)
            args = (photo, identifier, question["question_id"], question.get("title", ""), targets)
            cached = scan_boxes.get(*args, wait=False, cache_only=True)
            if cache_only and cached and cached.get("exif_transposed") is not True:
                # Legacy locator boxes use raw pixels. The browser, local
                # evidence and aligned slots use the EXIF-oriented page.
                if raw_axes_match is None:
                    from PIL import Image

                    try:
                        with Image.open(photo) as image:
                            raw_axes_match = image.getexif().get(274, 1) == 1
                    except (OSError, ValueError, Image.DecompressionBombError):
                        raw_axes_match = False
                if not raw_axes_match:
                    cached = {}
            for fid in fields:
                record = rec["run"]["records"][fid]
                if record.get("member_ids") or record.get("unsafe_digits"):
                    boxes = focus_geometry(rec, photo, question, targets, fid, slots=slots, cache_only=True)
                elif record.get("source") == "drawing":
                    boxes = evidence_boxes(rec["run"]["records"], [fid])
                else:
                    boxes = field_geometry(rec["run"]["records"], fid, slots, cached) or cached
                    if not boxes and not cache_only:
                        boxes = scan_boxes.get(*args, wait=False)
                box = (boxes.get("focus_boxes") or {}).get(fid)
                scope = "nearby" if boxes.get("nearby") else "field"
                if not box:
                    scope, box = "question", boxes.get("question_box")
                if not box:
                    continue
                if cache_only and (not isinstance(box, (list, tuple)) or len(box) != 4
                                   or not all(type(x) in (int, float) and 0 <= x <= 1000 for x in box)
                                   or box[0] >= box[2] or box[1] >= box[3]):
                    continue
                mark = {"region": scan_region(box, scope), "verdict": verdicts[fid],
                        "label": labels[fid]}
                if scope == "nearby":
                    mark.update(related=True, label=labels[fid] + "：请核对框附近的作答")
                if mark not in detail["marks"]:
                    detail["marks"].append(mark)
                missing.remove(fid)
        for fid in verdicts:
            if fid in missing:
                item = {"verdict": verdicts[fid], "label": labels[fid]}
                if item not in detail["unlocated"]:
                    detail["unlocated"].append(item)
        return detail

    @app.get("/api/capture-device/scans/{identifier}")
    def device_scan_detail(identifier: str, request: Request, response: Response) -> dict[str, Any]:
        rec, photo = device_scan(identifier, request)
        response.headers["Cache-Control"] = "no-store"
        return scan_detail(rec, photo, cache_only=False)

    @app.get("/api/capture-device/scans/{identifier}/photo")
    def device_scan_photo(identifier: str, request: Request) -> Response:
        _, photo = device_scan(identifier, request)
        raw = photo.read_bytes()
        return Response(
            raw, media_type="image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/api/capture-device/cleanup")
    def device_cleanup(request: Request) -> list[dict[str, Any]]:
        require_device(request)
        return []

    @app.get("/api/capture-device/ota")
    def device_ota(request: Request) -> dict[str, Any]:
        require_device(request)
        return {"available": False, "version": None}

    @app.post("/api/capture-device/ota/report")
    def device_ota_report(request: Request) -> dict[str, Any]:
        require_device(request)
        return {"ok": True}

    def _source_workbooks(grant: dict[str, Any]) -> dict[str, dict[str, Any]]:
        classes = store.get_device_allowed_classes(
            grant["device_id"], grant["teacher_id"], grant["class_id"], token_hash=grant["token_hash"],
        )
        return {
            wb["id"]: {key: wb[key] for key in ("id", "name", "grade")}
            for cls in classes for wb in store.get_class_workbooks(cls["id"])
            if wb["id"] != UNASSIGNED_WORKBOOK_ID
        }

    @app.get("/api/capture-device/source-workbooks")
    def device_source_workbooks(request: Request) -> dict[str, Any]:
        books = _source_workbooks(require_device(request))
        return {"workbooks": sorted(books.values(), key=lambda w: (w["grade"], w["name"], w["id"]))}

    @app.post("/api/capture-device/source-batches")
    def device_open_source_batch(body: SourceBatchOpenBody, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        if body.workbook_id is not None and body.workbook_id not in _source_workbooks(grant):
            raise HTTPException(status_code=403, detail="所选作业本不在设备授权范围内")
        try:
            return store.open_source_batch(
                batch_id=body.batch_id,
                workbook_id=body.workbook_id,
                device_id=grant["device_id"],
                teacher_id=grant["teacher_id"],
                class_id=grant["class_id"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/capture-device/source-batches/{batch_id}/spreads")
    def device_upload_source_spread(
        batch_id: str,
        body: SourceSpreadBody,
        request: Request,
    ) -> dict[str, Any]:
        grant = require_device(request)
        try:
            orig_bytes = base64.b64decode(body.original, validate=True) if body.original else b""
            page_bytes = [base64.b64decode(p, validate=True) for p in body.pages]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="原稿照片 Base64 编码无效") from exc
        if not page_bytes or not all(page_bytes):
            raise HTTPException(status_code=422, detail="至少需要一页原稿图像")
        try:
            res = store.record_source_spread(
                batch_id=batch_id,
                position=body.position,
                captured_at=body.captured_at,
                device_id=grant["device_id"],
                teacher_id=grant["teacher_id"],
                allowed_workbook_ids=set(_source_workbooks(grant)),
                original_bytes=orig_bytes,
                page_bytes_list=page_bytes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="原稿批次不存在") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if not res["duplicate"] and res["pages"]:
            store.increment_device_upload(grant["device_id"], grant["teacher_id"])
            if enable_worker:
                threading.Thread(
                    target=_process_source_spread_pages,
                    args=(res["workbook_id"], res["pages"]),
                    daemon=True,
                ).start()
            else:
                _process_source_spread_pages(res["workbook_id"], res["pages"])
        return {"accepted": True, "id": batch_id, "position": body.position}

    @app.post("/api/capture-device/source-batches/{batch_id}/finish")
    def device_finish_source_batch(batch_id: str, request: Request) -> dict[str, Any]:
        grant = require_device(request)
        try:
            return store.finish_source_batch(
                batch_id=batch_id, device_id=grant["device_id"], teacher_id=grant["teacher_id"],
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="原稿批次不存在") from exc

    # --- Teacher: Classes & Summary ---
    def _visible_classes(teacher: dict[str, Any]) -> list[dict[str, Any]]:
        if teacher.get("is_admin"):
            return store.list_all_classes()
        return store.list_classes_for_teacher(teacher["id"])

    @app.get("/api/classes")
    def list_classes(request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        return {"classes": _visible_classes(teacher)}

    @app.patch("/api/classes/{class_id}")
    def rename_class(class_id: str, body: RenameClassBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        try:
            cls = store.update_class(
                class_id,
                actor_teacher_id=teacher["id"],
                is_admin=bool(teacher.get("is_admin")),
                name=body.name,
                owner_teacher_id=body.teacher_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="班级不存在或无权操作") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"class": cls}

    @app.delete("/api/classes/{class_id}")
    def delete_class(class_id: str, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        ok = store.delete_class(class_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not ok:
            raise HTTPException(status_code=404, detail="班级不存在或无权操作")
        return {"ok": True, "id": class_id}

    @app.get("/report-assets/{name}")
    def report_asset(name: str) -> Response:
        if name not in {"report.css", "report_metrics.js", "report_paper.js", "report_scan.js", "report.js"}:
            raise HTTPException(status_code=404)
        return Response(
            UI_HTML_PATH.with_name(name).read_bytes(),
            media_type="text/css" if name.endswith(".css") else "text/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    def private_json(request: Request, data: dict[str, Any]) -> Response:
        # A full class of answers repeats the same field metadata and URLs many times.
        headers = {"Cache-Control": "private, no-store", "Vary": "Accept-Encoding"}
        result = JSONResponse(data, headers=headers)
        encodings = {e.strip().lower() for e in request.headers.get("accept-encoding", "").split(",")}
        if "gzip" in encodings and len(result.body) >= 4096:
            headers["Content-Encoding"] = "gzip"
            return Response(gzip.compress(result.body, compresslevel=3), media_type="application/json", headers=headers)
        return result

    @app.get("/api/classes/{class_id}/learning-report")
    def learning_report(
        class_id: str, request: Request, workbook_id: str | None = None,
        comparison: bool = False,
    ) -> Response:
        teacher = require_teacher(request)
        if class_id not in {c["id"] for c in _visible_classes(teacher)}:
            raise HTTPException(status_code=403, detail="无权查看该班级")
        try:
            report = class_report_data(
                store, class_id, workbook_id, include_bank=not comparison, comparison=comparison,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="该班无此作业本") from exc
        return private_json(request, report)

    @app.get("/api/classes/{class_id}/summary")
    def class_summary(class_id: str, request: Request, page: int | None = None) -> dict[str, Any]:
        teacher = require_teacher(request)
        is_admin = bool(teacher.get("is_admin"))
        allowed = {c["id"] for c in _visible_classes(teacher)}
        if class_id not in allowed:
            raise HTTPException(status_code=403, detail="无权查看该班级")
        all_subs = store.list_submissions_for_teacher(teacher["id"], class_id=class_id, page=None, is_admin=is_admin)
        available_pages = sorted({int(s["page"]) for s in all_subs})
        latest_page = int(all_subs[0]["page"]) if all_subs else None
        subs = [s for s in all_subs if int(s["page"]) == page] if page is not None else all_subs
        subs, ak_cache = project_submissions(subs)
        exc = build_exception_list(_effective_runs_with_overrides(subs))
        wbs_by_id = {w["id"]: w for w in store.list_workbooks()}
        cur_files: list[str] = []
        for wb_id in {
            *(str(s.get("workbook_id") or "") for s in subs),
            *(str(wb.get("id") or "") for wb in store.get_class_workbooks(class_id)),
        }:
            cf = str(wbs_by_id.get(wb_id, {}).get("curriculum_file") or "").strip()
            if cf and cf not in cur_files:
                cur_files.append(cf)
        if "curriculum-g2a.json" not in cur_files:
            cur_files.append("curriculum-g2a.json")
        merged_kp: dict[str, str] = {}
        merged_comp: dict[str, str] = {}
        for cf in reversed(cur_files):
            try:
                loaded = CurriculumCatalog.load(cf)
                merged_kp.update(loaded.knowledge)
                merged_comp.update(loaded.competencies)
            except FileNotFoundError:
                continue
        cat = CurriculumCatalog(version="merged", knowledge=merged_kp, competencies=merged_comp)

        # Per-page, per-field, and per-student statistics
        students_map = store.get_students_map(teacher["id"], is_admin=is_admin)
        page_stats: dict[int, dict[str, Any]] = {}
        student_agg: dict[str, dict[str, Any]] = {}
        StatKey = tuple[int, str, str, str, str]

        def stat_key(sub: dict, fid: str) -> StatKey:
            frozen = sub["run"].get("frozen_inputs", {}).get("answer_key_sha256") or ""
            rec = sub["run"]["records"].get(fid, {})
            return int(sub["page"]), fid, sub["workbook_id"], frozen, override_key(rec, fid)

        field_totals: Counter[StatKey] = Counter()
        field_errors: Counter[StatKey] = Counter()
        field_uncertain: Counter[StatKey] = Counter()
        field_wrong_literals: dict[StatKey, Counter[str]] = defaultdict(Counter)
        field_meta: dict[StatKey, dict[str, Any]] = {}
        sample_error_sub: dict[StatKey, str] = {}
        kp_errors: Counter[str] = Counter()
        comp_errors: Counter[str] = Counter()

        for sub in subs:
            pg = int(sub["page"])
            wb = sub["workbook_id"]
            digest = sub["run"].get("frozen_inputs", {}).get("answer_key_sha256") or ""
            ak = ak_cache.get((wb, pg, digest))
            questions = sub["run"].get("display_questions", (ak or {}).get("questions", []))
            if questions:
                rule_by_fid = {fid: r for r in (ak or {}).get("rules", []) for fid in r["field_ids"]}
                for q_idx, q in enumerate(questions, start=1):
                    q_display = q.get("title") or f"第{q_idx}题"
                    for f in q.get("fields", []):
                        fid = f["field_id"]
                        r = rule_by_fid.get(fid, {})
                        plabel = f.get("prompt_label") or str(r.get("basis", ""))[:50]
                        qtext = f"第{pg}页 {q_display}：{plabel}" if plabel else f"第{pg}页 {q_display}"
                        rec = sub["run"]["records"].get(fid, {})
                        expected = (group_reference(f["member_ids"], f.get("answer_template"),
                                                    rule_by_fid, rule_answer) if f.get("member_ids")
                                    else rule_answer(r) if r.get("kind") in ("integer", "choice") else "")
                        field_meta.setdefault(
                            stat_key(sub, fid),
                            {
                                "question_id": q["question_id"],
                                "question_title": q_display,
                                "prompt_label": plabel,
                                "question_text": qtext,
                                "expected": expected,
                                "knowledge_ids": list(rec.get("knowledge_ids") or r.get("knowledge_ids", [])),
                                "competency_ids": list(rec.get("competency_ids") or r.get("competency_ids", [])),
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
            sub_has_exc = has_omissions(sub["run"]) or not sub["run"]["records"]
            for fid, rec in sub["run"]["records"].items():
                if not visible_field(rec):
                    continue
                ps["total_fields"] += 1
                sa["total_fields"] += 1
                cell = stat_key(sub, fid)
                field_totals[cell] += 1
                eff_verdict = ovs[fid]["teacher_verdict"] if fid in ovs else rec["verdict"]
                meta = field_meta.get(cell, {})
                rec_kps = rec.get("knowledge_ids") or meta.get("knowledge_ids", [])
                rec_comps = rec.get("competency_ids") or meta.get("competency_ids", [])
                if eff_verdict == "incorrect":
                    sub_has_exc = True
                    ps["incorrect_fields"] += 1
                    sa["incorrect_fields"] += 1
                    sa["wrong_questions"].append(meta.get("question_text", f"第{pg}页"))
                    field_errors[cell] += 1
                    sample_error_sub.setdefault(cell, sub["id"])
                    lit = str(rec.get("literal", "")).strip() or "(空)"
                    field_wrong_literals[cell][lit] += 1
                    for kp in rec_kps:
                        kp_errors[kp] += 1
                        sa["weak_kps"][cat.knowledge.get(kp, kp)] += 1
                    for cp in rec_comps:
                        comp_errors[cp] += 1
                elif eff_verdict == "uncertain":
                    sub_has_exc = True
                    ps["uncertain_fields"] += 1
                    sa["uncertain_fields"] += 1
                    field_uncertain[cell] += 1
            if not sub_has_exc:
                ps["clean"] += 1
                sa["clean_pages"] += 1

        # Build index of all graded fields by knowledge / competency for related-question lookup
        fields_by_tag: dict[str, list[StatKey]] = defaultdict(list)
        for key, meta in field_meta.items():
            if field_totals[key] == 0:
                continue
            for kp in meta.get("knowledge_ids", []):
                fields_by_tag[kp].append(key)
            for cp in meta.get("competency_ids", []):
                fields_by_tag[cp].append(key)

        top_error_fields = []
        for cell, err_cnt in field_errors.most_common(15):
            pg, fid = cell[:2]
            den = field_totals[cell]
            meta = field_meta.get(cell, {})
            kps = meta.get("knowledge_ids", [])
            comps = meta.get("competency_ids", [])
            samples = [
                f"{lit}（{cnt}人）" for lit, cnt in field_wrong_literals[cell].most_common(3)
            ]

            # Find related questions sharing same knowledge point or competency
            rel_candidates: dict[StatKey, set[str]] = defaultdict(set)
            for kp in kps:
                for other_key in fields_by_tag.get(kp, []):
                    if other_key != cell:
                        rel_candidates[other_key].add(cat.knowledge.get(kp, kp))
            for cp in comps:
                for other_key in fields_by_tag.get(cp, []):
                    if other_key != cell:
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

            sub_id = sample_error_sub.get(cell)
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
                    "uncertain_count": field_uncertain[cell],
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
                    "accuracy": round(ok_cnt / tot, 4) if tot else None,
                    "wrong_questions": sa["wrong_questions"][:3],
                    "weak_knowledge": [k for k, _ in sa["weak_kps"].most_common(3)],
                }
            )
        student_stats.sort(key=lambda x: (-x["incorrect_fields"], -x["uncertain_fields"], x["student_number"] or x["student_label"]))

        # Build full-class per-page roster rows (for first-screen single-page grading overview table)
        page_roster_rows: list[dict[str, Any]] = []
        if page is not None:
            subs_by_stu: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for sub in subs:
                sid = str(sub.get("student_id") or "")
                if sid:
                    subs_by_stu[sid].append(sub)
            roster = store.list_students_for_class(class_id, include_inactive=False)
            for st in roster:
                sid = str(st["id"])
                seat = str(st.get("seat_no") or "")
                sname = str(st.get("name") or "")
                slabel = f"{seat}号 {sname}".strip() if seat else sname
                stu_subs = subs_by_stu.get(sid) or []
                sub = stu_subs[0] if stu_subs else None
                if not sub:
                    page_roster_rows.append(
                        {
                            "student_id": sid,
                            "student_number": seat,
                            "student_name": sname,
                            "student_label": slabel,
                            "status": "missing",
                            "total_fields": 0,
                            "correct_fields": 0,
                            "incorrect_fields": 0,
                            "uncertain_fields": 0,
                            "accuracy": None,
                            "wrong_questions": [],
                            "submission_id": None,
                            "photo_url": None,
                            "submission_count": 0,
                            "submissions": [],
                        }
                    )
                    continue
                ovs = sub.get("overrides") or {}
                pg = int(sub["page"])
                tot_f = inc_f = unc_f = 0
                w_qs: list[str] = []
                for fid, rec in sub["run"]["records"].items():
                    if not visible_field(rec):
                        continue
                    tot_f += 1
                    eff_v = ovs[fid]["teacher_verdict"] if fid in ovs else rec["verdict"]
                    meta = field_meta.get(stat_key(sub, fid), {})
                    if eff_v == "incorrect":
                        inc_f += 1
                        w_qs.append(meta.get("question_text", f"第{pg}页·{fid}"))
                    elif eff_v == "uncertain":
                        unc_f += 1
                ok_f = max(0, tot_f - inc_f - unc_f)
                row_status = "incorrect" if inc_f > 0 else ("uncertain" if unc_f > 0 else "clean")
                if not tot_f:
                    row_status = "ungraded"
                elif row_status == "clean" and has_omissions(sub["run"]):
                    row_status = "partial"
                page_roster_rows.append(
                    {
                        "student_id": sid,
                        "student_number": seat,
                        "student_name": sname,
                        "student_label": slabel,
                        "status": row_status,
                        "scope": sub["run"].get("scope", "all"),
                        "total_fields": tot_f,
                        "correct_fields": ok_f,
                        "incorrect_fields": inc_f,
                        "uncertain_fields": unc_f,
                        "accuracy": round(ok_f / tot_f, 4) if tot_f else None,
                        "wrong_questions": w_qs[:4],
                        "omitted": omitted_labels(sub["run"]),
                        "submission_id": sub["id"],
                        "photo_url": f"/api/submissions/{sub['id']}/photo",
                        "submission_count": len(stu_subs),
                        "submissions": [
                            {
                                "id": s["id"],
                                "page": s["page"],
                                "created_at": s.get("created_at") or (s.get("run") or {}).get("created_at") or "",
                                "photo_url": f"/api/submissions/{s['id']}/photo",
                            }
                            for s in stu_subs
                        ],
                    }
                )

        return {
            "class_id": class_id,
            "selected_page": page,
            "latest_page": latest_page,
            "available_pages": available_pages,
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "page_stats": [page_stats[p] for p in sorted(page_stats)],
            "page_roster_rows": page_roster_rows,
            "top_error_fields": top_error_fields,
            "top_error_knowledge": top_error_knowledge,
            "top_error_competencies": top_error_competencies,
            "student_stats": student_stats,
        }

    # --- Teacher: Answer Keys (AI draft + text review, never auto-approved) ---
    @app.get("/api/answer-keys")
    def list_answer_keys(request: Request, workbook_id: str | None = None) -> dict[str, Any]:
        require_teacher(request)
        unassigned = store.list_answer_keys(workbook_id=UNASSIGNED_WORKBOOK_ID)
        with drafting_lock:
            active_jobs = [
                dict(v)
                for v in drafting_jobs.values()
                if workbook_id is None or v["workbook_id"] == workbook_id
            ]
        return {
            "answer_keys": store.list_answer_keys(workbook_id=workbook_id),
            "workbooks": store.list_workbooks(),
            "unassigned_workbook_id": UNASSIGNED_WORKBOOK_ID,
            "unassigned_count": len(unassigned),
            "drafting_jobs": active_jobs,
        }

    def _catalog_for_workbook(workbook_id: str) -> CurriculumCatalog:
        wbs = {w["id"]: w for w in store.list_workbooks()}
        cur_file = str(wbs.get(workbook_id, {}).get("curriculum_file") or "curriculum-g2a.json")
        return CurriculumCatalog.load(cur_file)

    @app.get("/api/answer-keys/{page}")
    def get_answer_key(page: int, request: Request, workbook_id: str = "WB-G2A-2025") -> dict[str, Any]:
        require_teacher(request)
        ak = store.get_answer_key(workbook_id, page)
        if not ak:
            raise HTTPException(status_code=404, detail="答案表不存在")
        cat = _catalog_for_workbook(workbook_id)
        blank_sha = ak.get("blank_photo_sha256") or ak.get("draft_meta", {}).get("source_sha256")
        has_blank = bool(blank_sha and store.photo_path(str(blank_sha)).is_file())
        return {
            "answer_key": ak,
            "answer_groups": answer_groups(ak),
            "answer_group_templates": answer_group_templates(ak),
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

    def _slot_anchors_context(
        workbook_id: str, page: int
    ) -> tuple[dict[str, Any], str | None, Path | None, list[str], Path | None]:
        ak = store.get_answer_key(workbook_id, page)
        if not ak:
            raise HTTPException(status_code=404, detail="答案表不存在")
        blank_sha = ak.get("blank_photo_sha256") or ak.get("draft_meta", {}).get("source_sha256")
        if not blank_sha:
            return ak, None, None, [], None
        p = store.photo_path(str(blank_sha))
        if not p.is_file():
            return ak, str(blank_sha), None, [], None
        all_fids = [
            str(f.get("field_id", ""))
            for q in ak.get("questions", [])
            for f in q.get("fields", [])
            if f.get("field_id")
        ]
        if not all_fids:
            return ak, str(blank_sha), p, [], None
        fids_sig = hashlib.sha256(",".join(all_fids).encode("utf-8")).hexdigest()[:10]
        safe_wb = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in workbook_id)
        cache_dir = store.data_dir / "highlights"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"ak_anchors_{safe_wb}_p{page}_{str(blank_sha)[:12]}_{fids_sig}.json"
        return ak, str(blank_sha), p, all_fids, cache_file

    def review_reference(sub: dict) -> tuple[Path, dict, bool, dict[str, list[int]]] | None:
        frozen = sub["run"].get("frozen_inputs", {}).get("answer_key_sha256")
        if not frozen:
            return None
        try:
            key, _, blank, _, path = _slot_anchors_context(sub["workbook_id"], sub["page"])
            if not blank or not path or not path.is_file() or frozen != _sha256_json(key):
                return None
            cache = json.loads(path.read_text(encoding="utf-8"))
            anchors = cache["anchors"]
            if not isinstance(anchors, dict):
                return None
            qboxes = cache.get("question_boxes")
            if not isinstance(qboxes, dict) or not qboxes:
                try:
                    from .review_context import derive_question_boxes
                    qboxes = derive_question_boxes(key.get("questions", []), anchors)
                except Exception:
                    qboxes = {}
            return (blank, anchors, cache.get("labeled") is True, qboxes)
        except (OSError, ValueError, KeyError, TypeError, HTTPException):
            return None

    def review_neighborhood(sub: dict, photo: Path, fid: str, *, question_only: bool = False) -> list[int] | None:
        ref = review_reference(sub)
        if not ref:
            return None
        blank, anchors, _labeled, qboxes = ref
        try:
            from .review_context import nearby_crop, question_crop

            if not question_only and isinstance(anchors.get(fid), list):
                crop = nearby_crop(blank, photo, anchors[fid])
                if crop:
                    return crop
            # Tier 2 fallback: project the enclosing question-level region when single-slot anchor is missing/unreliable
            for q in scan_questions(sub):
                if any(f.get("field_id") == fid for f in q.get("fields", [])):
                    qid = str(q.get("question_id") or "")
                    if qid and isinstance(qboxes.get(qid), list):
                        return question_crop(blank, photo, qboxes[qid])
                    break
            return None
        except ImportError:
            return None

    def aligned_slots(sub: dict, photo: Path) -> dict:
        ref = review_reference(sub)
        if not ref:
            return {}
        blank, anchors, labeled, _qboxes = ref
        points = tuple((fid, *pt) for fid, pt in sorted(anchors.items())
                       if isinstance(pt, list) and len(pt) == 2
                       and all(type(x) in (float, int) and 0 < x < 1000 for x in pt))
        if not points:
            return {}
        try:
            from .review_context import guard_diagram_slots, result_slots, scan_slots

            questions = scan_questions(sub)
            records = sub["run"]["records"]
            lines = tuple(f["field_id"] for q in questions for f in q["fields"]
                          if records.get(f["field_id"], {}).get("kind") == "open_question"
                          and any(s in (f.get("prompt_label") or "") for s in ("总长", "周长")))
            written = tuple(fid for fid, rec in records.items() if rec.get("method") == "written_line")
            slots = (scan_slots(blank, photo, points, lines, written_lines=written) if written
                     else scan_slots(blank, photo, points, lines))
            results = {f["field_id"] for q in questions for f in q["fields"]
                       if (r := records.get(f["field_id"])) and (r.get("unsafe_digits") or
                           (r.get("kind") == "integer" and not r.get("evidence_box") and not r.get("member_ids")))
                       and (f.get("prompt_label") or "").rstrip().endswith(("=", "＝"))}
            slots = result_slots(blank, photo, anchors, slots, results)
            return guard_diagram_slots(questions, slots, labeled=labeled)
        except ImportError:
            return {}

    @app.get("/api/answer-keys/{page}/slot-anchors")
    def get_answer_key_slot_anchors(
        page: int,
        request: Request,
        workbook_id: str = "WB-G2A-2025",
        refresh: bool = False,
    ) -> dict[str, Any]:
        require_teacher(request)
        ak, _blank_sha, p, all_fids, cache_file = _slot_anchors_context(workbook_id, page)
        if p is None:
            return {"anchors": {}, "has_blank": False}
        if not all_fids or cache_file is None:
            return {"anchors": {}, "has_blank": True}

        if not refresh and cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached.get("anchors"), dict) and cached["anchors"]:
                    return {"anchors": cached["anchors"], "has_blank": True, "cached": True}
            except Exception:
                pass

        try:
            anchors, _ = locate_blank_page_slots(get_vlm(), p, ak)
            qboxes: dict[str, list[int]] = {}
            if anchors:
                try:
                    from .review_context import derive_question_boxes
                    qboxes = derive_question_boxes(ak.get("questions", []), anchors)
                except Exception:
                    qboxes = {}
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"anchors": anchors, "question_boxes": qboxes, "labeled": True}, ensure_ascii=False),
                    encoding="utf-8",
                )
                tmp.replace(cache_file)
            return {"anchors": anchors, "question_boxes": qboxes, "has_blank": True, "cached": False}
        except Exception as exc:
            return {"anchors": {}, "has_blank": True, "error": str(exc)}

    @app.put("/api/answer-keys/{page}/slot-anchors")
    def update_answer_key_slot_anchors(
        page: int,
        body: SlotAnchorsUpdateBody,
        request: Request,
        workbook_id: str = "WB-G2A-2025",
    ) -> dict[str, Any]:
        require_teacher(request)
        _ak, _blank_sha, p, all_fids, cache_file = _slot_anchors_context(workbook_id, page)
        if p is None:
            raise HTTPException(status_code=404, detail="未关联空白原页图")
        if not all_fids or cache_file is None:
            return {"anchors": {}, "has_blank": True, "saved": False}

        valid_set = set(all_fids)
        merged: dict[str, list[int]] = {}
        labeled = False
        if cache_file.is_file():
            try:
                existing = json.loads(cache_file.read_text(encoding="utf-8"))
                labeled = existing.get("labeled") is True
                if isinstance(existing.get("anchors"), dict):
                    for k, v in existing["anchors"].items():
                        if k in valid_set and isinstance(v, (list, tuple)) and len(v) >= 2:
                            merged[k] = [
                                max(5, min(995, int(round(float(v[0]))))),
                                max(5, min(995, int(round(float(v[1]))))),
                            ]
            except Exception:
                pass

        for fid, pt in body.anchors.items():
            if fid not in valid_set or not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                x = max(5, min(995, int(round(float(pt[0])))))
                y = max(5, min(995, int(round(float(pt[1])))))
            except (TypeError, ValueError):
                continue
            merged[fid] = [x, y]

        try:
            from .review_context import derive_question_boxes
            qboxes = derive_question_boxes(_ak.get("questions", []), merged)
        except Exception:
            qboxes = {}
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"anchors": merged, "question_boxes": qboxes, "manual_edited": True, "labeled": labeled},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(cache_file)
        return {"anchors": merged, "question_boxes": qboxes, "has_blank": True, "saved": True}

    @app.get("/api/answer-keys/figures/{figure_sha}.jpg")
    def get_answer_key_figure(figure_sha: str, request: Request) -> Response:
        require_teacher(request)
        if not figure_sha.isalnum() or len(figure_sha) > 80:
            raise HTTPException(status_code=400, detail="配图标识无效")
        p = store.photo_path(figure_sha)
        if not p.is_file():
            raise HTTPException(status_code=404, detail="原题配图不存在")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/queue/status")
    def queue_status(request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        with drafting_lock:
            d_jobs = sorted(
                (dict(v) for v in drafting_jobs.values()),
                key=lambda x: x.get("started_at", ""),
                reverse=True,
            )[:20]
        cp_data = store.list_capture_pages(
            teacher["id"],
            status_filter="actionable",
            is_admin=bool(teacher.get("is_admin")),
        )
        counts = cp_data.get("counts", {})
        ev_counts = store.get_capture_event_queue_counts(
            teacher["id"],
            is_admin=bool(teacher.get("is_admin")),
        )
        waiting = ev_counts["received"] + counts.get("requeued", 0)
        active = max(ev_counts["grading"], counts.get("processing", 0))
        return {
            "drafting_jobs": d_jobs,
            "drafting_running": sum(1 for j in d_jobs if j.get("status") == "drafting"),
            "grading_queue": {
                "received_events": ev_counts["received"],
                "grading_events": ev_counts["grading"],
                "requeued": counts.get("requeued", 0),
                "processing": counts.get("processing", 0),
                "waiting": waiting,
                "active": active,
                "in_flight": waiting + active,
                "graded": counts.get("graded", 0),
                "actionable": cp_data.get("actionable_count", 0),
                "archived_marked": counts.get("archived_marked", 0),
                "skipped_blank": counts.get("skipped_blank", 0),
                "blank_candidate": counts.get("blank_candidate", 0),
            },
        }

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
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=422, detail="图片文件过大（上限 25MB），请压缩后重试")
        try:
            norm_bytes, img_meta = normalize_blank_image_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        blank_sha, saved_path = store.store_photo_bytes(norm_bytes)
        res = _save_blank_placeholder_and_enqueue_draft(
            workbook_id, int(page), str(blank_sha), saved_path, auto_draft=True
        )
        res["image_meta"] = img_meta
        if img_meta.get("low_resolution"):
            res["image_warning"] = (
                f"上传图片分辨率偏低（{img_meta['original_width']}×{img_meta['original_height']}），"
                "可能影响小字或插图识别，建议使用清晰原图"
            )
        return res

    def _schedule_blank_anchor_warmup(workbook_id: str, page: int) -> None:
        """Warm up blank-page slot anchors & question boxes once in background upon key approval."""
        if not enable_worker:
            return
        try:
            ak, _blank_sha, p, all_fids, cache_file = _slot_anchors_context(workbook_id, page)
        except HTTPException:
            return
        if p is None or not all_fids or cache_file is None or cache_file.is_file():
            return

        def _run() -> None:
            try:
                if cache_file.is_file():
                    return
                anchors, _ = locate_blank_page_slots(get_vlm(), p, ak)
                if not anchors:
                    return
                try:
                    from .review_context import derive_question_boxes
                    qboxes = derive_question_boxes(ak.get("questions", []), anchors)
                except Exception:
                    qboxes = {}
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"anchors": anchors, "question_boxes": qboxes, "labeled": True}, ensure_ascii=False),
                    encoding="utf-8",
                )
                tmp.replace(cache_file)
            except Exception as exc:
                logging.warning("Blank anchor warmup failed for %s p%s (%s)", workbook_id, page, type(exc).__name__)

        threading.Thread(target=_run, daemon=True, name=f"pgj-anchor-{page}").start()

    @app.put("/api/answer-keys/{page}")
    def update_or_approve_answer_key(
        page: int,
        body: AnswerKeyApproveBody,
        request: Request,
        workbook_id: str | None = None,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        ak = dict(body.answer_key)
        ak["page"] = page
        if workbook_id:
            ak["workbook_id"] = workbook_id
        ak["status"] = "teacher_approved" if body.approve else "draft"
        cat = _catalog_for_workbook(str(ak.get("workbook_id") or workbook_id or "WB-G2A-2025"))
        disambiguate_single_slot_labels(ak)
        errors = validate_answer_key(ak, catalog=cat)
        if errors:
            raise HTTPException(status_code=422, detail={"validation_errors": errors})
        store.save_answer_key(ak, approved_by=teacher["username"] if body.approve else None)
        requeued = 0
        if body.approve:
            eff_wb = str(ak.get("workbook_id") or workbook_id or "WB-G2A-2025")
            requeued = store.requeue_awaiting_answer_key(
                eff_wb,
                page,
                teacher_id=teacher["id"],
                is_admin=True,
            )
            if requeued > 0:
                worker.wake()
            _schedule_blank_anchor_warmup(eff_wb, page)
        return {"answer_key": ak, "status": ak["status"], "requeued": requeued,
                "answer_groups": answer_groups(ak), "answer_group_templates": answer_group_templates(ak)}

    @app.delete("/api/answer-keys/{page}")
    def delete_answer_key(
        page: int,
        request: Request,
        workbook_id: str = "WB-G2A-2025",
    ) -> dict[str, Any]:
        require_teacher(request)
        ok = store.delete_answer_key(workbook_id, page)
        if not ok:
            raise HTTPException(status_code=404, detail="该作业页不存在")
        return {"ok": True, "workbook_id": workbook_id, "page": page}

    @app.post("/api/answer-keys/{page}/draft-from-blank")
    def draft_answer_key_from_existing_blank(
        page: int,
        request: Request,
        workbook_id: str = "WB-G2A-2025",
    ) -> dict[str, Any]:
        require_teacher(request)
        existing = store.get_answer_key(workbook_id, page)
        if not existing:
            raise HTTPException(status_code=404, detail="该作业页不存在")
        blank_sha = existing.get("blank_photo_sha256") or existing.get("draft_meta", {}).get("source_sha256")
        if not blank_sha:
            raise HTTPException(status_code=422, detail="该作业页未关联空白原页图")
        saved_path = store.photo_path(str(blank_sha))
        if not saved_path.is_file():
            raise HTTPException(status_code=404, detail="空白原页图文件缺失")
        return _save_blank_placeholder_and_enqueue_draft(
            workbook_id, int(page), str(blank_sha), saved_path, auto_draft=True
        )

    @app.post("/api/answer-keys/{page}/reassign")
    def reassign_answer_key(
        page: int,
        body: ReassignAnswerKeyBody,
        request: Request,
    ) -> dict[str, Any]:
        require_teacher(request)
        try:
            ak = store.reassign_answer_key(
                old_workbook_id=body.workbook_id,
                page=page,
                target_workbook_id=body.target_workbook_id,
                target_page=body.target_page,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="原作业页不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"answer_key": ak}

    # --- Teacher: Centralized Exception Review (Grouped by workbook -> page -> question -> field order) ---
    @app.get("/api/review/exceptions")
    def review_exceptions(
        request: Request,
        class_id: str | None = None,
        workbook_id: str | None = None,
        page: int | None = None,
        latest_only: bool = False,
        include_correct: bool = False,
    ) -> Response:
        teacher = require_teacher(request)
        is_admin = bool(teacher.get("is_admin"))
        available_workbooks = store.list_submission_workbooks_for_teacher(
            teacher["id"], class_id=class_id, is_admin=is_admin
        )
        wb_meta = {w["id"]: w for w in available_workbooks}
        wb_order = {w["id"]: idx for idx, w in enumerate(available_workbooks)}
        latest_workbook_id = available_workbooks[0]["id"] if available_workbooks else None
        raw_wb = (workbook_id or "").strip()
        if raw_wb and raw_wb != "all":
            eff_workbook_id: str | None = raw_wb
        elif workbook_id is None and latest_only and latest_workbook_id:
            eff_workbook_id = latest_workbook_id
        else:
            eff_workbook_id = None

        available_pages = store.list_submission_pages_for_teacher(
            teacher["id"], class_id=class_id, workbook_id=eff_workbook_id, is_admin=is_admin
        )
        latest_page = available_pages[0] if available_pages else None
        eff_page = latest_page if (page is None and latest_only) else page
        subs = store.list_submissions_for_teacher(
            teacher["id"], class_id=class_id, workbook_id=eff_workbook_id, page=eff_page, is_admin=is_admin
        )
        subs, ak_cache = project_submissions(subs)
        exc = build_exception_list(_effective_runs_with_overrides(subs))

        # Build field ordering and rubric info per (workbook_id, page)
        students_map = store.get_students_map(teacher["id"], is_admin=is_admin)
        cards: list[dict[str, Any]] = []
        grouped_by_field: dict[tuple, dict[str, Any]] = {}

        for sub in subs:
            wb, pg = sub["workbook_id"], int(sub["page"])
            wb_info = wb_meta.get(wb) or {}
            wb_name = str(wb_info.get("name") or wb)
            wb_tag = str(wb_info.get("prefix_tag") or "")
            digest = sub["run"].get("frozen_inputs", {}).get("answer_key_sha256") or ""
            ak = ak_cache.get((wb, pg, digest))
            stu_key = sub["student_id"] or sub["id"]
            stu_label = students_map.get(stu_key, {}).get("label") or stu_key

            fid_info: dict[str, dict[str, Any]] = {}
            questions = sub["run"].get("display_questions", (ak or {}).get("questions", []))
            if questions:
                rule_by_fid = {fid: r for r in (ak or {}).get("rules", []) for fid in r["field_ids"]}
                for q_idx, q in enumerate(questions):
                    q_display = q.get("title") or f"第 {q_idx + 1} 题"
                    for f_idx, f in enumerate(q.get("fields", [])):
                        fid = f["field_id"]
                        r = rule_by_fid.get(fid, {})
                        expected_text = (
                            f"{format_integer_expected(r)}（{r.get('basis', '')}）"
                            if r.get("kind") == "integer"
                            else (
                                f"{' / '.join(str(x) for x in r.get('accepted', []))}（{r.get('basis', '')}）"
                                if r.get("kind") == "choice"
                                else str(r.get("basis", ""))
                            )
                        )
                        if f.get("member_ids"):
                            expected_text = group_reference(f["member_ids"], f.get("answer_template"),
                                                            rule_by_fid, rule_answer)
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
                if not visible_field(rec):
                    continue
                machine = rec.get("machine_verdict", rec["verdict"])
                ov = sub["overrides"].get(fid)
                eff_state = ov["teacher_verdict"] if ov else rec["verdict"]
                if machine != "correct" or eff_state != "correct" or include_correct:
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
                    hl_url = f"/api/submissions/{sub['id']}/highlight/{info['question_id']}?field_id={fid}&state={eff_state}&mode=focus"
                    q_hl_url = f"/api/submissions/{sub['id']}/highlight/{info['question_id']}?field_id={fid}&state={eff_state}&mode=question"
                    item = {
                        "submission_id": sub["id"],
                        "student_id": sub["student_id"],
                        "student_label": stu_label,
                        "workbook_id": wb,
                        "workbook_name": wb_name,
                        "workbook_tag": wb_tag,
                        "page": pg,
                        "question_id": info["question_id"],
                        "question_title": info["question_title"],
                        "field_id": fid,
                        **({"member_ids": rec["member_ids"]} if rec.get("member_ids") else {}),
                        "prompt_label": info["prompt_label"],
                        "expected_text": info["expected_text"],
                        "status": rec["status"],
                        "literal": rec["literal"],
                        **({"assembled": True} if rec.get("assembled") else {}),
                        "machine_verdict": machine,
                        **({"prior_reviews": rec["prior_reviews"]} if rec.get("prior_reviews") else {}),
                        "review_required": needs_teacher(rec),
                        "initial_review_required": rec.get("initial_review_required", needs_teacher(rec)),
                        "scope": sub["run"].get("scope", "all"),
                        "alternatives": list(dict.fromkeys(
                            r["literal"] for r in rec.get("readings", []) if r.get("literal")
                        )),
                        "corrections": list(dict.fromkeys(
                            r["correction"] for r in rec.get("readings", []) if r.get("correction")
                        )),
                        "effective_verdict": eff_state,
                        "reason": rec["reason"],
                        **({"drawing_note": rec["review_note"]} if rec.get("review_note") else {}),
                        "teacher_verdict": ov["teacher_verdict"] if ov else None,
                        "teacher_note": ov["teacher_note"] if ov else "",
                        "highlight_url": hl_url,
                        "question_highlight_url": q_hl_url,
                        "full_photo_url": f"/api/submissions/{sub['id']}/photo",
                    }
                    # Keep the legacy per-student cards exception-only.
                    if machine != "correct" or eff_state != "correct":
                        grouped_sub[info["question_id"]].append(item)

                    gkey = (wb_order.get(wb, 999), pg, wb, info["q_idx"], info["f_idx"],
                            info["question_id"], override_key(rec, fid), digest)
                    if gkey not in grouped_by_field:
                        grouped_by_field[gkey] = {
                            "workbook_id": wb,
                            "workbook_name": wb_name,
                            "workbook_tag": wb_tag,
                            "page": pg,
                            "question_id": info["question_id"],
                            "question_title": info["question_title"],
                            "field_id": fid,
                            **({"member_ids": rec["member_ids"]} if rec.get("member_ids") else {}),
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
                        "workbook_id": wb,
                        "workbook_name": wb_name,
                        "workbook_tag": wb_tag,
                        "page": pg,
                        "question_id": qid,
                        "question_title": items[0]["question_title"],
                        "highlight_url": items[0]["highlight_url"],
                        "full_photo_url": f"/api/submissions/{sub['id']}/photo",
                        "fields": items,
                    }
                )

        # Sort groups strictly in workbook order: workbook -> page -> question -> field
        ordered_groups = []
        for gkey in sorted(grouped_by_field.keys()):
            g = grouped_by_field[gkey]
            g["items"].sort(key=lambda x: x["student_label"])
            ordered_groups.append(g)

        # On a single page, reuse existing geometry in the background, never start paid
        # historical calls. The foreground can request any image without waiting for this pass.
        if eff_workbook_id and eff_page and ordered_groups:
            for sub in subs:
                if any(needs_teacher(rec)
                       and fid not in sub["overrides"] for fid, rec in sub["run"]["records"].items()):
                    warm_pool.submit(warm_review, sub["id"], teacher["id"], False, sub)

        return private_json(request, {
            "available_classes": [{"id": c["id"], "name": c["name"]} for c in _visible_classes(teacher)],
            "available_workbooks": available_workbooks,
            "latest_workbook_id": latest_workbook_id,
            "selected_workbook_id": eff_workbook_id,
            "available_pages": available_pages,
            "latest_page": latest_page,
            "selected_page": eff_page,
            "teacher_burden_metrics": exc["teacher_burden_metrics"],
            "exception_counts": {x["submission_id"]: x["uncertain_count"] + x["incorrect_count"]
                                 for x in exc["needs_review"]},
            "groups": ordered_groups,
            "cards": cards,
        })

    def save_decision(sub: dict, rec: dict, fid: str, body: OverrideBody | BatchOverrideBody, teacher: dict) -> dict:
        check = None
        if rec.get("member_ids"):
            digest = sub["run"]["frozen_inputs"]["answer_key_sha256"]
            check = (digest, sub["photo_sha256"], rec["member_ids"])
        try:
            return store.save_field_override(
                submission_id=sub["id"], field_id=override_key(rec, fid),
                teacher_verdict=body.verdict, teacher_note=body.note,
                reviewed_by=teacher["username"], unit_review=check,
            )
        except ReviewConflict:
            raise HTTPException(status_code=409, detail="作业或解答位已变化，请刷新后重新核对") from None

    @app.post("/api/review/batch-override")
    def batch_override_fields(body: BatchOverrideBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        is_admin = bool(teacher.get("is_admin"))
        updated = 0
        for item in body.items:
            sub = store.get_submission(item.submission_id, teacher_id=teacher["id"], is_admin=is_admin)
            if not sub:
                continue
            rec = project_submission(sub)["run"]["records"].get(item.field_id)
            if not rec or rec.get("member_ids") != item.member_ids:
                continue
            save_decision(sub, rec, item.field_id, body, teacher)
            updated += 1
        return {"updated": updated, "verdict": body.verdict}

    def report_record(identifier: str, request: Request, *, capture: bool) -> dict:
        """Resolve the current report identity on both the metadata and image requests."""
        teacher = require_teacher(request)
        missing = HTTPException(status_code=404, detail="作业记录不存在", headers={"Cache-Control": "private, no-store"})
        load = store.get_capture_page if capture else store.get_submission
        row = load(identifier, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not row or row["class_id"] not in {c["id"] for c in _visible_classes(teacher)}:
            raise missing
        if capture:
            if (row["status"] not in REPORT_SCAN_STATES or not row["workbook_id"] or not row["page"]
                    or row["student_id"] not in {
                        s["id"] for s in store.list_students_for_class(row["class_id"], include_inactive=False)
                    }):
                raise missing
            rec = row
        else:
            # Apply the report's active-roster and capture-page checks as well
            # as submission ownership. Reject an intervening reassignment.
            rec = store.get_device_scan_record(identifier, allowed_class_ids={row["class_id"]})
            identity = ("id", "class_id", "workbook_id", "page", "student_id", "photo_sha256")
            if not rec or rec["kind"] != "submission" or any(rec[k] != row[k] for k in identity):
                raise missing
            rec = project_submission(rec)
            rec = {**rec, "run": visible_scan_run(rec["run"])}
        if not store.photo_path(rec["photo_sha256"]).is_file():
            raise missing
        return rec

    def report_photo_info(rec: dict) -> dict:
        info = {k: rec[k] for k in ("class_id", "workbook_id", "student_id", "page")}
        # A revision identifies a particular report image, never a credential
        # or a raw storage key. Bind even transitions within the same UI state.
        state = (["submission", student_verdicts(rec["run"], rec["overrides"])]
                 if rec.get("kind") == "submission" else ["capture", rec["status"]])
        revision = _sha256_json(["report-photo-v1", rec["id"], info, state, rec["photo_sha256"]])
        return {**info, "photo_revision": revision}

    def report_photo(identifier: str, request: Request, *, capture: bool) -> Response:
        rec = report_record(identifier, request, capture=capture)
        headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
        if request.headers["X-Report-Revision"] != report_photo_info(rec)["photo_revision"]:
            raise HTTPException(status_code=412, detail="作业记录已变化，请刷新报告", headers=headers)
        try:
            raw = store.photo_path(rec["photo_sha256"]).read_bytes()
        except OSError:
            raise HTTPException(status_code=404, detail="原图文件缺失", headers=headers) from None
        # Check the exact bytes about to be sent, once, after checking access.
        if hashlib.sha256(raw).hexdigest() != rec["photo_sha256"]:
            raise HTTPException(status_code=412, detail="原图文件不匹配", headers=headers)
        mime = "image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
        return Response(raw, media_type=mime, headers=headers)

    @app.get("/api/submissions/{submission_id}/scan")
    def submission_scan(submission_id: str, request: Request) -> Response:
        rec = report_record(submission_id, request, capture=False)
        photo = store.photo_path(rec["photo_sha256"])
        run = rec["run"]
        if "display_questions" not in run:
            key = store.get_answer_key(rec["workbook_id"], rec["page"])
            matched = (key and key.get("status") == "teacher_approved"
                       and _sha256_json(key) == run.get("frozen_inputs", {}).get("answer_key_sha256"))
            run = {**run, "display_questions": key["questions"] if matched else []}
        # A report view must never enqueue a locator request, even on a cache miss.
        detail = scan_detail({**rec, "run": run}, photo, cache_only=True)
        detail.pop("photo_sha256")
        detail.update(report_photo_info(rec))
        return private_json(request, detail)

    @app.get("/api/submissions/{submission_id}/photo")
    def submission_photo(submission_id: str, request: Request) -> Response:
        if "X-Report-Revision" in request.headers:
            return report_photo(submission_id, request, capture=False)
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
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
        sub = store.get_submission(submission_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        photo = store.photo_path(sub["photo_sha256"])
        if not photo.is_file():
            raise HTTPException(status_code=404, detail="原图文件缺失")

        sub = project_submission(sub)
        question = next((q for q in scan_questions(sub) if q["question_id"] == question_id), None)
        field_states = review_states(sub)
        if not question or (field_id and not any(f["field_id"] == field_id for f in question["fields"])):
            return Response(photo.read_bytes(), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Review-Scope": "page"})
        targets = question_targets(question, sub["run"]["records"], field_states)
        # Keep cropping even after teacher overrides a field to 'correct'
        if field_id and field_id in sub["run"]["records"] and not any(t["field_id"] == field_id for t in targets):
            f_meta = next((f for f in (question.get("fields") or []) if f.get("field_id") == field_id), {}) if question else {}
            rec = sub["run"]["records"][field_id]
            targets = list(targets) + [
                {
                    "field_id": field_id,
                    "prompt_label": str(f_meta.get("prompt_label") or ""),
                    "literal": str(rec.get("literal") or ""),
                }
            ]
        boxes = {}
        if field_id:
            # Spot-checking machine-correct answers must never start a paid locator.
            machine_correct = sub["run"]["records"].get(field_id, {}).get("verdict") == "correct"
            boxes = focus_geometry(sub, photo, question, targets, field_id, slots=aligned_slots(sub, photo),
                                   cache_only=machine_correct, whole=mode == "question")
        elif targets:
            fields = [t["field_id"] for t in targets]
            if any(sub["run"]["records"][fid].get("member_ids")
                   or sub["run"]["records"][fid].get("unsafe_digits") for fid in fields):
                region = review_neighborhood(sub, photo, fields[0], question_only=True)
                if region:
                    boxes = {"question_box": region, "exif_transposed": True, "context_only": True}
            elif all(sub["run"]["records"][fid].get("source") == "drawing" for fid in fields):
                boxes = evidence_boxes(sub["run"]["records"], fields)
            else:
                boxes = scan_boxes.get(photo, submission_id, question_id, question.get("title", ""), targets, wait=True)
        # Old links may carry a stale state. Always draw the teacher's stored decision.
        if field_id and field_id not in sub["overrides"] and state in ("correct", "incorrect", "uncertain"):
            field_states[field_id] = state
        eff_mode = mode if mode in ("focus", "question") else ("focus" if field_id else "question")
        rendered = review_images.render(photo, boxes, field_states, field_id, eff_mode)
        scope = ("context" if boxes.get("context_only") else
                 "nearby" if eff_mode == "focus" and boxes.get("nearby") else
                 "field" if eff_mode == "focus" and field_id in (boxes.get("focus_boxes") or {}) else
                 "question" if boxes.get("question_box") else "page")
        return Response(rendered, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Review-Scope": scope})

    @app.post("/api/submissions/{submission_id}/fields/{field_id}/override")
    def override_field(
        submission_id: str,
        field_id: str,
        body: OverrideBody,
        request: Request,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        sub = store.get_submission(submission_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        rec = project_submission(sub)["run"]["records"].get(field_id)
        if not rec:
            raise HTTPException(status_code=404, detail="解答位不存在")
        if rec.get("member_ids") != body.member_ids:
            raise HTTPException(status_code=409, detail="解答位已变化，请刷新后核对完整作答")
        result = save_decision(sub, rec, field_id, body, teacher)
        return {**result, "field_id": field_id}

    @app.post("/api/submissions/{submission_id}/discard-duplicate")
    def discard_duplicate(submission_id: str, body: DiscardDuplicateBody, request: Request) -> dict[str, bool]:
        teacher = require_teacher(request)
        try:
            removed = store.discard_duplicate_submission(
                submission_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")),
                class_id=body.class_id, student_id=body.student_id, workbook_id=body.workbook_id, page=body.page,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail="未找到该份作业，请刷新后核对")
        return {"discarded": True}

    @app.post("/api/submissions/{submission_id}/correct-page")
    def correct_page(submission_id: str, body: CorrectPageBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        try:
            result = store.correct_submission_page(
                submission_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")), page=body.page,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=404, detail="作业不存在或页码已更正，请刷新")
        if result["status"] == "requeued":
            worker.wake()
        return result

    @app.post("/api/submissions/{submission_id}/reassign")
    def reassign_submission(
        submission_id: str,
        body: ReassignSubmissionBody,
        request: Request,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        is_admin = bool(teacher.get("is_admin"))
        sub = store.get_submission(submission_id, teacher_id=teacher["id"], is_admin=is_admin)
        if not sub:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        target_class_id = body.class_id or str(sub["class_id"])
        allowed_cls = {c["id"] for c in _visible_classes(teacher)}
        if target_class_id not in allowed_cls:
            raise HTTPException(status_code=403, detail="无权指定该班级")
        try:
            res = store.reassign_submission_student(
                submission_id,
                new_student_id=body.student_id,
                new_class_id=target_class_id,
                include_sibling_pages=body.include_sibling_pages,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not res:
            raise HTTPException(status_code=404, detail="作业记录不存在")
        return res

    # --- Teacher: Capture Exception Inbox (Unrecognized / Awaiting Answer Key / Archived) ---
    @app.get("/api/capture-pages")
    def list_capture_pages(request: Request, status: str = "actionable", offset: int = 0) -> dict[str, Any]:
        teacher = require_teacher(request)
        if not 0 <= offset <= 2**63 - 1:
            raise HTTPException(status_code=422, detail="照片列表起点无效")
        is_admin = bool(teacher.get("is_admin"))
        data = store.list_capture_pages(teacher["id"], status_filter=status, is_admin=is_admin, offset=offset)
        classes = _visible_classes(teacher)
        students_by_class = {
            c["id"]: store.list_students_for_class(c["id"], include_inactive=False) for c in classes
        }
        workbooks = store.list_workbooks()
        left_headers = store.pending_left_headers(
            [it["id"] for it in data["items"] if it["status"] == "unknown_student" and it["position"] == 2],
            teacher_id=teacher["id"], is_admin=is_admin,
        )
        for it in data["items"]:
            it["photo_url"] = f"/api/capture-pages/{it['id']}/photo"
            if it["error_message"] == PRECHECK_FAILED:
                it["needs_unmarked_confirmation"] = True
                it["error_message"] = "整页预检失败，请核对学号、册别和作答。已批改的作业请勿重批。"
                if it["class_id"] in students_by_class and it.get("detected_student_no"):
                    # Resolve again against the active roster. This is a form suggestion only.
                    it["suggested_student_id"] = store.find_student_by_seat_no(
                        it["class_id"], it["detected_student_no"]
                    )
            if it["id"] in left_headers:
                it["left_header_url"] = f"/api/capture-pages/{it['id']}/left-header"
        return {
            **data,
            "classes": classes,
            "students_by_class": students_by_class,
            "workbooks": workbooks,
        }

    @app.get("/api/capture-pages/{page_id}/scan")
    def capture_page_scan(page_id: str, request: Request) -> Response:
        rec = report_record(page_id, request, capture=True)
        return private_json(request, {**report_photo_info(rec), "state": REPORT_SCAN_STATES[rec["status"]]})

    @app.get("/api/capture-pages/{page_id}/photo")
    def capture_page_photo(page_id: str, request: Request) -> Response:
        if "X-Report-Revision" in request.headers:
            return report_photo(page_id, request, capture=True)
        teacher = require_teacher(request)
        cp = store.get_capture_page(page_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not cp:
            raise HTTPException(status_code=404, detail="采集记录不存在")
        p = store.photo_path(cp["photo_sha256"])
        if not p.is_file():
            raise HTTPException(status_code=404, detail="原图文件缺失")
        return Response(p.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/capture-pages/{page_id}/left-header")
    def pending_left_header(page_id: str, request: Request) -> Response:
        from PIL import Image

        teacher = require_teacher(request)
        digest = store.pending_left_headers(
            [page_id], teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")),
        ).get(page_id)
        if not digest:
            raise HTTPException(status_code=404, detail="同拍页眉不可用")
        try:
            raw = store.photo_path(digest).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Photo changed")
            with Image.open(io.BytesIO(raw)) as im:
                corner = im.crop((0, 0, round(im.width * .45), round(im.height * .20))).convert("RGB")
                corner.thumbnail((960, 560))
                out = io.BytesIO()
                corner.save(out, format="JPEG", quality=92)
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(status_code=404, detail="同拍页眉不可用") from None
        return Response(out.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    @app.post("/api/capture-pages/{page_id}/resolve")
    def resolve_capture_page(
        page_id: str,
        body: ResolveCapturePageBody,
        request: Request,
    ) -> dict[str, Any]:
        teacher = require_teacher(request)
        is_admin = bool(teacher.get("is_admin"))
        if body.class_id is not None:
            allowed_cls = {c["id"] for c in _visible_classes(teacher)}
            if body.class_id not in allowed_cls:
                raise HTTPException(status_code=403, detail="无权指定该班级")
        try:
            updated = store.resolve_capture_page(
                page_id,
                teacher_id=teacher["id"],
                is_admin=is_admin,
                class_id=body.class_id,
                student_id=body.student_id,
                workbook_id=body.workbook_id,
                page=body.page,
                force_unmarked=body.force_unmarked,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="采集记录不存在")
        worker.wake()
        return {"item": updated}

    @app.post("/api/capture-pages/{page_id}/discard")
    def discard_capture_page(page_id: str, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        ok = store.discard_capture_page(page_id, teacher_id=teacher["id"], is_admin=bool(teacher.get("is_admin")))
        if not ok:
            raise HTTPException(status_code=404, detail="采集记录不存在")
        return {"ok": True}

    @app.post("/api/capture-pages/requeue-page")
    def requeue_awaiting_page(body: RequeuePageBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        cnt = store.requeue_awaiting_answer_key(
            body.workbook_id,
            body.page,
            teacher_id=teacher["id"],
            is_admin=bool(teacher.get("is_admin")),
        )
        if cnt > 0:
            worker.wake()
        return {"requeued": cnt}

    # --- Management: Workbooks, Roster, Devices, Admin Accounts ---
    def require_admin(request: Request) -> dict[str, Any]:
        t = require_teacher(request)
        if not t.get("is_admin"):
            raise HTTPException(status_code=403, detail="仅管理员可操作")
        return t

    @app.get("/api/workbooks")
    def list_workbooks(request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        classes = _visible_classes(teacher)
        class_bindings = {c["id"]: store.get_class_workbooks(c["id"]) for c in classes}
        return {"workbooks": store.list_workbooks(), "classes": classes, "class_bindings": class_bindings}

    @app.post("/api/workbooks")
    def upsert_workbook(body: WorkbookBody, request: Request) -> dict[str, Any]:
        require_admin(request)
        wb = store.upsert_workbook(
            workbook_id=body.id,
            name=body.name,
            grade=body.grade,
            curriculum_file=body.curriculum_file,
            prefix_tag=body.prefix_tag,
        )
        return {"workbook": wb}

    @app.delete("/api/workbooks/{workbook_id}")
    def delete_workbook(workbook_id: str, request: Request) -> dict[str, Any]:
        require_admin(request)
        try:
            res = store.delete_workbook(workbook_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not res["deleted"]:
            raise HTTPException(status_code=404, detail="作业本不存在")
        return {"ok": True, "id": workbook_id, "detached_pages": res["detached_pages"]}

    @app.put("/api/classes/{class_id}/workbooks")
    def set_class_workbooks(class_id: str, body: ClassWorkbooksBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        allowed = {c["id"] for c in _visible_classes(teacher)}
        if class_id not in allowed:
            raise HTTPException(status_code=403, detail="无权管理该班级")
        bindings = store.set_class_workbooks(
            class_id, body.workbook_ids, default_workbook_id=body.default_workbook_id
        )
        return {"class_id": class_id, "workbooks": bindings}

    @app.get("/api/classes/{class_id}/students")
    def list_class_students(class_id: str, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        allowed = {c["id"] for c in _visible_classes(teacher)}
        if class_id not in allowed:
            raise HTTPException(status_code=403, detail="无权查看该班级名单")
        return {"class_id": class_id, "students": store.list_students_for_class(class_id, include_inactive=True)}

    @app.post("/api/classes/{class_id}/students/import")
    def import_class_students(class_id: str, body: StudentImportBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        allowed = {c["id"] for c in _visible_classes(teacher)}
        if class_id not in allowed:
            raise HTTPException(status_code=403, detail="无权导入该班级名单")
        parsed_rows: list[tuple[str, str]] = []
        if body.rows:
            for r in body.rows:
                if len(r) >= 2:
                    parsed_rows.append((str(r[0]), str(r[1])))
        elif body.text.strip():
            for line in body.text.strip().splitlines():
                s = line.strip()
                if not s:
                    continue
                if "\t" in s:
                    parts = [p.strip() for p in s.split("\t") if p.strip()]
                elif "," in s:
                    parts = [p.strip() for p in s.split(",") if p.strip()]
                elif "，" in s:
                    parts = [p.strip() for p in s.split("，") if p.strip()]
                else:
                    parts = s.split()
                if len(parts) < 2:
                    continue
                if parts[0] in ("学号", "座号", "编号") and parts[1] in ("姓名", "名字"):
                    continue
                parsed_rows.append((parts[0], parts[1]))
        result = store.bulk_import_students(class_id, parsed_rows)
        if result["conflicts"]:
            raise HTTPException(status_code=409, detail={"conflicts": result["conflicts"]})
        return result

    @app.patch("/api/students/{student_id}")
    def update_student(student_id: str, body: StudentUpdateBody, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        try:
            return store.update_student(
                student_id,
                teacher_id=teacher["id"],
                seat_no=body.seat_no,
                name=body.name,
                is_admin=bool(teacher.get("is_admin")),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="学生不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/students/{student_id}/archive")
    def archive_student(student_id: str, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        try:
            return store.set_student_active(
                student_id, teacher_id=teacher["id"], active=False, is_admin=bool(teacher.get("is_admin"))
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="学生不存在") from exc

    @app.post("/api/students/{student_id}/restore")
    def restore_student(student_id: str, request: Request) -> dict[str, Any]:
        teacher = require_teacher(request)
        try:
            return store.set_student_active(
                student_id, teacher_id=teacher["id"], active=True, is_admin=bool(teacher.get("is_admin"))
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="学生不存在") from exc

    @app.get("/api/devices")
    def list_devices(request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        return {
            "devices": store.list_devices_for_teacher(admin["id"], is_admin=True),
            "classes": _visible_classes(admin),
        }

    @app.post("/api/devices")
    def create_device_token(body: DeviceCreateBody, request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        allowed_own = {c["id"] for c in _visible_classes(admin)}
        if body.class_id not in allowed_own:
            raise HTTPException(status_code=403, detail="无权为该班级签发设备")
        extra = [cid for cid in body.allowed_class_ids if cid in allowed_own]
        if body.unlabeled_class_id is not None and body.unlabeled_class_id not in [body.class_id, *extra]:
            raise HTTPException(status_code=422, detail="只写学号的默认班须在设备授权范围内")
        raw_token = store.issue_device_token(
            device_id=body.device_id.strip(),
            teacher_id=admin["id"],
            class_id=body.class_id,
            allowed_class_ids=extra,
            unlabeled_class_id=body.unlabeled_class_id,
        )
        return {
            "device_id": body.device_id.strip(),
            "class_id": body.class_id,
            "allowed_class_ids": list(dict.fromkeys([body.class_id, *extra])),
            "unlabeled_class_id": body.unlabeled_class_id,
            "token": raw_token,
        }

    @app.patch("/api/devices/{device_id}/classes")
    def update_device_classes(device_id: str, body: DeviceUpdateClassesBody, request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        allowed_own = {c["id"] for c in _visible_classes(admin)}
        if body.class_id not in allowed_own:
            raise HTTPException(status_code=403, detail="无权绑定该班级")
        extra = [cid for cid in body.allowed_class_ids if cid in allowed_own]
        try:
            return store.update_device_classes(
                device_id,
                teacher_id=admin["id"],
                class_id=body.class_id,
                allowed_class_ids=extra,
                is_admin=True,
                unlabeled_class_id=body.unlabeled_class_id,
                preserve_unlabeled="unlabeled_class_id" not in body.model_fields_set,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="设备不存在或已吊销") from exc

    @app.post("/api/devices/{device_id}/revoke")
    def revoke_device(device_id: str, request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        ok = store.revoke_device(device_id, teacher_id=admin["id"], is_admin=True)
        if not ok:
            raise HTTPException(status_code=404, detail="设备不存在或已吊销")
        return {"ok": True}

    @app.get("/api/admin/teachers")
    def admin_list_teachers(request: Request) -> dict[str, Any]:
        require_admin(request)
        return {"teachers": store.list_teachers()}

    @app.post("/api/admin/teachers")
    def admin_create_teacher(body: AdminCreateTeacherBody, request: Request) -> dict[str, Any]:
        require_admin(request)
        import secrets as _sec

        tid = f"t-{_sec.token_hex(6)}"
        try:
            t = store.create_teacher(
                teacher_id=tid,
                username=body.username.strip(),
                display_name=body.display_name.strip(),
                password=body.password,
                is_admin=body.is_admin,
            )
            return {"teacher": t}
        except Exception as exc:
            raise HTTPException(status_code=409, detail=f"创建失败（账号可能已存在）：{exc}") from exc

    @app.post("/api/admin/teachers/{teacher_id}/toggle")
    def admin_toggle_teacher(teacher_id: str, request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        if teacher_id == admin["id"]:
            raise HTTPException(status_code=400, detail="不能停用当前登录的管理员账号")
        teachers = {t["id"]: t for t in store.list_teachers()}
        if teacher_id not in teachers:
            raise HTTPException(status_code=404, detail="教师不存在")
        new_state = not teachers[teacher_id]["enabled"]
        store.set_teacher_enabled(teacher_id, new_state)
        return {"teacher_id": teacher_id, "enabled": new_state}

    @app.post("/api/admin/teachers/{teacher_id}/reset-password")
    def admin_reset_password(
        teacher_id: str,
        body: AdminResetPasswordBody,
        request: Request,
    ) -> dict[str, Any]:
        require_admin(request)
        ok = store.reset_teacher_password(teacher_id, body.password)
        if not ok:
            raise HTTPException(status_code=404, detail="教师不存在")
        return {"ok": True}

    @app.post("/api/admin/classes")
    def admin_create_class(body: AdminCreateClassBody, request: Request) -> dict[str, Any]:
        admin = require_admin(request)
        import secrets as _sec

        cid = f"cls-{_sec.token_hex(5)}"
        owner_id = (body.teacher_id or "").strip() or admin["id"]
        cls = store.create_class(
            class_id=cid,
            teacher_id=owner_id,
            name=body.name.strip(),
            workbook_id=body.workbook_id,
        )
        store.set_class_workbooks(cid, [body.workbook_id], default_workbook_id=body.workbook_id)
        return {"class": cls}

    return app

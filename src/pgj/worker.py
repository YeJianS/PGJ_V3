"""Background async grading worker: single-page precheck, silent D39/blank routing, multi-class & prefix matching."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from .service import grade_submission
from .storage import PGJStore
from .vlm import VLMClient

PRECHECK_SYSTEM_PROMPT = (
    "你是小学作业本页面预检助手。请快速观察这张作业照片，仅输出合法 JSON：\n"
    "{\n"
    "  \"page\": 印刷页码整数（如 45、54，无法看清填 null）,\n"
    "  \"workbook_prefix\": 页码前或页顶手写的作业本简称前缀（如“经典”，没有手写前缀填 null）,\n"
    "  \"class_label\": 页面顶部手写的班级标识（如 \"205\"、\"206\"、\"二(5)\"，没有填 null）,\n"
    "  \"student_number\": 页面顶部手写的学号字符串（如 \"05\"、\"41\"，没有填 null）,\n"
    "  \"is_blank_unwritten\": 布尔值（若页面上学生几乎完全未动笔作答、为空白练习页，填 true，否则填 false）,\n"
    "  \"already_teacher_marked\": 布尔值（若该页有【超过 50% 题目】带有教师红笔批改痕迹，如红勾、红叉、红笔订正或红笔等第，填 true；仅有零星红线/个别红圈填 false）,\n"
    "  \"has_blue_star\": 布尔值（若页面上方盖有教师的蓝色五角星满分印章，填 true，否则填 false）\n"
    "}"
)


def inspect_page_header(client: VLMClient, image_path: Path) -> dict[str, Any]:
    """Single-call precheck: page, workbook prefix, class, student no, blank, >50% red marks, blue star."""
    resp = client.call_json(
        system_prompt=PRECHECK_SYSTEM_PROMPT,
        user_text="请识别本页的印刷页码、页码前手写作业本前缀、顶部手写班级与学号、是否为空白未做页、是否超过50%题目已有教师红笔批改，以及上方是否有蓝色五角星章。",
        image_bytes=image_path.read_bytes(),
        enable_thinking=False,
        temperature=0.0,
        max_tokens=320,
    )
    p = resp.parsed_json
    raw_page = p.get("page")
    page: int | None = None
    if isinstance(raw_page, int) and raw_page > 0:
        page = raw_page
    elif isinstance(raw_page, str) and raw_page.strip().isdigit():
        page = int(raw_page.strip())

    def _clean_opt(val: Any) -> str | None:
        if val in (None, "", "null", "None"):
            return None
        s = str(val).strip()
        return s or None

    return {
        "page": page,
        "workbook_prefix": _clean_opt(p.get("workbook_prefix")),
        "class_label": _clean_opt(p.get("class_label")),
        "student_number": _clean_opt(p.get("student_number")),
        "is_blank_unwritten": bool(p.get("is_blank_unwritten", False)),
        "already_teacher_marked": bool(p.get("already_teacher_marked", False)),
        "has_blue_star": bool(p.get("has_blue_star", False)),
    }


BLANK_SOURCE_INSPECT_SYSTEM = (
    "你是小学数学作业本空白底页识别助手。请观察这张作业本扫描页，仅输出合法 JSON：\n"
    "{\n"
    "  \"page\": 印刷页码整数（如 54、55；封面/目录/无页码填 null）,\n"
    "  \"workbook_prefix\": 页顶或页码旁手写的作业本简称前缀（如“经典”，无则填 null）,\n"
    "  \"is_empty_non_question_page\": 布尔值（若整页完全没有印刷练习题，如纯空白纸/封面/封底，填 true；只要印有题目填 false）,\n"
    "  \"workbook_id\": \"从候选作业本列表中选出最匹配的 id（结合手写前缀、版式、单元标题及题目所属年级知识点判断，如二年级表内乘除/厘米米 vs 三年级线与角/分数/毫米分米千米/多位数乘一位数；无法区分填 null）\"\n"
    "}"
)


def inspect_blank_source_page(
    client: VLMClient,
    image_path: Path,
    candidate_workbooks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Identify printed page number and matching workbook_id for a collector blank source page."""
    wb_desc = "\n".join(
        f"- id={w['id']} | 名称={w.get('name', '')} | 年级={w.get('grade', '')}年级 | 手写前缀={w.get('prefix_tag') or '无'}"
        for w in candidate_workbooks
    )
    resp = client.call_json(
        system_prompt=BLANK_SOURCE_INSPECT_SYSTEM,
        user_text=f"候选作业本列表：\n{wb_desc or '（无）'}\n\n请识别本空白底页的印刷页码、是否有题目及最匹配的作业本 id。",
        image_bytes=image_path.read_bytes(),
        enable_thinking=False,
        temperature=0.0,
        max_tokens=256,
    )
    p = resp.parsed_json
    raw_page = p.get("page")
    page: int | None = None
    if isinstance(raw_page, int) and raw_page > 0:
        page = raw_page
    elif isinstance(raw_page, str) and raw_page.strip().isdigit():
        page = int(raw_page.strip())

    def _clean(val: Any) -> str | None:
        if val in (None, "", "null", "None"):
            return None
        s = str(val).strip()
        return s or None

    valid_ids = {str(w["id"]) for w in candidate_workbooks}
    wb_id = _clean(p.get("workbook_id"))
    if wb_id not in valid_ids:
        wb_id = None
    pref = _clean(p.get("workbook_prefix"))
    if pref:
        for w in candidate_workbooks:
            tag = str(w.get("prefix_tag") or "").strip()
            if tag and (tag in pref or pref in tag):
                wb_id = str(w["id"])
                break
    if wb_id is None and len(candidate_workbooks) == 1:
        wb_id = str(candidate_workbooks[0]["id"])

    return {
        "page": page,
        "workbook_prefix": pref,
        "is_empty_non_question_page": bool(p.get("is_empty_non_question_page", False)),
        "workbook_id": wb_id,
    }


class GradingWorker:
    """Single-thread background queue worker that never blocks collector uploads."""

    def __init__(
        self,
        store: PGJStore,
        vlm_factory: Callable[[], VLMClient],
        *,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.store = store
        self.vlm_factory = vlm_factory
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="pgj-grading-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def wake(self) -> None:
        self._wake_event.set()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            processed = self.process_one()
            if not processed:
                self._wake_event.wait(timeout=self.poll_interval_seconds)
                self._wake_event.clear()

    def _grade_single_page(
        self,
        client: VLMClient,
        *,
        page_id: str,
        event_id: str,
        position: int,
        teacher_id: str,
        class_id: str | None,
        workbook_id: str | None,
        page: int | None,
        student_id: str | None,
        photo_sha256: str,
        detected_class: str | None = None,
        detected_student_no: str | None = None,
        detected_prefix: str | None = None,
        has_blue_star: bool = False,
        force_unmarked: bool = False,
    ) -> str:
        """Route or grade one resolved capture_page record and persist its status."""
        img_path = self.store.photo_path(photo_sha256)
        if not img_path.is_file():
            self.store.upsert_capture_page(
                page_id=page_id,
                event_id=event_id,
                position=position,
                teacher_id=teacher_id,
                class_id=class_id,
                workbook_id=workbook_id,
                page=page,
                student_id=student_id,
                photo_sha256=photo_sha256,
                status="failed",
                detected_class=detected_class,
                detected_student_no=detected_student_no,
                detected_prefix=detected_prefix,
                has_blue_star=has_blue_star,
                force_unmarked=force_unmarked,
                error_message="原图文件缺失",
            )
            return "failed"

        if not class_id:
            self.store.upsert_capture_page(
                page_id=page_id,
                event_id=event_id,
                position=position,
                teacher_id=teacher_id,
                class_id=None,
                workbook_id=workbook_id,
                page=page,
                student_id=None,
                photo_sha256=photo_sha256,
                status="unknown_class",
                detected_class=detected_class,
                detected_student_no=detected_student_no,
                detected_prefix=detected_prefix,
                has_blue_star=has_blue_star,
                force_unmarked=force_unmarked,
                error_message="多班设备未识别到有效班级",
            )
            return "unknown_class"

        eff_wb = workbook_id or self.store.resolve_workbook_for_class(class_id, detected_prefix)

        if page is None:
            self.store.upsert_capture_page(
                page_id=page_id,
                event_id=event_id,
                position=position,
                teacher_id=teacher_id,
                class_id=class_id,
                workbook_id=eff_wb,
                page=None,
                student_id=student_id,
                photo_sha256=photo_sha256,
                status="unknown_page",
                detected_class=detected_class,
                detected_student_no=detected_student_no,
                detected_prefix=detected_prefix,
                has_blue_star=has_blue_star,
                force_unmarked=force_unmarked,
                error_message="未识别到印刷页码",
            )
            return "unknown_page"

        ak = self.store.get_answer_key(eff_wb, page)
        if not ak or ak.get("status") != "teacher_approved":
            self.store.upsert_capture_page(
                page_id=page_id,
                event_id=event_id,
                position=position,
                teacher_id=teacher_id,
                class_id=class_id,
                workbook_id=eff_wb,
                page=page,
                student_id=student_id,
                photo_sha256=photo_sha256,
                status="awaiting_answer_key",
                detected_class=detected_class,
                detected_student_no=detected_student_no,
                detected_prefix=detected_prefix,
                has_blue_star=has_blue_star,
                force_unmarked=force_unmarked,
                error_message=f"第 {page} 页尚无已发布答案表",
            )
            return "awaiting_answer_key"

        if not student_id:
            self.store.upsert_capture_page(
                page_id=page_id,
                event_id=event_id,
                position=position,
                teacher_id=teacher_id,
                class_id=class_id,
                workbook_id=eff_wb,
                page=page,
                student_id=None,
                photo_sha256=photo_sha256,
                status="unknown_student",
                detected_class=detected_class,
                detected_student_no=detected_student_no,
                detected_prefix=detected_prefix,
                has_blue_star=has_blue_star,
                force_unmarked=force_unmarked,
                error_message="未识别到学号或学号不在本班名单中",
            )
            return "unknown_student"

        capture_page = dict(
            page_id=page_id, event_id=event_id, position=position, teacher_id=teacher_id,
            class_id=class_id, workbook_id=eff_wb, page=page, student_id=student_id,
            photo_sha256=photo_sha256, detected_class=detected_class, detected_student_no=detected_student_no,
            detected_prefix=detected_prefix, has_blue_star=has_blue_star, force_unmarked=force_unmarked,
        )
        self.store.upsert_capture_page(**capture_page, status="processing")
        try:
            run = grade_submission(
                client, submission_id=page_id, image_path=img_path, answer_key=ak, enable_local_reread=False,
            )
            self.store.save_submission(
                submission_id=page_id, teacher_id=teacher_id, class_id=class_id, student_id=student_id, run=run,
            )
        except Exception as exc:
            self.store.upsert_capture_page(**capture_page, status="failed", error_message=type(exc).__name__)
            return "failed"
        self.store.upsert_capture_page(**capture_page, status="graded", submission_id=page_id)
        return "graded"

    def _process_requeued_page(self, cp: dict[str, Any]) -> bool:
        try:
            client = self.vlm_factory()
            self._grade_single_page(
                client,
                page_id=cp["id"],
                event_id=cp["event_id"],
                position=int(cp["position"]),
                teacher_id=cp["teacher_id"],
                class_id=cp["class_id"],
                workbook_id=cp["workbook_id"],
                page=cp["page"],
                student_id=cp["student_id"],
                photo_sha256=cp["photo_sha256"],
                detected_class=cp.get("detected_class"),
                detected_student_no=cp.get("detected_student_no"),
                detected_prefix=cp.get("detected_prefix"),
                has_blue_star=bool(cp.get("has_blue_star")),
                force_unmarked=bool(cp.get("force_unmarked")),
            )
        except Exception as exc:
            self.store.upsert_capture_page(
                page_id=cp["id"],
                event_id=cp["event_id"],
                position=int(cp["position"]),
                teacher_id=cp["teacher_id"],
                class_id=cp["class_id"],
                workbook_id=cp["workbook_id"],
                page=cp["page"],
                student_id=cp["student_id"],
                photo_sha256=cp["photo_sha256"],
                status="failed",
                detected_class=cp.get("detected_class"),
                detected_student_no=cp.get("detected_student_no"),
                detected_prefix=cp.get("detected_prefix"),
                has_blue_star=bool(cp.get("has_blue_star")),
                force_unmarked=bool(cp.get("force_unmarked")),
                error_message=f"{type(exc).__name__}: {exc}",
            )
        return True

    def process_one(self) -> bool:
        """Process one requeued capture page or one received capture event. Returns True if work was claimed."""
        requeued = self.store.claim_next_requeued_capture_page()
        if requeued:
            return self._process_requeued_page(requeued)

        ev = self.store.claim_next_received_event()
        if not ev:
            return False

        event_id = ev["event_id"]
        fallback_class_id = ev["class_id"]
        teacher_id = ev["teacher_id"]
        device_id = ev["device_id"]
        shas = ev["page_shas"] or [ev["original_sha256"]]
        allowed_classes = self.store.get_device_allowed_classes(device_id, teacher_id, fallback_class_id)
        class_owner_map = {str(c["id"]): str(c["teacher_id"]) for c in allowed_classes if c.get("teacher_id")}

        try:
            client = self.vlm_factory()
            # Pass 1: Precheck all pages in the same spread so sibling pages can share handwritten class & student no
            headers: list[tuple[int, str, dict[str, Any] | None]] = []
            for idx, sha in enumerate(shas, start=1):
                img_path = self.store.photo_path(sha)
                if not img_path.is_file():
                    headers.append((idx, sha, None))
                else:
                    headers.append((idx, sha, inspect_page_header(client, img_path)))

            shared_class = next((h["class_label"] for _, _, h in headers if h and h.get("class_label")), None)
            shared_student = next((h["student_number"] for _, _, h in headers if h and h.get("student_number")), None)

            statuses: list[str] = []
            for idx, sha, h in headers:
                page_id = f"{event_id}-p{idx}"
                if h is None:
                    self.store.upsert_capture_page(
                        page_id=page_id,
                        event_id=event_id,
                        position=idx,
                        teacher_id=teacher_id,
                        class_id=fallback_class_id if len(allowed_classes) == 1 else None,
                        workbook_id=None,
                        page=None,
                        student_id=None,
                        photo_sha256=sha,
                        status="failed",
                        error_message="原图文件缺失",
                    )
                    statuses.append("failed")
                    continue

                eff_class_label = h["class_label"] or shared_class
                eff_student_no = h["student_number"] or shared_student
                eff_class_id = self.store.match_class_label(allowed_classes, eff_class_label)
                eff_teacher_id = class_owner_map.get(eff_class_id, teacher_id) if eff_class_id else teacher_id
                eff_wb = (
                    self.store.resolve_workbook_for_class(eff_class_id, h["workbook_prefix"])
                    if eff_class_id
                    else None
                )
                eff_stu_id = (
                    self.store.find_student_by_seat_no(eff_class_id, eff_student_no)
                    if eff_class_id
                    else None
                )

                # Silent Rule 1: D39 (>50% teacher red marks) -> archive directly with blue-star flag, never enter inbox
                if h["already_teacher_marked"]:
                    self.store.upsert_capture_page(
                        page_id=page_id,
                        event_id=event_id,
                        position=idx,
                        teacher_id=eff_teacher_id,
                        class_id=eff_class_id,
                        workbook_id=eff_wb,
                        page=h["page"],
                        student_id=eff_stu_id,
                        photo_sha256=sha,
                        status="archived_marked",
                        detected_class=eff_class_label,
                        detected_student_no=eff_student_no,
                        detected_prefix=h["workbook_prefix"],
                        has_blue_star=h["has_blue_star"],
                    )
                    statuses.append("archived_marked")
                    continue

                # Silent Rule 2: Blank unwritten page -> skip silently, never enter inbox
                if h["is_blank_unwritten"]:
                    self.store.upsert_capture_page(
                        page_id=page_id,
                        event_id=event_id,
                        position=idx,
                        teacher_id=eff_teacher_id,
                        class_id=eff_class_id,
                        workbook_id=eff_wb,
                        page=h["page"],
                        student_id=eff_stu_id,
                        photo_sha256=sha,
                        status="skipped_blank",
                        detected_class=eff_class_label,
                        detected_student_no=eff_student_no,
                        detected_prefix=h["workbook_prefix"],
                        has_blue_star=False,
                    )
                    statuses.append("skipped_blank")
                    continue

                st = self._grade_single_page(
                    client,
                    page_id=page_id,
                    event_id=event_id,
                    position=idx,
                    teacher_id=eff_teacher_id,
                    class_id=eff_class_id,
                    workbook_id=eff_wb,
                    page=h["page"],
                    student_id=eff_stu_id,
                    photo_sha256=sha,
                    detected_class=eff_class_label,
                    detected_student_no=eff_student_no,
                    detected_prefix=h["workbook_prefix"],
                    has_blue_star=h["has_blue_star"],
                )
                statuses.append(st)

            if "graded" in statuses:
                final_status = "graded"
            elif "archived_marked" in statuses and all(s in ("archived_marked", "skipped_blank") for s in statuses):
                final_status = "archived_marked"
            elif all(s == "skipped_blank" for s in statuses):
                final_status = "skipped_blank"
            elif "awaiting_answer_key" in statuses:
                final_status = "awaiting_answer_key"
            elif any(s in ("unknown_class", "unknown_student", "unknown_page") for s in statuses):
                final_status = next(s for s in statuses if s in ("unknown_class", "unknown_student", "unknown_page"))
            else:
                final_status = "failed"
            self.store.update_capture_event_status(event_id, final_status)
        except Exception:
            self.store.update_capture_event_status(event_id, "failed")
        return True

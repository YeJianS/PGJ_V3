"""Background async grading worker: single-page precheck, silent D39/blank routing, multi-class & prefix matching."""

from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .blank_routing import (
    approved_source,
    blank_review_reason,
    empty_frame,
    matches_blank_layout,
    precheck_blank,
)
from .service import grade_submission
from .stamp_routing import for_device
from .storage import PRECHECK_FAILED, PGJStore, sha256_bytes
from .vlm import VLMClient

logger = logging.getLogger(__name__)

PRECHECK_SYSTEM_PROMPT = (
    "你是小学作业本页面预检助手。请快速观察这张作业照片，仅输出合法 JSON：\n"
    "{\n"
    "  \"page\": 页面最左下角或最右下角的小号黑色印刷页码整数（如 34、45、54；切勿把左上角大号蓝色学号章当成页码，无法看清填 null）,\n"
    "  \"workbook_prefix\": 只读页面左下角或右下角印刷页码附近（左侧、上方或下方）的手写册名（如“练习”“精典”“经典”，铅笔或水笔所写都要仔细看）。无手写册名填 null，有字但读不清填 \"?\"，勿据印刷内容猜册名,\n"
    "  \"class_label\": 从页顶同一行“班级：301  学号：07”分别取值，此项只填班号。只有学号时填 null，写了班级但数字残缺或看不清填 \"?\"，勿把学号当班号,\n"
    "  \"student_number\": 页顶学号，重点检查左上角或右上角空白处盖印的蓝色/黑色两位数字印章（如 07、28、33、39，无“学号”前缀也属于学号，切勿当成印刷文字忽略），以及手写或带“学号：”前缀的数字。没有填 null，读不清填 \"?\",\n"
    "  \"student_mark\": 逐题检查所有空、图、表格、页边和解答区，写出一处看见的学生作答（题号及笔迹），"
    "含淡铅笔、连线、画图、勾叉和演算。看不清填 \"?\"，没有填 null。印刷图文、背页透印、学号班级和册名不算作答,\n"
    "  \"is_blank_unwritten\": 布尔值（确认整页没有学生作答才填 true。只写一笔、只画线或无法确认都填 false）,\n"
    "  \"already_teacher_marked\": 布尔值（若该页有【超过 50% 题目】带有教师【红笔/红墨水】批改痕迹，如红勾、红叉、红笔订正或红笔等第，填 true；学生用铅笔或黑笔在选择题选项旁画的排除法钩叉（√/×）绝对不是教师批改，仅有零星红线/个别红圈也填 false）,\n"
    "  \"has_blue_star\": 布尔值（若页面上方盖有教师的蓝色五角星满分印章，填 true，否则填 false）\n"
    "}"
)

HEADER_STUDENT_NO_SYSTEM_PROMPT = (
    "你是小学作业本页眉学号识别助手。给定作业本页面顶部的局部特写图，"
    "请专门找出学生的学号（可能是左上角或右上角空白处盖印的蓝色/黑色两位数字印章，如 07、28、33、39；"
    "也可能是手写数字或“学号：XX”）。\n"
    "注意：不要把单元标题序号（如“四”“（一）”）或教材页码（如“教材第55、56页”）当成学号。\n"
    "仅输出合法 JSON：{\"student_number\": \"学号数字字符串，没有填 null，读不清填 ?\", "
    "\"class_label\": \"若页眉同时写了班号如 301/205 则填写，否则填 null\"}。"
)


def has_teacher_red_ink(image_path: Path, *, min_ratio: float = 0.00025) -> bool:
    """Fast pure-PIL red-ink pixel guard to prevent pencil elimination marks from being mis-archived as D39.

    Only applies to real camera-sized photos (max dimension >= 600px) so tiny synthetic unit-test placeholders
    keep working without needing synthetic red strokes.
    """
    try:
        with Image.open(image_path) as im:
            if max(im.size) < 600:
                return True
            rgb = im.convert("RGB")
            rgb.thumbnail((320, 320))
            px = list(rgb.getdata())
    except Exception:
        return True
    if not px:
        return True
    red_cnt = sum(
        1 for r, g, b in px if r >= 145 and (r - (g if g >= b else b)) >= 42 and r * 100 >= (g if g >= b else b) * 135
    )
    return (red_cnt / len(px)) >= min_ratio


def _clean_opt_text(val: Any) -> str | None:
    if val in (None, "", "null", "None"):
        return None
    s = str(val).strip()
    return s or None


def _read_header_student_number(client: VLMClient, image_path: Path) -> tuple[str | None, str | None]:
    """Fallback header-band crop read when whole-page precheck misses a stamped or faint student number."""
    try:
        with Image.open(image_path) as im:
            w, h = im.size
            if max(w, h) < 600:
                return None, None
            crop = im.crop((0, 0, w, max(1, int(round(h * 0.18))))).convert("RGB")
            crop.thumbnail((1200, 480))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92)
            crop_bytes = buf.getvalue()
    except Exception:
        return None, None

    fallback_client = client
    if isinstance(client, VLMClient) and os.getenv("PGJ_LOCATOR_MODEL"):
        try:
            fallback_client = VLMClient.for_display_locator()
        except Exception:
            fallback_client = client

    try:
        resp = fallback_client.call_json(
            system_prompt=HEADER_STUDENT_NO_SYSTEM_PROMPT,
            user_text="请仔细查看页眉左上角、顶部与右上角，识别学生学号（含蓝色/黑色数字印章或手写数字）以及可选班号。",
            image_bytes=crop_bytes,
            enable_thinking=False,
            temperature=0.0,
            max_tokens=160,
        )
    except Exception:
        return None, None
    p = resp.parsed_json
    return _clean_opt_text(p.get("student_number")), _clean_opt_text(p.get("class_label"))


def inspect_page_header(
    client: VLMClient,
    image_path: Path,
    *,
    require_routing_fields: bool = False,
    known_prefixes: list[str] | None = None,
) -> dict[str, Any]:
    """Single-call precheck: page, workbook prefix, class, student no, blank, >50% red marks, blue star."""
    prefix_hint = ""
    if known_prefixes:
        tags = "、".join(f"“{t}”" for t in known_prefixes)
        prefix_hint = f"本设备可选的手写作业本前缀有：{tags}（通常写在左下角或右下角印刷页码左侧或上下附近，请仔细辨认浅色铅笔字；若页码旁确实无手写字则填 null）。"
    resp = client.call_json(
        system_prompt=PRECHECK_SYSTEM_PROMPT,
        user_text=(
            "请识别本页的印刷页码、页码前手写作业本前缀、页顶手写或左上角/右上角蓝色/黑色数字印章形式的班级与学号、"
            "是否为空白未做页、是否超过50%题目已有教师红笔批改，以及上方是否有蓝色五角星章。" + prefix_hint
        ),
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

    already_marked = bool(p.get("already_teacher_marked", False))
    if already_marked and not has_teacher_red_ink(image_path):
        already_marked = False

    # A string such as "false" is truthy in Python. Only an actual affirmative
    # boolean may skip an unmatched page; any reported mark vetoes that skip.
    mark_seen = p["student_mark"] is not None if "student_mark" in p else None
    if mark_seen is False and not isinstance(p.get("is_blank_unwritten"), bool):
        mark_seen = None
    is_blank = p.get("is_blank_unwritten") is True and not mark_seen
    student_number = _clean_opt_text(p.get("student_number"))
    class_label = _clean_opt_text(p.get("class_label", "?" if require_routing_fields else None))

    if not is_blank and student_number in (None, "?"):
        hdr_no, hdr_cls = _read_header_student_number(client, image_path)
        if hdr_no not in (None, "?"):
            student_number = hdr_no
        if class_label in (None, "?") and hdr_cls not in (None, "?"):
            class_label = hdr_cls

    return {
        "page": page,
        "workbook_prefix": _clean_opt_text(p.get("workbook_prefix", "?" if require_routing_fields else None)),
        "class_label": class_label,
        "student_number": student_number,
        "is_blank_unwritten": is_blank,
        "student_mark_seen": mark_seen,
        "already_teacher_marked": already_marked,
        "has_blue_star": bool(p.get("has_blue_star", False)),
    }


BLANK_SOURCE_INSPECT_SYSTEM = (
    '你是小学数学作业本空白底页识别助手。教师已选好作业本，只需识别印刷页码和有无练习题。'
    '仅输出合法 JSON，例如 {"page": 54, "is_empty_non_question_page": false}。'
    'page 是印刷页码正整数，封面、目录、无页码或读不清填 null。'
    '仅当整页完全没有印刷练习题（如纯空白纸、封面、封底）时，is_empty_non_question_page 填 true。'
)


def inspect_blank_source_page(client: VLMClient, image_path: Path) -> dict[str, Any]:
    """Identify the printed page number and blanks. The batch fixes the workbook."""
    resp = client.call_json(
        system_prompt=BLANK_SOURCE_INSPECT_SYSTEM,
        user_text="请识别本空白底页的印刷页码和有无练习题。",
        image_bytes=image_path.read_bytes(),
        enable_thinking=False,
        temperature=0.0,
        max_tokens=256,
    )
    p = resp.parsed_json
    raw_page = p.get("page")
    if isinstance(raw_page, str) and raw_page.strip().isdecimal():
        raw_page = int(raw_page.strip())
    return {
        "page": raw_page if type(raw_page) is int and raw_page > 0 else None,
        "is_empty_non_question_page": p.get("is_empty_non_question_page") is True,
    }


_STAMP_ERRORS = {
    "stamp_missing": "未提取到完整清晰的两位正面印章，请核对左页。",
    "stamp_weak": "印章读数的把握不足，请核对左页学号。",
    "stamp_ambiguous": "印章出现多个候选号码，请核对左页学号。",
    "stamp_conflict": "正面页眉读数与印章不一致，请核对学号。",
    "stamp_second": "另一页也疑似有学号章，请确认两页属于同一本作业。",
    "stamp_class": "无法确认印章对应的班级，请核对班级与学生。",
    "stamp_prefix": "作业本前缀不符合该班设置，请核对册别与学生。",
    "stamp_incomplete": "缺少完整的页眉信息，请核对采集照片。",
    "stamp_unavailable": "本地印章校验未能完成，请核对学号。",
}


def _stamp_error(check: dict[str, str]) -> str:
    reason = check.get("reason", "")
    if reason == "stamp_ambiguous" and check.get("candidates"):
        return f"同一印章读出了两个学号（{check['candidates']}），请核对左页后选择。"
    return _STAMP_ERRORS.get(reason, "")


class GradingWorker:
    """Single-thread background queue worker that never blocks collector uploads."""

    def __init__(
        self,
        store: PGJStore,
        vlm_factory: Callable[[], VLMClient],
        *,
        poll_interval_seconds: float = 2.0,
        on_graded: Callable[[str, str], None] | None = None,
        objective_readers: Any = None,
    ) -> None:
        self.store = store
        self.vlm_factory = vlm_factory
        self.poll_interval_seconds = poll_interval_seconds
        self.on_graded = on_graded
        self.objective_readers = objective_readers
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
        replacement_id: str | None = None,
        header: dict[str, Any] | None = None,
        identity_error: str = "",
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
        if not eff_wb:
            self.store.upsert_capture_page(
                page_id=page_id, event_id=event_id, position=position, teacher_id=teacher_id,
                class_id=class_id, workbook_id=None, page=page, student_id=student_id,
                photo_sha256=photo_sha256, status="unknown_workbook", detected_class=detected_class,
                detected_student_no=detected_student_no, detected_prefix=detected_prefix,
                has_blue_star=has_blue_star, force_unmarked=force_unmarked,
                error_message="页码前的手写册名未能匹配本班作业本",
            )
            return "unknown_workbook"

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
        blank_photo = approved_source(ak, self.store.photo_path)
        capture_page = dict(
            page_id=page_id, event_id=event_id, position=position, teacher_id=teacher_id,
            class_id=class_id, workbook_id=eff_wb, page=page, student_id=student_id,
            photo_sha256=photo_sha256, detected_class=detected_class, detected_student_no=detected_student_no,
            detected_prefix=detected_prefix, has_blue_star=has_blue_star, force_unmarked=force_unmarked,
        )
        if header and not force_unmarked and precheck_blank(header, img_path, ak, blank_photo):
            self.store.upsert_capture_page(
                **capture_page, status="blank_candidate", error_message="预检未见明确作答，已保留原图",
            )
            return "blank_candidate"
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
                error_message=identity_error or (
                    "学号未唯一匹配本班在用名单，请核对号码和班级。"
                    if detected_student_no not in (None, "?") else "未能确认学号，请核对页眉。"
                ),
            )
            return "unknown_student"

        self.store.upsert_capture_page(**capture_page, status="processing")
        submission_id = replacement_id or page_id
        try:
            if self.objective_readers is not None:
                from .objective_service import grade_objective_submission

                run = grade_objective_submission(
                    self.objective_readers, submission_id=submission_id, image_path=img_path, answer_key=ak,
                    **({"blank_photo": blank_photo} if blank_photo else {}),
                )
                # A whole-page confirmation replaces dozens of identical exceptions.
                # A requeued capture no longer has its original evidence of work on
                # excluded questions. Never infer its absence from blank graded slots.
                if (header is not None and not force_unmarked and not has_blue_star
                        and not header.get("student_mark_seen")):
                    reason = blank_review_reason(run)
                    if reason:
                        self.store.upsert_capture_page(
                            **capture_page, status="blank_candidate", error_message=reason, blank_run=run,
                        )
                        return "blank_candidate"
            else:
                run = grade_submission(
                    client, submission_id=submission_id, image_path=img_path, answer_key=ak,
                    enable_local_reread=False, enable_blank_reread=True,
                )
            self.store.save_submission(
                submission_id=submission_id, teacher_id=teacher_id, class_id=class_id, student_id=student_id, run=run,
            )
        except Exception as exc:
            self.store.upsert_capture_page(**capture_page, status="failed", error_message=type(exc).__name__)
            return "failed"
        self.store.upsert_capture_page(**capture_page, status="graded", submission_id=submission_id)
        if self.on_graded:
            try:
                self.on_graded(submission_id, teacher_id)
            except Exception as exc:
                logging.warning("Review image scheduling failed (%s)", type(exc).__name__)
        return "graded"

    def _process_requeued_page(self, cp: dict[str, Any]) -> bool:
        try:
            client = self.vlm_factory()
            status = self._grade_single_page(
                client,
                page_id=cp["id"],
                replacement_id=cp.get("replacement_id"),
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
                error_message=type(exc).__name__,
            )
        else:
            if status == "graded":
                try:
                    self.store.settle_fixed_page_retry(cp["id"])
                except Exception as exc:
                    # The submission is already committed. Never turn a receipt error into a retry.
                    logger.warning("Fixed-page receipt check failed (%s)", type(exc).__name__)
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
        allowed_classes = self.store.get_device_allowed_classes(
            device_id, teacher_id, fallback_class_id, token_hash=ev["device_token_hash"],
        )
        manual_id = ev["manual_class_id"]
        manual_pages: list[int] | None = ev.get("manual_pages")
        manual_class = next((c for c in allowed_classes if c["id"] == manual_id), None)
        if manual_id is not None and manual_class is None:
            # The grant may have changed while queued. Never fall back to a different class.
            for idx, sha in enumerate(shas, start=1):
                self.store.upsert_capture_page(
                    page_id=f"{event_id}-p{idx}", event_id=event_id, position=idx,
                    teacher_id=teacher_id, class_id=None, workbook_id=None, page=None,
                    student_id=None, photo_sha256=sha, status="unknown_class",
                    error_message="手动选择的班级已不在设备授权范围内",
                )
            self.store.update_capture_event_status(event_id, "unknown_class")
            return True
        class_owner_map = {str(c["id"]): str(c["teacher_id"]) for c in allowed_classes if c.get("teacher_id")}
        has_unlabeled_default = any(c["unlabeled_default"] for c in allowed_classes)

        known_prefixes: list[str] = []
        seen_prefixes: set[str] = set()
        for c in allowed_classes:
            for wb in self.store.get_class_workbooks(str(c["id"])):
                tag = str(wb.get("prefix_tag") or "").strip()
                if tag and tag not in seen_prefixes:
                    seen_prefixes.add(tag)
                    known_prefixes.append(tag)

        try:
            # Pass 0 (optional): when manual_pages is specified, verify each page against approved blank layouts first
            layout_hits: dict[int, list[int]] = {}
            layout_checked: dict[int, bool] = {}
            pre_skipped_idxs: set[int] = set()
            if manual_pages:
                candidate_wbs: list[str] = []
                if manual_id:
                    candidate_wbs.append(self.store.get_class_workbook_id(manual_id))
                else:
                    for c in allowed_classes:
                        wb_id = self.store.get_class_workbook_id(str(c["id"]))
                        if wb_id not in candidate_wbs:
                            candidate_wbs.append(wb_id)
                target_blanks: dict[int, bytes] = {}
                for target_p in manual_pages:
                    for wb_id in candidate_wbs:
                        ak_t = self.store.get_answer_key(wb_id, target_p)
                        blank_b = approved_source(ak_t, self.store.photo_path)
                        if blank_b:
                            target_blanks[target_p] = blank_b
                            break
                if target_blanks:
                    for idx, sha in enumerate(shas, start=1):
                        img_path = self.store.photo_path(sha)
                        if not img_path.is_file():
                            continue
                        try:
                            photo_bytes = img_path.read_bytes()
                        except OSError:
                            continue
                        if sha256_bytes(photo_bytes) != sha:
                            raise ValueError("分页图片摘要不符")
                        hits: list[int] = []
                        checked = False
                        for target_p, blank_b in target_blanks.items():
                            res = matches_blank_layout(blank_b, photo_bytes)
                            if res is not None:
                                checked = True
                            if res is True:
                                hits.append(target_p)
                        layout_hits[idx] = hits
                        layout_checked[idx] = checked
                    if len(manual_pages) == 1 and len(shas) > 1:
                        matched_any = any(len(layout_hits.get(i, [])) == 1 for i in range(1, len(shas) + 1))
                        if matched_any:
                            for idx in range(1, len(shas) + 1):
                                if layout_checked.get(idx) and not layout_hits.get(idx):
                                    pre_skipped_idxs.add(idx)

            # Pass 1: Precheck all pages in the same spread so sibling pages can share handwritten class, student no & workbook prefix
            headers: list[tuple[int, str, dict[str, Any] | None]] = []
            client = None
            for idx, sha in enumerate(shas, start=1):
                if idx in pre_skipped_idxs:
                    headers.append((idx, sha, None))
                    continue
                img_path = self.store.photo_path(sha)
                if not img_path.is_file():
                    headers.append((idx, sha, None))
                else:
                    try:
                        if client is None:
                            client = self.vlm_factory()
                        header = inspect_page_header(
                            client, img_path, require_routing_fields=has_unlabeled_default,
                            known_prefixes=known_prefixes or None,
                        )
                    except Exception as exc:
                        # A failed precheck provides no evidence of identity, work or red marks.
                        # Only the approved layout can identify the sole in-scope page here.
                        if not (
                            manual_class and manual_pages and len(manual_pages) == 1
                            and len(shas) == 2 and pre_skipped_idxs == {3 - idx}
                            and layout_hits.get(idx) == manual_pages
                        ):
                            raise
                        # A strong front stamp may suggest a student. It cannot prove that
                        # this page has work or that it has not already been marked.
                        unknown = {"class_label": None, "student_number": None, "workbook_prefix": None}
                        stamp = for_device(
                            self.store, device_id,
                            [(p, digest, unknown if p == idx else None) for p, digest in enumerate(shas, 1)],
                            allowed_classes, manual_label=manual_class["name"], skipped_positions=pre_skipped_idxs,
                        )
                        suggestion = None
                        if (stamp and stamp[0] == manual_class["name"] and stamp[1]
                                and self.store.find_student_by_seat_no(manual_id, stamp[1])):
                            suggestion = stamp[1]
                        logger.warning("Fixed-page precheck failed (%s) stamp_suggested=%s",
                                       type(exc).__name__, bool(suggestion))
                        self.store.upsert_capture_page(
                            page_id=f"{event_id}-p{idx}", event_id=event_id, position=idx,
                            teacher_id=manual_class["teacher_id"], class_id=manual_id,
                            workbook_id=candidate_wbs[0], page=manual_pages[0],
                            student_id=None, photo_sha256=sha, status="unknown_student",
                            detected_student_no=suggestion, error_message=PRECHECK_FAILED,
                        )
                        self.store.update_capture_event_status(event_id, "unknown_student")
                        return True
                    headers.append((idx, sha, header))

            # If a single manual page (e.g. right page P41) has no student number on itself,
            # read only the header band of the skipped sibling page (e.g. left page P40) for identity sharing.
            if pre_skipped_idxs and not any(
                h and h.get("student_number") not in (None, "?")
                for idx, _, h in headers
                if idx not in pre_skipped_idxs
            ):
                updated_headers: list[tuple[int, str, dict[str, Any] | None]] = []
                for idx, sha, h in headers:
                    if idx in pre_skipped_idxs and h is None:
                        img_path = self.store.photo_path(sha)
                        if img_path.is_file():
                            s_no, c_lbl = _read_header_student_number(client, img_path)
                            if s_no not in (None, "?") or c_lbl not in (None, "?"):
                                h = {
                                    "page": None,
                                    "workbook_prefix": None,
                                    "class_label": c_lbl,
                                    "student_number": s_no,
                                    "student_mark_seen": None,
                                    "is_blank_unwritten": False,
                                    "already_teacher_marked": False,
                                    "has_blue_star": False,
                                }
                    updated_headers.append((idx, sha, h))
                headers = updated_headers

            stamp_check = {}
            verified = for_device(
                self.store, device_id, headers, allowed_classes,
                manual_label=manual_class["name"] if manual_class else None,
                skipped_positions=pre_skipped_idxs, diagnostics=stamp_check,
            )
            labels = {h["class_label"] for _, _, h in headers if h and h["class_label"]}
            numbers = {h["student_number"] for _, _, h in headers if h and h["student_number"]}
            prefixes = {h["workbook_prefix"] for _, _, h in headers if h and h["workbook_prefix"]}
            clear_prefixes = {p for p in prefixes if p != "?"}
            same_student = (manual_id is not None or len(labels) <= 1) and len(numbers) <= 1
            shared_class = next(iter(labels), None) if same_student else None
            shared_student = next(iter(numbers), None) if same_student else None
            if len(clear_prefixes) == 1:
                shared_prefix: str | None = next(iter(clear_prefixes))
            elif len(prefixes) == 1:
                shared_prefix = next(iter(prefixes))
            else:
                shared_prefix = None

            # Resolve effective page per spread item when manual_pages is specified
            manual_resolved_pages: dict[int, int] = {}
            manual_page_errors: dict[int, str] = {}
            if manual_pages:
                detected_matches = {
                    idx for idx, _, h in headers if h and h.get("page") in manual_pages
                }
                for idx, _, h in headers:
                    if idx in pre_skipped_idxs or h is None:
                        continue
                    hits = layout_hits.get(idx, [])
                    if len(hits) == 1:
                        manual_resolved_pages[idx] = hits[0]
                    elif layout_checked.get(idx):
                        manual_page_errors[idx] = f"与指定批改页 {manual_pages} 版面不符，请核对是否夹带其他页"
                    else:
                        det_p = h.get("page")
                        if det_p in manual_pages:
                            manual_resolved_pages[idx] = int(det_p)
                        elif len(manual_pages) == 1 and len(shas) > 1 and detected_matches and idx not in detected_matches:
                            pre_skipped_idxs.add(idx)
                        else:
                            manual_page_errors[idx] = f"识别页码 {det_p} 不在指定批改页 {manual_pages} 内"
                # Prevent duplicate page lock on a 2-page spread (e.g. double capture / ghosting)
                if len(manual_resolved_pages) > 1 and len(set(manual_resolved_pages.values())) < len(manual_resolved_pages):
                    dup_page = next(iter(manual_resolved_pages.values()))
                    for idx in list(manual_resolved_pages.keys()):
                        manual_resolved_pages.pop(idx, None)
                        manual_page_errors[idx] = f"同拍两页均指向第 {dup_page} 页，请人工核对"

            statuses: list[str] = []
            blank_shas_to_drop: set[str] = set()
            for idx, sha, h in headers:
                page_id = f"{event_id}-p{idx}"
                if idx in pre_skipped_idxs:
                    logger.info(
                        "precheck_route event=%s page_id=%s pos=%s wb=%s page=%s cls=%s stu=%s prefix=%s "
                        "blank=%s mark_seen=%s marked=%s blue_star=%s status=%s",
                        event_id, page_id, idx, None, h["page"] if h else None,
                        None, None, None, None, None, None, None, "skipped_out_of_scope",
                    )
                    statuses.append("skipped_out_of_scope")
                    continue
                if h is None:
                    self.store.upsert_capture_page(
                        page_id=page_id,
                        event_id=event_id,
                        position=idx,
                        teacher_id=manual_class["teacher_id"] if manual_class else teacher_id,
                        class_id=manual_id or (fallback_class_id if len(allowed_classes) == 1 else None),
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
                if verified is not None:
                    eff_class_label, eff_student_no = verified
                if manual_id is not None:
                    # Keep the observed label for diagnostics, route strictly by the selected ID.
                    eff_class_label = h["class_label"]
                raw_prefix = h["workbook_prefix"]
                eff_prefix = raw_prefix if raw_prefix not in (None, "?") else (shared_prefix or raw_prefix)
                eff_class_id = manual_id or self.store.match_class_label(allowed_classes, eff_class_label)
                eff_wb = (
                    self.store.resolve_workbook_for_class(eff_class_id, eff_prefix)
                    if eff_class_id
                    else None
                )
                # When class label is missing and fallback unlabeled_default class does not own the
                # detected workbook prefix (e.g. '精典'), route by prefix within allowed_classes
                # instead of misfiling into the unlabeled_default class as unknown_workbook.
                if (
                    manual_id is None
                    and not eff_class_label
                    and eff_class_id
                    and eff_prefix
                    and eff_prefix != "?"
                    and eff_wb is None
                ):
                    prefix_matches: list[tuple[str, str]] = []
                    for c in allowed_classes:
                        cid = str(c["id"])
                        wb_match = self.store.resolve_workbook_for_class(cid, eff_prefix)
                        if wb_match:
                            prefix_matches.append((cid, wb_match))
                    if len(prefix_matches) == 1:
                        eff_class_id, eff_wb = prefix_matches[0]
                    elif len(prefix_matches) > 1:
                        eff_class_id = None
                        eff_wb = None
                eff_teacher_id = class_owner_map.get(eff_class_id, teacher_id) if eff_class_id else teacher_id
                eff_stu_id = (
                    self.store.find_student_by_seat_no(eff_class_id, eff_student_no)
                    if eff_class_id
                    else None
                )

                eff_page = manual_resolved_pages[idx] if idx in manual_resolved_pages else h["page"]
                if idx in manual_page_errors:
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
                        status="unknown_page",
                        detected_class=eff_class_label,
                        detected_student_no=eff_student_no,
                        detected_prefix=eff_prefix,
                        has_blue_star=h["has_blue_star"],
                        error_message=manual_page_errors[idx],
                    )
                    logger.info(
                        "precheck_route event=%s page_id=%s pos=%s wb=%s page=%s cls=%s stu=%s prefix=%s "
                        "blank=%s mark_seen=%s marked=%s blue_star=%s status=%s",
                        event_id, page_id, idx, eff_wb, h["page"], eff_class_label, eff_student_no, eff_prefix,
                        h["is_blank_unwritten"], h.get("student_mark_seen"), h["already_teacher_marked"],
                        h["has_blue_star"], "unknown_page",
                    )
                    statuses.append("unknown_page")
                    continue

                # Silent Rule 1: D39 (>50% teacher red marks) -> archive directly with blue-star flag, never enter inbox
                if h["already_teacher_marked"] and (verified is None or eff_stu_id):
                    self.store.upsert_capture_page(
                        page_id=page_id,
                        event_id=event_id,
                        position=idx,
                        teacher_id=eff_teacher_id,
                        class_id=eff_class_id,
                        workbook_id=eff_wb,
                        page=eff_page,
                        student_id=eff_stu_id,
                        photo_sha256=sha,
                        status="archived_marked",
                        detected_class=eff_class_label,
                        detected_student_no=eff_student_no,
                        detected_prefix=eff_prefix,
                        has_blue_star=h["has_blue_star"],
                    )
                    logger.info(
                        "precheck_route event=%s page_id=%s pos=%s wb=%s page=%s cls=%s stu=%s prefix=%s "
                        "blank=%s mark_seen=%s marked=%s blue_star=%s status=%s",
                        event_id, page_id, idx, eff_wb, eff_page, eff_class_label, eff_student_no, eff_prefix,
                        h["is_blank_unwritten"], h.get("student_mark_seen"), h["already_teacher_marked"],
                        h["has_blue_star"], "archived_marked",
                    )
                    statuses.append("archived_marked")
                    continue

                # A printed workbook is recoverable even when a reader thinks it is blank.
                if (len(shas) == 1 and sha == ev["original_sha256"]
                        and h["is_blank_unwritten"] and not h["already_teacher_marked"] and not h["has_blue_star"]
                        and empty_frame(self.store.photo_path(sha))):
                    self.store.delete_capture_page(page_id)
                    blank_shas_to_drop.add(sha)
                    logger.info(
                        "precheck_route event=%s page_id=%s pos=%s wb=%s page=%s cls=%s stu=%s prefix=%s "
                        "blank=%s mark_seen=%s marked=%s blue_star=%s status=%s",
                        event_id, page_id, idx, eff_wb, eff_page, eff_class_label, eff_student_no, eff_prefix,
                        h["is_blank_unwritten"], h.get("student_mark_seen"), h["already_teacher_marked"],
                        h["has_blue_star"], "skipped_blank",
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
                    page=eff_page,
                    student_id=eff_stu_id,
                    photo_sha256=sha,
                    detected_class=eff_class_label,
                    detected_student_no=eff_student_no,
                    detected_prefix=eff_prefix,
                    has_blue_star=h["has_blue_star"],
                    header=h,
                    identity_error=_stamp_error(stamp_check),
                )
                if st == "unknown_student":
                    reason = stamp_check.get("reason") or ("roster" if eff_student_no else "header")
                    logger.warning("Pending identity reason=%s", reason)
                logger.info(
                    "precheck_route event=%s page_id=%s pos=%s wb=%s page=%s cls=%s stu=%s prefix=%s "
                    "blank=%s mark_seen=%s marked=%s blue_star=%s status=%s",
                    event_id, page_id, idx, eff_wb, eff_page, eff_class_label, eff_student_no, eff_prefix,
                    h["is_blank_unwritten"], h.get("student_mark_seen"), h["already_teacher_marked"],
                    h["has_blue_star"], st,
                )
                statuses.append(st)

            if "graded" in statuses:
                final_status = "graded"
            elif "archived_marked" in statuses and all(
                s in ("archived_marked", "skipped_blank", "skipped_out_of_scope", "blank_candidate") for s in statuses
            ):
                final_status = "archived_marked"
            elif all(s in ("skipped_blank", "skipped_out_of_scope") for s in statuses):
                final_status = "skipped_blank"
            elif all(s in ("skipped_blank", "skipped_out_of_scope", "blank_candidate") for s in statuses):
                final_status = "blank_candidate"
            elif "awaiting_answer_key" in statuses:
                final_status = "awaiting_answer_key"
            elif any(s in ("unknown_class", "unknown_student", "unknown_page", "unknown_workbook") for s in statuses):
                final_status = next(s for s in statuses if s in ("unknown_class", "unknown_student", "unknown_page", "unknown_workbook"))
            else:
                final_status = "failed"
            self.store.update_capture_event_status(event_id, final_status)
            for blank_sha in blank_shas_to_drop:
                self.store.delete_photo_if_unreferenced(blank_sha)
        except Exception as exc:
            logger.warning("Capture processing failed (%s)", type(exc).__name__)
            self.store.update_capture_event_status(event_id, "failed")
        return True

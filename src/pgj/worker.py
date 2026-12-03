"""Background async grading worker: capture_events -> D39/page/student precheck -> grade_submission."""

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
    "  \"page\": 印刷页码整数（如 45、50，无法看清填 null）,\n"
    "  \"student_number\": 页面顶部手写学号字符串（如 \"05\" 或 \"12\"，没有填 null）,\n"
    "  \"already_teacher_marked\": 布尔值（若页面已有教师红笔批改痕迹，如红勾、红叉、红笔等第/日期，填 true，否则填 false）\n"
    "}"
)


def inspect_page_header(client: VLMClient, image_path: Path) -> dict[str, Any]:
    """Identify printed page number, student number, and D39 already-marked status."""
    resp = client.call_json(
        system_prompt=PRECHECK_SYSTEM_PROMPT,
        user_text="请识别本页的印刷页码、顶部手写学号，以及是否存在教师红笔批改痕迹。",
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

    raw_sn = p.get("student_number")
    student_number = str(raw_sn).strip() if raw_sn not in (None, "") else None
    already_marked = bool(p.get("already_teacher_marked", False))
    return {
        "page": page,
        "student_number": student_number,
        "already_teacher_marked": already_marked,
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

    def process_one(self) -> bool:
        """Process a single received capture event synchronously. Returns True if one was claimed."""
        ev = self.store.claim_next_received_event()
        if not ev:
            return False

        event_id = ev["event_id"]
        class_id = ev["class_id"]
        teacher_id = ev["teacher_id"]
        workbook_id = self.store.get_class_workbook_id(class_id)
        shas = ev["page_shas"] or [ev["original_sha256"]]

        try:
            client = self.vlm_factory()
            statuses: list[str] = []
            for idx, sha in enumerate(shas, start=1):
                img_path = self.store.photo_path(sha)
                if not img_path.is_file():
                    statuses.append("failed")
                    continue

                header = inspect_page_header(client, img_path)
                # D39 hard rule: teacher-marked homework is archived only, never graded or counted
                if header["already_teacher_marked"]:
                    statuses.append("archived_marked")
                    continue

                page = header["page"]
                if page is None:
                    statuses.append("unknown_page")
                    continue

                ak = self.store.get_answer_key(workbook_id, page)
                if not ak or ak.get("status") != "teacher_approved":
                    statuses.append("awaiting_answer_key")
                    continue

                student_id = self.store.find_student_by_seat_no(class_id, header["student_number"])
                sub_id = f"{event_id}-p{idx}"
                run = grade_submission(
                    client,
                    submission_id=sub_id,
                    image_path=img_path,
                    answer_key=ak,
                    enable_local_reread=False,
                    enable_thinking=False,
                )
                self.store.save_submission(
                    submission_id=sub_id,
                    teacher_id=teacher_id,
                    class_id=class_id,
                    student_id=student_id,
                    run=run,
                )
                statuses.append("graded")

            if all(s == "graded" for s in statuses):
                final_status = "graded"
            elif all(s == "archived_marked" for s in statuses):
                final_status = "archived_marked"
            elif "awaiting_answer_key" in statuses:
                final_status = "awaiting_answer_key"
            elif "graded" in statuses:
                final_status = "partial_graded"
            else:
                final_status = statuses[0] if statuses else "failed"

            self.store.update_capture_event_status(event_id, final_status)
        except Exception:
            self.store.update_capture_event_status(event_id, "failed")
        return True

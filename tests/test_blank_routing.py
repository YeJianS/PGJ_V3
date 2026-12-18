"""Synthetic pages and reader replies only. No credentials or inference calls."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from pgj.blank_routing import approved_source, blank_review_reason, empty_frame, precheck_blank
from pgj.storage import PGJStore
from pgj.vlm import CallUsage, VLMResponse
from pgj.worker import GradingWorker, inspect_page_header

try:
    from pgj.objective_service import Readers
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    Readers = None


def sheet(*, color=255, stroke=False):
    image = Image.new("RGB", (1000, 1500), (color,) * 3)
    draw = ImageDraw.Draw(image)
    for i in range(9):
        x, y = 65 + 73 * (i % 4), 100 + 150 * i
        draw.text((x, y), f"{i + 1}.   {7 * i} + {12 - i} = (          )", fill="black", font_size=36)
        draw.text((x + 460, y), f"{47 - i} * {i} = (    )", fill="black", font_size=31)
    if stroke:
        draw.line((110, 1060, 185, 1060), fill=(185,) * 3, width=2)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def reply(payload, model="header"):
    return VLMResponse(payload, "{}", CallUsage(10, 5, 15, 20, 0.001), model, "test")


def blank_run():
    fields = ["a", "b"]
    readers = ["first", "second", "third"]
    return {
        "scope": "objective",
        "excluded_fields": ["c"],
        "records": {fid: {"status": "blank", "literal": "", "verdict": "uncertain",
                          "reason": "required_blank"} for fid in fields},
        "frozen_inputs": {"model": readers, "photo_sha256": "photo"},
        "calls": {"objective": [
            {"model": name, "view": "page", "field_ids": fields, "image_sha256": "photo",
             "readings": {fid: {"literal": "", "status": "blank"} for fid in fields}}
            for name in readers
        ]},
    }


class BlankEvidenceTests(unittest.TestCase):
    def test_every_field_requires_three_independent_explicit_blanks(self):
        run = blank_run()
        self.assertIn("另有 1 项未批", blank_review_reason(run))
        for change in (
            {"records": {}}, {"scope": "other"}, {"drawing_screen": {"fields": ["c"]}},
            {"totals": {"failed_calls": 1}}, {"calls": {}},
        ):
            self.assertIsNone(blank_review_reason({**run, **change}))
        for change in (
            {"error": "Timeout"}, {"superseded": True}, {"model": "second"},
            {"returned_model": "second"}, {"image_sha256": "other"}, {"readings": {}},
        ):
            test = copy.deepcopy(run)
            test["calls"]["objective"][0].update(change)
            self.assertIsNone(blank_review_reason(test))
        for change in (
            {"status": "unclear"}, {"status": "written", "literal": "1"}, {"correction": "1"},
        ):
            test = copy.deepcopy(run)
            test["calls"]["objective"][1]["readings"]["a"].update(change)
            self.assertIsNone(blank_review_reason(test))
        run["records"]["b"].update(verdict="correct")
        self.assertIsNone(blank_review_reason(run))

    def test_precheck_strings_and_contradictory_evidence_never_mean_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "page.png"
            photo.write_bytes(sheet())
            self.assertFalse(empty_frame(photo))
            for raw in [
                {"is_blank_unwritten": "false"}, {"is_blank_unwritten": 1},
                {"is_blank_unwritten": True, "student_mark": "第3题画了线"},
                {"is_blank_unwritten": True, "student_mark": "?"},
            ]:
                client = Mock()
                client.call_json.return_value = reply({**raw, "student_number": "02"})
                header = inspect_page_header(client, photo)
                self.assertFalse(header["is_blank_unwritten"])
                self.assertFalse(precheck_blank(header, photo, None, None))
            self.assertFalse(precheck_blank({"is_blank_unwritten": True, "has_blue_star": True}, photo, None, None))

    def test_source_is_approved_and_content_addressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "source.png"
            photo.write_bytes(b"original")
            key = {"status": "teacher_approved", "blank_photo_sha256": hashlib.sha256(b"original").hexdigest()}
            resolve = Mock(return_value=photo)
            self.assertIsNone(approved_source({**key, "status": "draft"}, resolve))
            self.assertIsNone(approved_source({**key, "blank_photo_sha256": "../x"}, resolve))
            resolve.assert_not_called()
            self.assertEqual(approved_source(key, resolve), b"original")
            photo.write_bytes(b"changed")
            self.assertIsNone(approved_source(key, resolve))
            photo.unlink()
            self.assertIsNone(approved_source(key, resolve))

    @unittest.skipIf(Readers is None, "capture dependencies unavailable")
    def test_a_single_faint_stroke_or_drawing_task_vetoes_early_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = sheet()
            photo = Path(tmp) / "page.png"
            key = {"status": "teacher_approved", "blank_photo_sha256": hashlib.sha256(src).hexdigest()}
            header = {"is_blank_unwritten": True}
            photo.write_bytes(sheet(color=245))
            self.assertTrue(precheck_blank(header, photo, key, src))
            self.assertFalse(precheck_blank(header, photo, key, None))
            photo.write_bytes(sheet(color=245, stroke=True))
            self.assertFalse(precheck_blank(header, photo, key, src))
            photo.write_bytes(sheet(color=245))
            key["rules"] = [{"kind": "open_question", "field_ids": ["d"]}]
            key["questions"] = [{"fields": [{"field_id": "d", "prompt_label": "画一条8厘米长的线段"}]}]
            self.assertFalse(precheck_blank(header, photo, key, src))


@unittest.skipIf(Readers is None, "capture dependencies unavailable")
class BlankWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = PGJStore(Path(tmp.name))
        self.store.create_teacher(teacher_id="t", username="t", display_name="老师", password="pw")
        self.store.create_class(class_id="c", teacher_id="t", name="205")
        self.store.add_student(student_id="s", class_id="c", seat_no="05", name="学生")
        self.key = {
            "workbook_id": "WB-G2A-2025", "page": 12, "status": "teacher_approved",
            "questions": [{"question_id": "q", "title": "填写", "fields": [
                {"field_id": "a", "slot_kind": "integer", "prompt_label": "（ ）米"},
            ]}],
            "rules": [{"rule_id": "r", "field_ids": ["a"], "kind": "integer", "expected": 4}],
        }
        self.store.save_answer_key(self.key, approved_by="t")
        self.header = Mock()
        self.readers = Readers(*(Mock(model=name) for name in ["m1", "m2", "m3"]))
        for reader in self.readers.clients:
            reader.call_json.return_value = reply({"fields": {"a": {"status": "blank", "literal": ""}}}, reader.model)
        self.graded = Mock()
        self.worker = GradingWorker(self.store, lambda: self.header, objective_readers=self.readers, on_graded=self.graded)

    def process(self, headers, photos=None, original=None):
        self.header.call_json.side_effect = [reply({"page": 12, "student_number": "05", **h}) for h in headers]
        pages = photos or [sheet(color=245) for _ in headers]
        self.store.record_capture_event(
            event_id="evt", teacher_id="t", class_id="c", device_id="d",
            captured_at="2026-12-18T10:00:00+08:00", roster_sha256="stub",
            original_bytes=original or pages[0], page_bytes_list=pages,
        )
        self.assertTrue(self.worker.process_one())
        return self.store.get_capture_page("evt-p1", teacher_id="t")

    def test_unanimous_blank_retains_receipts_and_teacher_can_force_grading(self):
        page = self.process([{"is_blank_unwritten": False}])
        self.assertEqual(page["status"], "blank_candidate")
        self.assertIsNone(page["submission_id"])
        self.assertTrue(self.store.photo_path(page["photo_sha256"]).is_file())
        self.assertEqual(self.store.list_capture_pages("t")["actionable_count"], 0)
        self.assertEqual(self.store.list_capture_pages("t", status_filter="blank_candidate")["items"], [page])
        self.assertEqual(self.store.list_submissions_for_teacher("t"), [])
        self.graded.assert_not_called()
        with self.store._conn() as conn:
            raw, = conn.execute("SELECT run_json FROM blank_candidate_runs WHERE capture_page_id='evt-p1'").fetchone()
        frozen = json.loads(raw)
        self.assertEqual(frozen["totals"]["estimated_cost_cny"], 0.003)
        self.assertEqual(frozen["frozen_inputs"]["photo_sha256"], page["photo_sha256"])
        self.store.resolve_capture_page("evt-p1", teacher_id="t", force_unmarked=False)
        self.assertFalse(self.store.discard_capture_page("evt-p1", teacher_id="t"))
        self.assertEqual(self.store.get_capture_event("evt", class_id="c")["state"], "processing")
        self.assertTrue(self.worker.process_one())
        self.assertEqual(self.store.get_capture_event("evt", class_id="c")["status"], "graded")
        sub = self.store.get_submission("evt-p1", teacher_id="t")
        self.assertEqual(sub["run"]["records"]["a"]["reason"], "required_blank")
        self.graded.assert_called_once_with("evt-p1", "t")
        self.assertFalse(self.worker.process_one())

    def test_resolving_one_page_keeps_sibling_pending_then_settles_receipt(self):
        self.store.save_answer_key({**self.key, "status": "draft"})
        self.process([{"is_blank_unwritten": False}, {"is_blank_unwritten": False}])
        self.assertEqual(self.store.get_capture_event("evt", class_id="c")["status"], "awaiting_answer_key")
        self.store.save_answer_key(self.key, approved_by="t")
        self.store.resolve_capture_page("evt-p1", teacher_id="t")
        self.assertTrue(self.worker.process_one())
        event = self.store.get_capture_event("evt", class_id="c")
        self.assertEqual((event["status"], event["state"]), ("awaiting_answer_key", "page_review"))
        self.assertTrue(self.store.discard_capture_page("evt-p2", teacher_id="t"))
        event = self.store.get_capture_event("evt", class_id="c")
        self.assertEqual((event["status"], event["state"]), ("graded", "complete"))
        with self.store._conn() as conn:
            self.assertEqual(conn.execute("SELECT status FROM capture_events").fetchone()[0], "graded")

    def test_discarding_a_surviving_page_cannot_mask_incomplete_failed_event(self):
        self.process([{"is_blank_unwritten": True}, {"is_blank_unwritten": True}])
        self.store.delete_capture_page("evt-p2")
        self.store.update_capture_event_status("evt", "failed")
        self.assertTrue(self.store.discard_capture_page("evt-p1", teacher_id="t"))
        event = self.store.get_capture_event("evt", class_id="c")
        self.assertEqual((event["status"], event["state"]), ("failed", "failed"))

    def test_blank_sibling_stays_recoverable_and_does_not_hide_answered_page(self):
        for reader in self.readers.clients:
            reader.call_json.return_value = reply({"fields": {"a": {"status": "written", "literal": "4"}}}, reader.model)
        first = self.process(
            [{"is_blank_unwritten": True}, {"is_blank_unwritten": False, "student_mark": "填空写 4"}],
            [sheet(), sheet(stroke=True)],
        )
        self.assertEqual(first["status"], "blank_candidate")
        self.assertEqual(self.store.get_capture_event("evt", class_id="c")["status"], "graded")
        self.assertEqual(self.store.get_submission("evt-p2", teacher_id="t")["run"]["records"]["a"]["verdict"], "correct")
        self.assertEqual(self.readers.primary.call_json.call_count, 1)

    def test_blank_split_cannot_discard_the_written_original(self):
        frame = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(frame, format="PNG")
        original = sheet(stroke=True)
        page = self.process([{"is_blank_unwritten": True}], [frame.getvalue()], original)
        self.assertEqual(page["status"], "blank_candidate")
        sha = hashlib.sha256(original).hexdigest()
        self.assertEqual(self.store.photo_path(sha).read_bytes(), original)

    def test_requeue_after_key_approval_cannot_hide_work_on_an_unscored_part(self):
        self.key["questions"][0]["fields"].append(
            {"field_id": "b", "slot_kind": "open_question", "prompt_label": "说明理由"}
        )
        self.key["rules"].append({"rule_id": "s", "field_ids": ["b"], "kind": "open_question"})
        self.store.save_answer_key({**self.key, "status": "draft"})
        page = self.process([{"is_blank_unwritten": False, "student_mark": "写了理由"}])
        self.assertEqual(page["status"], "awaiting_answer_key")
        self.store.save_answer_key(self.key, approved_by="t")
        self.assertEqual(self.store.requeue_awaiting_answer_key("WB-G2A-2025", 12, teacher_id="t"), 1)
        self.assertTrue(self.worker.process_one())
        run = self.store.get_submission("evt-p1", teacher_id="t")["run"]
        self.assertEqual(run["excluded_fields"], ["b"])
        self.assertEqual(run["records"]["a"]["reason"], "required_blank")
        self.assertEqual(self.store.list_capture_pages("t", status_filter="blank_candidate")["items"], [])

    def test_requeue_after_seat_resolution_does_not_reclassify_as_blank(self):
        page = self.process([{"is_blank_unwritten": False, "student_mark": "图中有连线", "student_number": "99"}])
        self.assertEqual(page["status"], "unknown_student")
        self.store.resolve_capture_page("evt-p1", teacher_id="t", student_id="s")
        self.assertTrue(self.worker.process_one())
        self.graded.assert_called_once_with("evt-p1", "t")
        with self.store._conn() as conn:
            self.assertEqual(conn.execute("SELECT status FROM capture_events").fetchone()[0], "graded")

    def test_explicit_handwriting_protects_unscored_work_and_passes_verified_source(self):
        source = sheet()
        digest, _ = self.store.store_photo_bytes(source)
        self.store.save_answer_key({**self.key, "blank_photo_sha256": digest}, approved_by="t")
        with patch("pgj.objective_service.add_drawing_reviews") as draw:
            page = self.process([{"is_blank_unwritten": True, "student_mark": "旁边有演算"}])
        self.assertEqual(page["status"], "graded")
        self.assertEqual(draw.call_args.kwargs["blank_photo"], source)

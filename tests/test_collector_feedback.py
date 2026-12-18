import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from pgj.collector_feedback import device_summary, grade_summary, question_numbers
from pgj.storage import PGJStore
from pgj.time_utils import iso_to_epoch_seconds
from pgj.visual_audit import ScanBoxCache


class CollectorFeedbackTests(unittest.TestCase):
    def test_partial_numbering_does_not_merge_questions_or_expose_rubrics(self):
        questions = [
            {"title": "2. 计算", "fields": [{"field_id": "a"}]},
            {"title": "填空", "fields": [{"field_id": "b"}, {"field_id": "extra", "prompt_label": "private"}]},
        ]
        run = {"scope": "objective", "excluded_fields": ["extra"], "display_questions": questions}
        result = device_summary(run, questions, {"a": "incorrect", "b": "incorrect"})
        self.assertEqual(result["grade"], "错2题")
        self.assertEqual(result["omission"]["note"], "第2题有1处未批")
        self.assertNotIn("private", str(result))
        self.assertNotIn("extra", str(result))
        run["excluded_fields"] = ["legacy-id"]
        self.assertNotIn("legacy-id", str(device_summary(run, questions, {"a": "correct"})))

    def test_first_scan_and_arrival_use_capture_time_even_after_late_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t", username="fixture", display_name="fixture", password="fixture")
            store.create_class(class_id="c", teacher_id="t", name="模拟班")
            store.add_student(student_id="s", class_id="c", seat_no="01", name="模拟学生")
            context = dict(teacher_id="t", class_id="c", student_id="s")
            captures = [
                ("second", "2026-12-06T08:00:01.120000+08:00", "correct"),
                ("first", "2026-12-05T23:59:59+08:00", "incorrect"),
                ("archive", "2026-12-06T08:01:03+08:00", None),
            ]
            for event_id, captured, verdict in captures:
                raw = event_id.encode()
                event = store.record_capture_event(event_id=event_id, teacher_id="t", class_id="c",
                                                   device_id="unit", captured_at=captured, roster_sha256="",
                                                   original_bytes=raw, page_bytes_list=[raw])
                sha = event["original_sha256"]
                sid = event_id + "-p1"
                if verdict:
                    store.save_submission(submission_id=sid, **context, run={
                        "workbook_id": "wb", "page": 12, "frozen_inputs": {"photo_sha256": sha},
                        "records": {"q1_f1": {"verdict": verdict}},
                    })
                store.upsert_capture_page(page_id=sid, event_id=event_id, position=1, **context,
                                          workbook_id="wb", page=12, photo_sha256=sha,
                                          status="graded" if verdict else "archived_marked",
                                          submission_id=sid if verdict else None)
            def result():
                return store.build_device_feedback("c")["assignments"][0]["results"][0]

            self.assertEqual(result()["first_scan"]["submission_id"], "first-p1")
            self.assertEqual(result()["first_scan"]["grade"], "错1题")
            self.assertEqual(result()["captured_at"], iso_to_epoch_seconds(captures[2][1]))
            self.assertEqual(result()["archive_scan"]["submission_id"], "cp_archive-p1")
            store.discard_capture_page("archive-p1", teacher_id="t")
            self.assertIsNone(result()["archive_scan"])
            self.assertEqual(result()["captured_at"], iso_to_epoch_seconds(captures[0][1]))
            self.assertIsNone(store.get_device_scan_record("cp_archive-p1", allowed_class_ids={"c"}))
            self.assertIsNone(store.get_device_scan_record("cp_first-p1", allowed_class_ids={"c"}))
            store.discard_capture_page("first-p1", teacher_id="t")
            self.assertEqual(result()["first_scan"]["grade"], "全对")
            self.assertIsNone(store.get_device_scan_record("first-p1", allowed_class_ids={"c"}))

    def test_counts_distinct_questions_and_handles_missing_old_keys(self):
        verdicts = {"q1_f1": "incorrect", "q1-f2": "incorrect", "q2_f1": "review"}
        result = grade_summary(verdicts, question_numbers([], verdicts))
        self.assertEqual((result["grade"], result["state"]), ("错1题", "review"))
        self.assertEqual(result["incorrect_questions"], ["1"])
        self.assertEqual(result["review_questions"], ["2"])
        self.assertEqual(grade_summary({}, {})["grade"], "待定")
        self.assertEqual(grade_summary({"legacy": "incorrect"}, {"legacy": ""})["grade"], "错题待核")

    def test_locator_timeout_survives_concurrent_polling_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "fixture.jpg"
            Image.new("RGB", (160, 240)).save(photo)
            started, release = threading.Event(), threading.Event()
            def timeout(**_):
                started.set()
                release.wait(3)
                raise TimeoutError()

            client = Mock()
            client.call_json.side_effect = timeout
            args = (photo, "submission", "q1", "第一题", [{"field_id": "q1_f1", "literal": ""}])
            cache = ScanBoxCache(Path(tmp), lambda: client)
            try:
                self.assertEqual(cache.get(*args, wait=False), {})
                self.assertTrue(started.wait(2))
                self.assertEqual(cache.get(*args, wait=False), {})
                release.set()
                self.assertEqual(cache.get(*args, wait=True), {})
            finally:
                release.set()
                cache.close()
            reopened = ScanBoxCache(Path(tmp), lambda: client)
            try:
                self.assertEqual(reopened.get(*args, wait=True), {})
            finally:
                reopened.close()
            client.call_json.assert_called_once()

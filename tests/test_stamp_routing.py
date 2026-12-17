import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pgj.stamp_routing import resolve
from pgj.storage import PGJStore
from pgj.worker import GradingWorker
from test_worker_and_migration import _SequenceVLM, _jpeg_bytes


class StampTests(unittest.TestCase):
    def route(self, readings, vote=("12", True, .1), second=False, manual_label=None):
        with patch("pgj.stamp_routing.candidate", return_value=vote), patch(
            "pgj.stamp_routing.components", return_value=(None, [1, 2] if second else [])
        ):
            class Band:
                def __getitem__(self, key):
                    return self
            return resolve([Band()] * len(readings), readings, None, {"101", "102"}, manual_label=manual_label)

    def test_manual_class_overrides_labels_but_preserves_seat_checks(self):
        def manual(readings, **opts):
            return self.route(readings, manual_label="102", **opts)
        self.assertEqual(manual([("101", "12"), ("?", "21")]), ("102", "12"))
        self.assertEqual(manual([(None, "12")]), ("102", "12"))
        self.assertEqual(manual([("12", "102")]), ("102", "12"))
        self.assertEqual(manual([("12", "101")]), ("102", None))
        self.assertEqual(manual([("101", "21")]), ("102", None))
        self.assertEqual(manual([("101", "12")], vote=None), ("102", None))
        self.assertEqual(manual([("101", "12"), (None, "12")], second=True), ("102", None))

    def test_back_print_cannot_supply_or_replace_the_front_identity(self):
        self.assertEqual(self.route([("102", "12"), (None, "21")]), ("102", "12"))
        self.assertEqual(self.route([(None, None), ("102", "21")], None), ("102", None))
        self.assertEqual(self.route([("102", "21"), ("102", "21")]), ("102", None))
        self.assertEqual(self.route([("102", "12"), (None, "21")], second=True), ("102", None))

    def test_class_conflict_unread_label_and_extra_writing_block_default(self):
        for labels in (("101", "102"), ("?", None), ("103", None), (None, None)):
            self.assertEqual(self.route([(label, "12") for label in labels]), ("?", None))
        self.assertEqual(self.route([(None, "12")], ("12", False, .1)), (None, "12"))

    def test_three_digit_class_requires_separate_ink_and_clear_stamp(self):
        self.assertEqual(self.route([("12", "102")]), ("102", "12"))
        self.assertEqual(self.route([("12", "102")], ("12", False, .1)), ("?", None))
        self.assertEqual(self.route([("101", "102")]), ("101", None))

    def test_worker_never_splits_or_silently_archives_ambiguous_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t", username="t", display_name="T", password="pw")
            for label in ("101", "102"):
                store.create_class(class_id=label, teacher_id="t", name=label)
                for seat in ("12", "21"):
                    store.add_student(student_id=label+seat, class_id=label, seat_no=seat, name="test")
            token = store.issue_device_token(device_id="test", teacher_id="t", class_id="101",
                allowed_class_ids=["101", "102"], unlabeled_class_id="101")
            folder = Path(tmp) / "stamp-routing"
            folder.mkdir()
            path = folder / (hashlib.sha256(b"test").hexdigest() + ".json")
            path.write_text(json.dumps(dict(classes=["101", "102"], digits=[[[0]*20]*30]*10)))
            for idx, label in enumerate(("102", None, "102", "101", "101")):
                if idx == 2:
                    path.write_text("{}")
                if idx >= 3:
                    path.write_text(json.dumps(dict(classes=["101", "102"], digits=[[[0]*20]*30]*10,
                                                    require_prefix={"102": "classic"} if idx == 4 else {})))
                img = _jpeg_bytes()
                store.record_capture_event(event_id=f"test{idx}", teacher_id="t", class_id="101",
                    manual_class_id="102" if idx >= 3 else None,
                    device_id="test", device_token_hash=hashlib.sha256(token.encode()).hexdigest(),
                    captured_at="2026-12-10T00:00:00+08:00", roster_sha256="r",
                    original_bytes=img, page_bytes_list=[img, img])
                vlm = _SequenceVLM([dict(page=8, class_label=label, student_number="12",
                                          already_teacher_marked=True),
                                    dict(page=9, class_label=None, student_number="21")])
                with patch("pgj.stamp_routing.candidate", return_value=("12", True, .1)):
                    self.assertTrue(GradingWorker(store, lambda: vlm).process_one())
                pages = [p for p in store.list_capture_pages(teacher_id="t", status_filter="all")["items"]
                         if p["event_id"] == f"test{idx}"]
                self.assertEqual(len(pages), 2)
                if idx in (0, 3):
                    self.assertEqual({p["student_id"] for p in pages}, {"10212"})
                elif idx == 4:
                    self.assertEqual({p["class_id"] for p in pages}, {"102"})
                    self.assertEqual({p["student_id"] for p in pages}, {None})
                    self.assertFalse(any(p["status"] in ("graded", "archived_marked") for p in pages))
                else:
                    self.assertEqual({p["status"] for p in pages}, {"unknown_class"})

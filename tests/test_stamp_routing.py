import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from pgj.stamp_routing import components, for_device, glyph, resolve
from pgj.storage import PGJStore
from pgj.worker import GradingWorker
from test_worker_and_migration import _SequenceVLM, _jpeg_bytes


class StampTests(unittest.TestCase):
    @staticmethod
    def _stamp_images():
        """Synthetic 01, with a second version bridged by two rows of ink."""
        import numpy as np

        paper = np.full((200, 800, 3), 245, dtype="uint8")
        clean = paper.copy()
        blue = (36, 93, 166)
        clean[28:70, 40:65] = blue
        clean[34:64, 46:59] = 245
        clean[28:70, 76:83] = blue
        clean[28:34, 69:83] = blue
        clean[64:70, 69:90] = blue
        mask, boxes = components(clean)
        templates = np.zeros((10, 30, 20), dtype="float32")
        for i, box in enumerate(boxes):
            templates[i] = glyph(mask, box)
        joined = clean.copy()
        joined[30:32, 64:70] = blue
        return paper, clean, joined, templates

    def test_touching_digits_only_recover_on_selected_side_and_never_replace_a_conflict(self):
        paper, clean, joined, templates = self._stamp_images()

        def identify(front, back=paper, *, left=None, fixed=True):
            return resolve([front, back], [(None, left), (None, "10")], templates, {"102"},
                           manual_label="102", fixed_side=fixed)

        self.assertEqual(components(joined)[1], [])
        self.assertEqual(identify(joined), ("102", "01"))
        self.assertEqual(identify(joined, fixed=False), ("102", None))
        self.assertEqual(identify(joined, left="10"), ("102", None))
        self.assertEqual(identify(paper, joined), ("102", None))
        self.assertEqual(identify(joined, joined[:, ::-1]), ("102", None))
        for stamp in (clean, joined):
            for cropped in (stamp[:, 41:], stamp[:69], stamp[:, :89], stamp[29:]):
                self.assertEqual(identify(cropped), ("102", None))

    @staticmethod
    def _tilted_digits(number, angle):
        import cv2
        import numpy as np

        paper = np.full((120, 150, 3), 245, dtype="uint8")

        def draw(value):
            band = paper.copy()
            for i, digit in enumerate(value):
                cv2.putText(band, digit, (20 + i * 42, 80), cv2.FONT_HERSHEY_SIMPLEX,
                            1.5, (36, 93, 166), 5, cv2.LINE_8)
            return band

        templates = []
        for digit in "0123456789":
            mask, (box,) = components(draw(digit))
            templates.append(glyph(mask, box))
        tilted = cv2.warpAffine(draw(number), cv2.getRotationMatrix2D((55, 60), angle, 1),
                               (150, 120), flags=cv2.INTER_NEAREST, borderValue=(245, 245, 245))
        return paper, tilted, np.array(templates)

    def test_tilt_requires_agreement_before_and_after_leveling(self):
        for number, angle in (("31", 7), ("67", -7)):
            with self.subTest(number=number, angle=angle):
                paper, tilted, templates = self._tilted_digits(number, angle)
                diag = {}

                def check(*, left=None, back=paper, fixed=True, manual="102"):
                    return resolve([tilted, back], [("102", left), (None, "90")],
                                   templates, {"102"}, manual_label=manual, fixed_side=fixed,
                                   diagnostics=diag)

                with patch("pgj.stamp_routing._confirm_tilted_stamp", return_value=False):
                    self.assertEqual(check(), ("102", None))
                    self.assertEqual(diag, {"reason": "stamp_weak"})
                self.assertEqual(check(), ("102", number))
                self.assertEqual(diag, {})
                self.assertEqual(check(left="?"), ("102", number))
                self.assertEqual(check(fixed=False), ("102", None))
                self.assertEqual(check(manual=None), ("102", None))
                self.assertEqual(check(left="90"), ("102", None))
                self.assertEqual(diag["reason"], "stamp_conflict")
                self.assertEqual(check(back=tilted[:, ::-1]), ("102", None))
                self.assertEqual(diag["reason"], "stamp_second")
                self.assertEqual(resolve([tilted], [(None, None)], templates, {"102"},
                                         manual_label="102", fixed_side=True), ("102", None))

    def test_tilt_never_resolves_conflicting_digits_or_a_faint_fragment(self):
        from pgj.stamp_routing import candidate

        paper, tilted, templates = self._tilted_digits("31", 7)
        diag = {}

        def check(front):
            return resolve([front, paper], [(None, None)] * 2, templates, {"102"},
                           manual_label="102", fixed_side=True, diagnostics=diag)

        for conflict_at in (13, 23):
            def conflict(band, model, threshold, **kwargs):
                if threshold == conflict_at:
                    return "37", False, .10
                return candidate(band, model, threshold, **kwargs)
            with self.subTest(contrast=conflict_at), patch("pgj.stamp_routing.candidate", side_effect=conflict):
                self.assertEqual(check(tilted), ("102", None))
                self.assertEqual(diag["reason"], "stamp_ambiguous")
                if conflict_at == 23:
                    self.assertEqual(diag["candidates"], "31、37")
        with patch("pgj.stamp_routing._pair_vote",
                   side_effect=lambda band, model, threshold: ("37", .08, .11) if threshold == 32 else None):
            self.assertEqual(check(tilted), ("102", None))
            self.assertEqual(diag["reason"], "stamp_ambiguous")
        faint = tilted.copy()
        faint[faint[:, :, 0] < 100] = (210, 215, 225)
        self.assertEqual(check(faint), ("102", None))
        self.assertEqual(check(tilted[:, 25:]), ("102", None))
        self.assertEqual(check(paper), ("102", None))
        self.assertEqual(diag, {"reason": "stamp_missing"})

    def test_faint_reverse_ink_cannot_veto_a_clear_front_or_supply_a_joined_stamp(self):
        paper, clean, joined, templates = self._stamp_images()
        for contrast in (15, 20):
            back = joined[:, ::-1].copy()
            back[back[:, :, 0] < 100] = (210, 215, 210 + contrast)
            result = resolve([clean, back], [(None, "01"), (None, "10")], templates, {"102"},
                             manual_label="102", fixed_side=True)
            self.assertEqual(result, ("102", "01"))
        for stamp in (clean, joined):
            faint = stamp.copy()
            faint[faint[:, :, 0] < 100] = (210, 215, 225)
            self.assertEqual(resolve([faint, paper], [(None, None)] * 2, templates, {"102"},
                                     manual_label="102", fixed_side=True), ("102", None))

    def test_class_number_in_the_seat_slot_does_not_corroborate_a_weak_stamp(self):
        paper, clean, _, templates = self._stamp_images()
        clean[29:50, 94:118] = 90  # Separate handwritten class beside the stamp.

        def identify(front):
            return resolve([front, paper], [(None, "102"), (None, "10")], templates, {"102"},
                           manual_label="102", fixed_side=True)

        self.assertEqual(identify(clean), ("102", "01"))
        self.assertEqual(identify(clean[:, 41:]), ("102", None))
        faint = clean.copy()
        faint[faint[:, :, 0] < 80] = (210, 215, 225)
        self.assertEqual(identify(faint), ("102", None))

    def test_only_skipped_header_can_be_omitted_both_photos_are_required(self):
        paper, clean, _, templates = self._stamp_images()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SimpleNamespace(data_dir=root, photo_path=lambda sha: root / sha)
            folder = root / "stamp-routing"
            folder.mkdir()
            path = folder / (hashlib.sha256(b"scanner").hexdigest() + ".json")
            path.write_text(json.dumps(dict(classes=["102"], digits=templates.tolist())))
            for name, band in (("left.png", clean), ("right.png", paper)):
                photo = Image.new("RGB", (800, 1000), "white")
                photo.paste(Image.fromarray(band))
                photo.save(root / name)

            diag = {}

            def check(left=None, skip=1, front="left.png", back="right.png"):
                target = dict(student_number="10", class_label=None, workbook_prefix=None)
                return for_device(store, "scanner", [(1, front, left), (2, back, target)], [{"name": "102"}],
                                  manual_label="102", skipped_positions={skip}, diagnostics=diag)

            self.assertEqual(check(), ("102", "01"))
            self.assertEqual(check(left={}), ("?", None))
            self.assertEqual(check(skip=2), ("?", None))
            self.assertEqual(diag, {"reason": "stamp_incomplete"})
            self.assertEqual(check(front="right.png", back="left.png"), ("102", None))
            with self.assertLogs(level="ERROR"):
                self.assertEqual(check(front="missing"), ("?", None))
                self.assertEqual(check(back="missing"), ("?", None))
            self.assertEqual(diag, {"reason": "stamp_unavailable"})
            path.write_text(json.dumps(dict(classes=["102"], digits=templates.tolist(),
                                            require_prefix={"102": "classic"})))
            self.assertEqual(check(), ("?", None))
            self.assertEqual(diag, {"reason": "stamp_prefix"})
            path.write_text(json.dumps(dict(classes=["101"], digits=templates.tolist())))
            self.assertEqual(check(), ("?", None))
            self.assertEqual(diag, {"reason": "stamp_class"})
            path.unlink()
            self.assertIsNone(check())
            self.assertEqual(diag, {})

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

"""Unit tests for display-only visual_audit crop verification and box retention."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from pgj.visual_audit import (
    ReviewImageCache,
    ScanBoxCache,
    _confirm_crop_contents,
    _crop_read_matches,
    _literal_signature,
    locate_blank_page_slots,
    locate_question_and_exceptions,
    render_highlighted_question_crop,
)
from pgj.storage import PGJStore
from pgj.vlm import CallUsage


def _fake_vlm_resp(parsed_json: dict) -> SimpleNamespace:
    return SimpleNamespace(
        parsed_json=parsed_json,
        model="mock-vlm",
        input_sha256="deadbeef",
        usage=CallUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, latency_ms=100, estimated_cost_cny=0.0001),
    )


class ReviewImageCacheTests(unittest.TestCase):
    def test_diagram_labels_and_untrusted_openings(self):
        from pgj.review_context import guard_diagram_slots

        fields = [{"field_id": f, "prompt_label": label, "display_template": "（{{slot}}）cm"}
                  for f, label in (("a", "竖边长"), ("b", "斜边长"), ("c", "总长"))]
        questions = [{"question_id": "x", "fields": fields}]
        client = Mock()
        client.call_json.return_value = _fake_vlm_resp({"anchors": {}})
        with patch("pgj.visual_audit._prepare_blank_image_bytes", return_value=b""):
            locate_blank_page_slots(client, Path("blank"), {"questions": questions})
        prompt = client.call_json.call_args.kwargs["user_text"]
        for label in ("竖边长", "斜边长"):
            self.assertIn(label, prompt)
        slots = {"a": ("field", [60, 200, 100, 230]), "b": ("nearby", [300, 180, 355, 210]),
                 "c": ("line", [50, 350, 380, 410])}
        guarded = guard_diagram_slots(questions, slots, labeled=False)
        self.assertEqual({x[0] for x in guarded.values()}, {"question"})
        guarded = guard_diagram_slots(questions, slots, labeled=True)
        self.assertEqual(guarded["a"], slots["a"])
        self.assertEqual(guarded["b"][0], "question")
        self.assertEqual(guarded["c"][0], "nearby")

    def test_solution_line_requires_matching_print(self):
        import numpy as np
        from pgj.review_context import _solution_line, _underlines
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.png"
            page = Image.new("L", (1000, 1500), "white")
            ImageDraw.Draw(page).line((100, 600, 410, 600), fill=0, width=2)
            page.save(path)
            bars = _underlines(path)
        scan = np.zeros((1500, 1000), np.uint8)
        self.assertIsNone(_solution_line(bars, scan, np.eye(3), (255, 380)))
        scan[610:612, 100:410] = 255
        self.assertEqual(_solution_line(bars, scan, np.eye(3), (255, 380))[0], "line")
        self.assertIsNone(_solution_line(bars * 2, scan, np.eye(3), (255, 380)))

    def test_repeated_rows_with_projection_offset_use_neighboring_print(self):
        import cv2 as cv
        import numpy as np
        from pgj.review_context import _local_box

        ink = np.zeros((1500, 1000), np.uint8)
        slots = []
        for i, y in enumerate((1320, 1380), 1):
            cv.putText(ink, str(i), (130, y + 25), cv.FONT_HERSHEY_SIMPLEX, 1, 180, 2)
            cv.putText(ink, "answer", (300, y + 25), cv.FONT_HERSHEY_SIMPLEX, 1, 180, 2)
            cv.rectangle(ink, (200, y), (280, y + 30), 180, 2)
            slots.append((200, y, 280, y + 30))
        # The second row projects closer to the first than to its own answer.
        scan = np.roll(ink, 34, axis=0)
        scope, box = _local_box(ink, scan, np.eye(3), slots, (240, 930))
        self.assertEqual(scope, "field")
        self.assertAlmostEqual((box[1] + box[3]) / 2, (1395 + 34) / 1.5, delta=2)
        self.assertIsNone(_local_box(ink, np.zeros_like(scan), np.eye(3), slots, (240, 930)))

    def test_objective_coordinates_follow_exif_without_reusing_legacy_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            photo = directory / "scan.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (600, 300), "white").save(photo, exif=exif)
            cache = ReviewImageCache(directory / "jpeg")
            boxes = {"question_box": [0, 0, 1000, 1000], "focus_boxes": {}}
            for oriented, expected in ((False, (600, 300)), (True, (300, 600))):
                crop = cache.render(photo, {**boxes, "exif_transposed": oriented}, {}, None, "question")
                with Image.open(io.BytesIO(crop)) as im:
                    self.assertEqual(im.size, expected)

    def test_approximate_box_is_dashed_and_cached_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "scan.jpg"
            Image.new("RGB", (1000, 1000), "white").save(photo)
            cache = ReviewImageCache(Path(tmp) / "jpeg")
            boxes = {"focus_boxes": {"a": [400, 450, 600, 550]}}
            for nearby in (False, True):
                data = cache.render(photo, {**boxes, "nearby": nearby}, {"a": "incorrect"}, "a", "question")
                with Image.open(io.BytesIO(data)) as im:
                    # The shared 6/1000 padding moves the top edge to y=444.
                    edge = [im.getpixel((x, 445))[1] < 140 for x in range(400, 600)]
                    self.assertTrue(any(edge))
                    self.assertEqual(all(edge), not nearby)

    def test_cache_only_miss_never_starts_a_locator(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            factory = Mock()
            locator = ScanBoxCache(directory, factory)
            try:
                boxes = locator.get(directory / "photo.jpg", "s", "q", "Q", [],
                                    wait=True, cache_only=True)
                self.assertEqual(boxes, {})
                factory.assert_not_called()
                self.assertEqual(list(directory.iterdir()), [])
            finally:
                locator.close()

    def test_concurrent_render_expiry_and_photo_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            source = Path(tmp) / "example.jpg"
            Image.new("RGB", (200, 300), "white").save(source)
            sha, photo = store.store_photo_bytes(source.read_bytes())
            root = store.data_dir / "highlights"
            marker = root / "scan-example.json"
            marker.write_text('{"state":"failed"}', encoding="utf-8")
            cache = ReviewImageCache(root / "jpeg")
            boxes = {"question_box": [10, 20, 950, 450], "focus_boxes": {"f": [50, 30, 180, 140]}}

            def read(_):
                return cache.render(photo, boxes, {"f": "incorrect"}, "f", "focus")

            with patch("pgj.visual_audit.render_highlighted_question_crop",
                       wraps=render_highlighted_question_crop) as render, ThreadPoolExecutor(6) as pool:
                results = list(pool.map(read, range(12)))
                render.assert_called_once()
            self.assertEqual(len(set(results)), 1)
            path = next((cache.directory / sha).glob("*.jpg"))
            path.write_bytes(b"truncated")
            self.assertEqual(read(0), results[0])
            for old in (path, marker):
                os.utime(old, (1000000000, 1000000000))
            cache.expire_old_images()
            self.assertFalse(path.exists())
            self.assertTrue(marker.exists())
            self.assertEqual(read(0), results[0])
            self.assertTrue(store.delete_photo_if_unreferenced(sha))
            self.assertFalse(path.exists())
            self.assertTrue(marker.exists())


class TestVisualAuditCropMatching(unittest.TestCase):
    def test_judge_mark_variants_match_and_opposites_reject(self) -> None:
        for obs in ("×", "✗", "✘", "✕", "✖", "X", "x", "错", "(×)", "（X）"):
            self.assertTrue(_crop_read_matches(obs, "×"), f"expected {obs!r} to match ×")
            self.assertTrue(_crop_read_matches(obs, "✗"), f"expected {obs!r} to match ✗")
        for obs in ("√", "✓", "✔", "对", "（√）"):
            self.assertTrue(_crop_read_matches(obs, "√"), f"expected {obs!r} to match √")
        # Opposite judge marks must still be rejected as misalignment.
        self.assertFalse(_crop_read_matches("√", "×"))
        self.assertFalse(_crop_read_matches("×", "√"))
        self.assertEqual(_literal_signature("X"), "×")
        self.assertEqual(_literal_signature("✓"), "√")

    def test_equation_and_unit_containment_matches(self) -> None:
        self.assertTrue(_crop_read_matches("16", "2×8=16(颗)"))
        self.assertTrue(_crop_read_matches("2×8=16", "2×8=16(颗)"))
        self.assertTrue(_crop_read_matches("16颗", "2×8=16(颗)"))
        self.assertTrue(_crop_read_matches("2*8=16", "2×8=16(颗)"))

    def test_messy_handwriting_similarity_and_wrong_slot_rejection(self) -> None:
        # 1-digit difference in a 7-digit messy code still confirms the crop is on the right slot.
        self.assertTrue(_crop_read_matches("1994368", "1994308"))
        self.assertTrue(_crop_read_matches("1994 3 0 8", "1994308"))
        # Completely different numbers indicate misalignment to a neighboring slot.
        self.assertFalse(_crop_read_matches("2025", "1994308"))
        self.assertFalse(_crop_read_matches("81", "42"))
        self.assertFalse(_crop_read_matches("9", "5"))

    def test_numbers_cannot_use_neighboring_digits_for_validation(self):
        self.assertTrue(_crop_read_matches("（ ２ ）米", "2"))
        self.assertTrue(_crop_read_matches("(35)厘米", "35"))
        for value in ("(2)米(35)厘米", "135", "3.5", "-35", "035", "(3)(5)", "3 5"):
            self.assertFalse(_crop_read_matches(value, "35"), value)

    def test_null_crop_read_behavior(self) -> None:
        # Short 1-2 char marks (×/√/single digits) keep the verification-approved box on null.
        self.assertTrue(_crop_read_matches(None, "×"))
        self.assertTrue(_crop_read_matches(None, "√"))
        self.assertTrue(_crop_read_matches(None, "5"))
        # Long answers with completely empty crop (null) are still rejected as blank/wrong crop.
        self.assertFalse(_crop_read_matches(None, "1994308"))
        self.assertFalse(_crop_read_matches("", "2×8=16(颗)"))

    def test_blank_slot_retained_without_extra_crop_vlm_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "page.jpg"
            Image.new("RGB", (600, 800), color="white").save(photo)
            client = Mock()
            verified, calls = _confirm_crop_contents(
                client,
                photo,
                {"q1_f1": [100, 100, 220, 160]},
                [{"field_id": "q1_f1", "literal": ""}],
            )
            self.assertIn("q1_f1", verified)
            self.assertEqual(calls, {})
            client.call_json.assert_not_called()

    def test_locate_question_and_exceptions_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "page.jpg"
            Image.new("RGB", (800, 1000), color="white").save(photo)
            client = Mock()
            client.call_json.side_effect = [
                # Step 1: whole-page locate
                _fake_vlm_resp({
                    "question_box": [50, 100, 950, 450],
                    "focus_boxes": {
                        "q1_f1": [700, 150, 760, 190],
                        "q1_f2": [700, 230, 760, 270],
                    },
                }),
                # Step 2: whole-page visual verification accepts Q, F1, F2
                _fake_vlm_resp({"accepted": ["Q", "F1", "F2"]}),
                # Step 3a: crop read for q1_f1 returns 'X' (variant of '×') -> kept
                _fake_vlm_resp({"literal": "X"}),
                # Step 3b: crop read for q1_f2 returns '99' (contradicts '42') -> rejected
                _fake_vlm_resp({"literal": "99"}),
            ]
            boxes, meta = locate_question_and_exceptions(
                client,
                photo,
                question_id="q1",
                question_title="判断题",
                targets=[
                    {"field_id": "q1_f1", "prompt_label": "10. 学号", "literal": "×"},
                    {"field_id": "q1_f2", "prompt_label": "11. 校验", "literal": "42"},
                ],
            )
            self.assertEqual(boxes["question_box"], [50, 100, 950, 450])
            self.assertIn("q1_f1", boxes["focus_boxes"])
            self.assertNotIn("q1_f2", boxes["focus_boxes"])
            self.assertTrue(meta["crop_reads"]["q1_f1"]["matched"])
            self.assertEqual(meta["crop_reads"]["q1_f1"]["observed"], "X")
            self.assertFalse(meta["crop_reads"]["q1_f2"]["matched"])
            self.assertEqual(meta["crop_reads"]["q1_f2"]["observed"], "99")

    def test_snap_blank_page_anchors_aligns_drifted_pins_and_skips_open(self) -> None:
        from PIL import ImageDraw
        from pgj.visual_audit import snap_blank_page_anchors

        with tempfile.TemporaryDirectory() as tmp:
            blank = Path(tmp) / "blank.jpg"
            img = Image.new("RGB", (1000, 1500), "white")
            draw = ImageDraw.Draw(img)
            # Draw two printed blank parentheses pairs on the same row (y=300..332 -> cy=211)
            # Left pair: x=260..340 (cx=300), Right pair: x=660..740 (cx=700)
            for lx, rx in ((260, 340), (660, 740)):
                draw.rectangle((lx, 300, lx + 4, 332), fill="black")
                draw.rectangle((rx - 4, 300, rx, 332), fill="black")
            # Draw one box on a lower row (y=600..636 -> cy=412, cx=420)
            draw.rectangle((380, 600, 384, 636), fill="black")
            draw.rectangle((456, 600, 460, 636), fill="black")
            img.save(blank, format="JPEG", quality=95)

            ak = {
                "questions": [],
                "rules": [
                    {"rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 1},
                    {"rule_id": "r2", "field_ids": ["q1_f2"], "kind": "choice", "accepted": ["米"]},
                    {"rule_id": "r3", "field_ids": ["q2_f1"], "kind": "open_question", "basis": "解答"},
                    {"rule_id": "r4", "field_ids": ["q3_f1"], "kind": "integer", "expected": 5},
                ],
            }
            # Simulate VLM rough anchors drifted horizontally onto the question text
            rough = {
                "q1_f1": [210, 222],  # drifted 90px left from cx=300
                "q1_f2": [610, 200],  # drifted 90px left from cx=700
                "q2_f1": [410, 415],  # open_question near lower slot -> must NOT snap
                "q3_f1": [850, 800],  # far from any bracket -> stays untouched
            }
            snapped, count = snap_blank_page_anchors(blank, ak, rough)
            self.assertEqual(count, 2)
            self.assertLessEqual(abs(snapped["q1_f1"][0] - 300), 6)
            self.assertLessEqual(abs(snapped["q1_f1"][1] - 211), 6)
            self.assertLessEqual(abs(snapped["q1_f2"][0] - 700), 6)
            self.assertLessEqual(abs(snapped["q1_f2"][1] - 211), 6)
            # open_question and distant anchor remain unchanged
            self.assertEqual(snapped["q2_f1"], [410, 415])
            self.assertEqual(snapped["q3_f1"], [850, 800])


if __name__ == "__main__":
    unittest.main()

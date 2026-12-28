"""Display-only localization checks for complete handwritten equations."""

import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cv2 as cv
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Written line display tests require OpenCV and NumPy") from exc

from pgj import review_context as ctx


class WrittenLineContextTests(unittest.TestCase):
    def setUp(self):
        self.blank = Path("synthetic-blank.jpg")
        self.photo = Path("synthetic-photo.jpg")
        self.ink = np.zeros((1500, 1000), np.uint8)
        self.scan = np.zeros_like(self.ink)
        self.enterContext(patch.object(ctx, "_blank_slots", return_value=(self.ink, [])))
        self.enterContext(patch.object(ctx, "_alignment", return_value=(np.eye(3), None)))
        self.enterContext(patch.object(ctx, "_print_contrast", return_value=self.scan))
        for read in (ctx._underlines, ctx._written_underlines, ctx.scan_slots):
            read.cache_clear()
            self.addCleanup(read.cache_clear)

    def test_full_width_of_sloping_lines_across_both_columns(self):
        cv.line(self.ink, (100, 590), (400, 601), 255, 1)
        cv.line(self.ink, (570, 606), (915, 596), 255, 2)
        cv.line(self.scan, (100, 604), (400, 611), 255, 1)
        cv.line(self.scan, (570, 595), (915, 577), 255, 2)
        # Handwriting may touch the line or obscure a part of it.
        cv.putText(self.scan, "28-12=16", (146, 605), cv.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
        self.scan[565:610, 722:739] = 0
        pts = (("a", 240, 380), ("b", 725, 390))
        result = ctx.scan_slots(self.blank, self.photo, pts, written_lines=("a", "b"))
        for fid, left, right in [("a", 100, 400), ("b", 570, 915)]:
            scope, (x1, y1, x2, y2) = result[fid]
            self.assertEqual(scope, "line")
            self.assertLessEqual(x1, left)
            self.assertGreaterEqual(x2, right)
            self.assertTrue(0 < y1 < y2 < 1000)
        self.assertLess(result["a"][1][2], result["b"][1][0])

    def test_does_not_select_a_diagram_or_ambiguous_line(self):
        cv.line(self.ink, (100, 600), (450, 610), 255, 2)
        cv.line(self.ink, (290, 605), (290, 586), 255, 2)
        cv.rectangle(self.ink, (510, 570), (890, 630), 255, 1)
        self.assertEqual(ctx._written_underlines(self.blank), [])
        bars = [(100, 600, 330)]
        anchor = (260, 380)
        self.assertIsNone(ctx._written_line(bars, self.scan, np.eye(3), anchor))
        cv.line(self.scan, (100, 602), (230, 605), 255, 2)
        self.assertIsNone(ctx._written_line(bars, self.scan, np.eye(3), anchor))
        cv.line(self.scan, (100, 600), (430, 600), 255, 2)
        self.assertIsNone(ctx._written_line(bars * 2, self.scan, np.eye(3), anchor))
        self.assertIsNone(ctx._written_line(bars, self.scan, np.eye(3), (260, 210)))
        cv.line(self.scan, (100, 620), (430, 620), 255, 2)
        self.assertIsNone(ctx._written_line(bars, self.scan, np.eye(3), anchor))

    def test_no_duplicate_out_of_page_or_unregistered_box(self):
        self.ink[600:602, 110:500] = 255
        self.scan[:] = self.ink
        pts = (("a", 250, 385), ("b", 260, 385))
        self.assertEqual(ctx.scan_slots(self.blank, self.photo, pts, written_lines=("a", "b")), {})
        off_page = np.eye(3)
        off_page[0, 2] = -180
        self.assertIsNone(ctx._written_line(ctx._written_underlines(self.blank), self.scan,
                                            off_page, (250, 385)))
        with patch.object(ctx, "_alignment", return_value=None):
            self.assertEqual(ctx.scan_slots(self.blank, self.photo, pts[:1], written_lines=("a",)), {})

    def test_legacy_sum_keeps_its_path_and_cache_entry(self):
        self.ink[600:602, 110:500] = 255
        self.scan[:] = self.ink
        pts = (("a", 250, 385),)
        with patch.object(ctx, "_written_line", wraps=ctx._written_line) as written:
            legacy = ctx.scan_slots(self.blank, self.photo, pts, ("a",))
            self.assertEqual(legacy["a"][0], "line")
            written.assert_not_called()
            current = ctx.scan_slots(self.blank, self.photo, pts, ("a",), written_lines=("a",))
            self.assertEqual(current["a"][0], "line")
            written.assert_called_once()
            self.assertIs(legacy, ctx.scan_slots(self.blank, self.photo, pts, ("a",)))

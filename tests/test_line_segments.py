"""Ruler prompts, independent printed layout, and non-scoring review hints."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

try:
    import cv2 as cv
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    raise unittest.SkipTest("requires the optional capture dependencies") from exc

from pgj.collector_feedback import device_summary, student_verdicts
from pgj.line_segments import _specified_length, screen_line_segments
from pgj.objective_service import Readers, grade_objective_submission, replay_objective_records
from pgj.service import build_exception_list


def worksheet(lengths=(0, 0), *, top=450, shift=0, scale=1, extra=False):
    """Use synthetic repeated print patterns so tests require no fonts or photos."""
    image = np.full((1800, 1200), 245, dtype=np.uint8)
    for i, length in enumerate(lengths):
        y = top + 180 * i
        cv.putText(
            image, f"{i+1}) RULE ABC {i+1} END", (210 + shift, y),
            cv.FONT_HERSHEY_SIMPLEX, 1.35, 10, 3,
        )
        if length:
            x = 250 + shift
            cv.line(image, (x, y + 75), (x + length, y + 75), 70, 2)
            if extra:
                cv.line(image, (x, y + 100), (x + length, y + 100), 80, 2)
    image = cv.resize(image, None, fx=scale, fy=scale)
    return cv.imencode(".png", image)[1].tobytes()


def approved_key(source):
    fields = [
        {
            "field_id": fid, "prompt_label": f"画一条{n}厘米长的线段",
            "question_text": f"（{i}）画一条{n}厘米长的线段。",
        }
        for i, (fid, n) in enumerate([("first", 3), ("second", 2)], start=1)
    ]
    return {
        "status": "teacher_approved",
        "blank_photo_sha256": hashlib.sha256(source).hexdigest(),
        "questions": [{"fields": fields}],
        "rules": [{"kind": "open_question", "field_ids": [f["field_id"]]} for f in fields],
    }


class LineSegmentTest(unittest.TestCase):
    def setUp(self):
        self.source = worksheet()
        self.key = approved_key(self.source)

    def test_direct_and_comparative_prompts(self):
        for prompt, target in [
            ("画一条6厘米长的线段", 6),
            ("画一条比5厘米短3厘米的线段", 2),
            ("（2）画出一条长 ２．５ CM 的线段。", 2.5),
            ("画一条比 15 毫米长 2 厘米的线段", 3.5),
            ("画一条20mm长的线段", 2),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(_specified_length(prompt), target)

    def test_drawing_only_submission_replays_without_charging_or_crediting(self):
        self.key.update(workbook_id="practice", page=8)
        self.key["questions"][0].update(question_id="q2", title="2. 画线段")
        for f, rule in zip(self.key["questions"][0]["fields"], self.key["rules"]):
            f["slot_kind"] = "open_question"
            rule["rule_id"] = "r-" + f["field_id"]
        readers = Readers(*(Mock(model=m) for m in "abc"))
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "drawing.png"
            for length, flagged in [(200, False), (400, True)]:
                photo.write_bytes(worksheet((300, length)))
                run = grade_objective_submission(readers, submission_id="s", image_path=photo,
                                                 answer_key=self.key, blank_photo=self.source)
                self.assertEqual(run["records"], replay_objective_records(json.loads(json.dumps(run)), self.key))
                self.assertEqual(len(run["excluded_fields"]), 0 if flagged else 2)
                self.assertEqual(len(run["records"]), 2 if flagged else 0)
                self.assertTrue(all(r["verdict"] == "uncertain" for r in run["records"].values()))
                self.assertEqual(build_exception_list([run])["teacher_burden_metrics"]["review_fields"],
                                 2 if flagged else 0)
                summary = device_summary(run, run["display_questions"], student_verdicts(run, {}))
                self.assertEqual(summary["grade"], "待定" if flagged else "未评")
                if flagged:
                    self.assertNotIn("仅批客观题", summary["summary"])
                self.assertEqual(run["totals"]["estimated_cost_cny"], 0)
                run["drawing_screen"]["photo_sha256"] = "wrong"
                with self.assertRaises(ValueError):
                    replay_objective_records(run, self.key)
        for client in readers.clients:
            client.call_json.assert_not_called()

    def test_no_guessing_on_unrelated_or_ambiguous_tasks(self):
        for label in [
            "用一条线段把长方形分割成两个三角形", "画两条3厘米的线段",
            "量一量这条线段", "连接两点", "画一条比3厘米短5厘米的线段",
            "画一条比铅笔长3厘米的线段", "画一条3厘米的线段，再画垂线",
        ]:
            with self.subTest(label=label):
                self.assertIsNone(_specified_length(label))
        self.assertEqual(screen_line_segments(b"", {**self.key, "status": "draft"}), {})
        self.key["rules"][0]["kind"] = "skip"
        self.key["rules"][1]["kind"] = "integer"
        self.assertEqual(screen_line_segments(b"", self.key), {})

    def test_consistency_is_not_a_grade_and_boxes_are_normalized_xyxy(self):
        before = deepcopy(self.key)
        hints = screen_line_segments(
            worksheet((300, 200), shift=33, scale=0.75), self.key, blank_photo=self.source
        )
        self.assertEqual(before, self.key)
        self.assertEqual(json.loads(json.dumps(hints)), hints)
        for i, (fid, expected) in enumerate((("first", 225), ("second", 150))):
            hint = hints[fid]
            self.assertEqual(hint["status"], "consistent")
            self.assertNotIn("verdict", hint)
            self.assertAlmostEqual(hint["length_px"], expected, delta=5)
            left, top, right, bottom = hint["evidence_box"]
            self.assertTrue(0 <= left < 283 / 1200 < (583 - 100 * i) / 1200 < right <= 1)
            self.assertTrue(0 <= top < (525 + 180 * i) / 1800 < bottom <= 1)
        self.assertLess(hints["first"]["evidence_box"][3], hints["second"]["evidence_box"][1])

    def test_ink_on_key_does_not_define_expected_lengths(self):
        source = worksheet((400, 400), top=1010)
        key = approved_key(source)
        hints = screen_line_segments(worksheet((300, 200), top=1010), key, blank_photo=source)
        self.assertEqual([h["status"] for h in hints.values()], ["consistent", "consistent"])
        wrong = screen_line_segments(worksheet((400, 400), top=1010), key, blank_photo=source)
        self.assertEqual([h["status"] for h in wrong.values()], ["review", "review"])
        self.assertTrue(all("比例" in h["reason"] for h in wrong.values()))

    def test_one_missing_or_multiple_strokes_require_review(self):
        for image in (worksheet((300, 0)), worksheet((300, 200), extra=True), self.source):
            hints = screen_line_segments(image, self.key, blank_photo=self.source)
            self.assertTrue(all(h["status"] == "review" for h in hints.values()))
            self.assertIsNone(hints["second"]["length_px"])
            self.assertIsNotNone(hints["second"]["evidence_box"])

    def test_unusable_or_unverified_source_never_localizes(self):
        for photo, source in [
            (b"bad", self.source), (worksheet(), b"bad"), (worksheet(), None),
            (worksheet(), worksheet((300, 200))), (worksheet(top=1200), self.source),
        ]:
            hints = screen_line_segments(photo, self.key, blank_photo=source)
            self.assertEqual(len(hints), 2)
            self.assertTrue(all(h["status"] == "review" for h in hints.values()))
            self.assertTrue(all(h["evidence_box"] is None for h in hints.values()))

    def test_single_line_or_multicolumn_tasks_are_not_auto_measured(self):
        image = worksheet((300, 200))
        question = self.key["questions"][0]
        question["layout_cols"] = 2
        hints = screen_line_segments(image, self.key, blank_photo=self.source)
        self.assertTrue(all(h["length_px"] is None for h in hints.values()))
        question.update(layout_cols=1, fields=question["fields"][:1])
        hints = screen_line_segments(image, self.key, blank_photo=self.source)
        self.assertEqual(set(hints), {"first"})
        self.assertEqual(hints["first"]["status"], "review")

    def test_mismatched_prompt_and_question_text_require_review(self):
        self.key["questions"][0]["fields"][0]["question_text"] = "画一条长4厘米的线段"
        hints = screen_line_segments(worksheet((300, 200)), self.key, blank_photo=self.source)
        self.assertTrue(all(h["status"] == "review" for h in hints.values()))
        self.assertTrue(all(h["evidence_box"] is None for h in hints.values()))

    def test_rotated_photo_and_three_rows(self):
        source = worksheet((0, 0, 0), top=670)
        key = approved_key(source)
        key["questions"][0]["fields"].append({
            "field_id": "third", "prompt_label": "画一条4厘米长的线段",
            "question_text": "（3）画一条4厘米长的线段。",
        })
        key["rules"].append({"kind": "open_question", "field_ids": ["third"]})
        data = worksheet((300, 200, 400), top=670)
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
        matrix = cv.getRotationMatrix2D((600, 900), 4, 1)
        rotated = cv.warpAffine(image, matrix, (1200, 1800), borderValue=255)
        hints = screen_line_segments(cv.imencode(".jpg", rotated)[1].tobytes(), key, blank_photo=source)
        self.assertEqual(len(hints), 3)
        self.assertTrue(all(h["status"] == "consistent" for h in hints.values()))
        self.assertAlmostEqual(hints["third"]["length_px"], 400, delta=7)

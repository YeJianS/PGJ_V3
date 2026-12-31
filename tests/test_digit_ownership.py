"""Offline tests for attribution of equal signs to handwritten results."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from test_objective import Reader, Readers, jpeg, make_key

if Readers:
    from pgj.objective_service import POLICY_VERSION, grade_objective_submission, replay_objective_records
    from pgj.objective_views import _printed_rows, evidence_views, unsafe_digit_fields


def sheet(cols=2, *, mixed=False):
    key = make_key(*({"kind": "integer", "expected": 18, "label": "6×3="} for _ in range(2 * cols)),
                   *({"kind": "integer", "expected": 8, "label": "2×（ ）＝16"}
                     for _ in range(2 * cols if mixed else 0)))
    q = key["questions"][0]
    q["layout_cols"] = cols
    for i, field in enumerate(q["fields"]):
        field["display_template"] = "6×3={{slot}}" if i < 2 * cols else "2×（{{slot}}）＝16"
    return key


def grid_image(cols):
    # Only the lower pair of rows survived detection. The image alone still
    # contains a unique, complete grid of the shape requested for the top pair.
    def draw(pen):
        for y in (490, 558):
            for col in range(cols):
                x = 150 + col * 225
                for dy in (0, 8):
                    pen.line((x, y + dy, x + 27, y + dy), fill="black", width=2)

    return jpeg(draw)


@unittest.skipUnless(Readers, "requires the optional capture dependencies")
class DigitOwnershipTests(unittest.TestCase):
    def test_a_unique_grid_does_not_establish_the_answer_side(self):
        for cols in (2, 3, 4):
            image = grid_image(cols)
            (digits,) = evidence_views(image, sheet(cols))
            self.assertEqual(list(digits.boxes), [f"a{i + 1}" for i in range(2 * cols)])
            key = sheet(cols, mixed=True)
            self.assertEqual(evidence_views(image, key), [])
            # A printed operand still competes when it has no grade.
            for rule in key["rules"][2 * cols:]:
                rule["kind"] = "skip"
            self.assertEqual(evidence_views(image, key), [])
            tail = key["questions"][0]["fields"][2 * cols:]
            for text in ("（ ）×2=16", "2×□＝16", "16÷___=2"):
                for field in tail:
                    field.update(display_template="", prompt_label=text)
                self.assertEqual(evidence_views(image, key), [])

    def test_missing_one_equal_sign_does_not_promote_the_remaining_rows(self):
        for cols in (2, 3, 4):
            fields = sheet(cols)["questions"][0]["fields"]
            signs = [(140 + 220 * col, y) for y in (290, 358, 426, 494) for col in range(cols)]
            self.assertEqual(list(_printed_rows(fields, cols, signs[:2 * cols]).values()), signs[:2 * cols])
            for i in range(len(signs)):
                with self.subTest(cols=cols, missing=i):
                    self.assertEqual(_printed_rows(fields, cols, signs[:i] + signs[i + 1:]), {})

    def test_other_equations_need_not_be_graded_to_compete(self):
        image = grid_image(3)
        key = sheet(3)
        # Two equations, each with two blanks, cannot supply a third column.
        fields = key["questions"][0]["fields"]
        for i, template in enumerate(("8+3=6+{{slot}}+□", "8+3=6+□+{{slot}}") * 2):
            fields.append({"field_id": f"b{i}", "display_template": template})
        self.assertEqual([v.kind for v in evidence_views(image, key)], ["digits"])
        extra = [{"field_id": f"c{i}", "question_text": "（ ）÷3＝4"} for i in range(3)]
        key["questions"].append({"question_id": "another", "layout_cols": 3, "fields": extra})
        self.assertEqual(evidence_views(image, key), [])
        key["questions"].pop()
        fields.append({"field_id": "more", "display_template": "8+3=6+{{slot}}"})
        self.assertEqual(evidence_views(image, key), [])
        # A full row of skipped result fields is also indistinguishable
        # from a graded row to a page-wide equals detector.
        fields[6:] = [{"field_id": f"d{i}", "display_template": "4+5={{slot}}"} for i in range(3)]
        self.assertEqual(evidence_views(image, key), [])

    def test_explicit_legacy_slot_positions_do_not_need_a_page_wide_grid(self):
        key = sheet(mixed=True)
        q = key["questions"][0]
        for i, f in enumerate(q["fields"][:4]):
            x, y = 200 + (i % 2) * 225, 495 + (i // 2) * 68
            f["rel_box"] = [x / 1200, y / 1750 - .01, .08, .02]
        for rule in key["rules"][4:]:
            rule["kind"] = "skip"
        (digits,) = evidence_views(grid_image(2), key)
        self.assertEqual(list(digits.boxes), ["a1", "a2", "a3", "a4"])
        recs = {fid: {"evidence_kind": "digits"} for fid in digits.boxes}
        self.assertEqual(unsafe_digit_fields(key["questions"], recs), set())

    def test_localizations_and_enlargements_are_excluded_together_only_in_new_policy(self):
        key = sheet(mixed=True)
        page = {f"a{i}": "18" if i <= 4 else "8" for i in range(1, 9)}
        printed = {f"a{i}": "16" for i in range(1, 5)}
        image = grid_image(2)
        (wrong,) = evidence_views(image, sheet())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.jpg"
            path.write_bytes(image)

            def run():
                readers = Readers(*(Reader(str(i), [page] + [printed] * 9) for i in range(3)))
                return grade_objective_submission(readers, submission_id="demo", image_path=path, answer_key=key)

            current = run()
            with patch("pgj.objective_service.evidence_views", return_value=[wrong]):
                old = run()
        self.assertEqual([c["view"] for c in current["calls"]["objective"]], ["page"] * 3)
        self.assertEqual({c["view"] for c in old["calls"]["objective"]}, {"page", "digits", "detail", "context"})
        self.assertEqual(current["records"]["a1"]["literal"], "18")
        self.assertEqual(old["records"]["a1"]["literal"], "16")
        for questions in (old["display_questions"], key["questions"]):
            self.assertEqual(unsafe_digit_fields(questions, old["records"]), set(printed))
        old["frozen_inputs"]["policy_version"] = "objective-consensus-v11"
        self.assertEqual(replay_objective_records(old, key), old["records"])
        old["frozen_inputs"]["policy_version"] = POLICY_VERSION
        before = deepcopy(old)
        self.assertEqual(replay_objective_records(old, key), current["records"])
        self.assertEqual(old, before)
        for view in ("digits", "detail", "context"):
            copy = deepcopy(old)
            call = next(c for c in copy["calls"]["objective"] if c["view"] == view)
            call["field_ids"] = ["a5"]
            with self.assertRaisesRegex(ValueError, "口算复读"):
                replay_objective_records(copy, key)
        for mode in ("order", "image"):
            copy = deepcopy(old)
            grids = [c for c in copy["calls"]["objective"] if c["view"] == "digits"]
            if mode == "order":
                for c in grids:
                    c["field_ids"] = list(reversed(c["field_ids"]))
            else:
                grids[-1]["image_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "口算复读"):
                replay_objective_records(copy, key)

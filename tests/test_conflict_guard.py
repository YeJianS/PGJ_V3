"""Synthetic objective-read regressions. No photos or external requests."""

from __future__ import annotations

import copy
import unittest

try:
    from pgj.objective_service import _grade_fields
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    _grade_fields = None


def grade(rule, page, check=(), *, label="", final=True, readers="abc"):
    key = {
        "questions": [{"fields": [{"field_id": "slot", "prompt_label": label}]}],
        "rules": [{"rule_id": "rule", "field_ids": ["slot"], **rule}],
    }
    calls = []
    for view, answers in (("page", page), ("check", check)):
        for model, text in zip(readers, answers):
            status = "unclear" if text is None else ("written" if text else "blank")
            data = text if isinstance(text, dict) else {"status": status, "literal": text or ""}
            calls.append({
                "view": view, "model": model, "field_ids": ["slot"], "readings": {"slot": data}
            })
    before = copy.deepcopy((key, calls))
    record = _grade_fields(key, calls, [], final=final)["slot"]
    if before != (key, calls):
        raise AssertionError("The frozen answer key and raw readings must stay unchanged")
    return record


def choice(*accepted):
    return {"kind": "choice", "accepted": list(accepted)}


@unittest.skipIf(_grade_fields is None, "requires the optional capture dependencies")
class ConflictGuardTests(unittest.TestCase):
    def test_partial_unit_is_not_completed_by_the_majority(self):
        for unit, partial in (("分米", "分"), ("毫米", "毫"), ("千克", "千"), ("厘米", "c")):
            full = "cm" if partial == "c" else unit
            with self.subTest(unit=unit):
                row = grade(choice(unit), [full, full, partial])
                self.assertEqual(row["reason"], "check_unit")
                self.assertTrue(row["review_required"])
                self.assertFalse(row["required_blank"])
                self.assertEqual(row["readings"][-1]["literal"], partial)
                self.assertEqual(row["literal"], "")
        self.assertEqual(grade(choice("厘米"), ["厘"] * 3)["verdict"], "incorrect")

    def test_approved_unit_spellings_keep_a_real_majority_reading(self):
        for token, word in (("m", "米"), ("g", "克"), ("s", "秒")):
            row = grade(choice(word), [token, word, token])
            self.assertEqual(row["verdict"], "correct")
            self.assertEqual(row["literal"], token)
            self.assertEqual(row["method"], "unit_spelling")
            self.assertEqual(row["model"], "a")
        self.assertTrue(grade(choice("米"), ["m", "厘米", "m"])["review_required"])
        self.assertTrue(grade(choice("北"), ["北", "D", "北"])["review_required"])

    def test_quantity_casing_requires_an_observed_spelling_and_declared_units(self):
        rule = choice("36千克", "36 kg")
        page = ["36KG", "36kg", "36kg"]
        check = ["36kg", "36KG"]
        record = grade(rule, page, check)
        self.assertEqual((record["verdict"], record["literal"]), ("correct", "36kg"))
        self.assertEqual(record["model"], "b")
        self.assertEqual(grade(rule, page, final=False)["reason"], "page_conflict")
        for other in ("36", "36千", "36g", "360kg", "", None):
            with self.subTest(other=other):
                self.assertTrue(grade(rule, page, [other, "36KG"])["review_required"])
        self.assertTrue(grade(choice("36千克"), page, check)["review_required"])

    def test_a_number_and_a_unit_remain_one_observed_answer(self):
        required = choice("36千克", "36kg")
        for short in ("36", "36千"):
            with self.subTest(short=short):
                # One reader can miss the end of a unit near a printed bracket.
                row = grade(required, ["36千克", short, "36千克"])
                self.assertEqual((row["verdict"], row["literal"]), ("correct", "36千克"))
                self.assertEqual(row["readings"][1]["literal"], short)
                # Never append the unit when the students' observed answer lacks it.
                row = grade(required, [short] * 3)
                self.assertEqual((row["verdict"], row["literal"]), ("incorrect", short))
                row = grade(required, [short, short, "36千克"])
                self.assertTrue(row["review_required"])
        mixed = choice("36", "36千克")
        self.assertEqual(grade(mixed, ["36"] * 3)["verdict"], "correct")
        wrong = grade(required, ["31千克", "31千克", "31"], ["31千克"] * 2)
        self.assertEqual(wrong["verdict"], "incorrect")

    def test_unchanged_pair_cannot_resolve_competing_digit(self):
        for expected in (62, 82):
            rule = {"kind": "integer", "expected": expected}
            page = ["62", "62", "82"]
            held = grade(rule, page, ["62", "62"])
            self.assertEqual(held["reason"], "handwriting_conflict")
            self.assertEqual(held["status"], "unclear")
            self.assertTrue(held["review_required"])
            revised = grade(rule, ["62", "82", "62"], ["62", "62"])
            self.assertEqual(revised["verdict"], "correct" if expected == 62 else "incorrect")
        self.assertEqual(grade({"kind": "integer", "expected": 4}, ["7", "7", "4"],
                               ["7", "7"])["reason"], "handwriting_conflict")

    def test_multi_digit_measurements_and_plain_arithmetic_stay_separate(self):
        rule = {"kind": "integer", "expected": 128}
        page = ["128", "123", "128"]
        for label in ("树高（ ）厘米", "长 (  ) mm", "两地相距（ ）千米"):
            self.assertEqual(grade(rule, page, label=label)["reason"], "handwriting_conflict")
        for label in ("1 米＋28 厘米＝（ ）厘米", "1280 mm = ( ) cm", "总数（ ）"):
            self.assertEqual(grade(rule, page, label=label)["verdict"], "correct")
        self.assertEqual(grade(rule, ["128", None, "128"], label="长度（ ）米")["verdict"], "correct")

    def test_guards_do_not_override_corrections_duplicates_or_blanks(self):
        rule = choice("米")
        corrected = {"status": "written", "literal": "米", "correction": "厘米"}
        self.assertEqual(grade(rule, ["m", corrected, "m"])["reason"], "correction")

    def test_redundant_matching_length_unit_on_integer_slot_normalizes_safely(self):
        rule = {"kind": "integer", "expected": 3}
        label = "三角形第一条边长（ ）厘米"
        # Matching unit repeated by student (cm / 厘米) normalizes to bare integer
        self.assertEqual(grade(rule, ["3", "3cm", "3"], label=label)["verdict"], "correct")
        self.assertEqual(grade(rule, ["3", "3厘米", "3"], label=label)["verdict"], "correct")
        self.assertEqual(grade(rule, ["3厘米", "3cm", "3厘米"], label=label)["verdict"], "correct")
        # Mismatched unit, partial unit, or competing digits must still be held for review
        self.assertEqual(grade(rule, ["3", "3米", "3"], label=label)["reason"], "dimension_conflict")
        self.assertEqual(grade(rule, ["3", "3厘", "3"], label=label)["reason"], "dimension_conflict")
        self.assertEqual(grade(rule, ["30", "3cm", "30"], label=label)["verdict"], "uncertain")
        self.assertTrue(grade(rule, ["30", "3cm", "30"], label=label)["review_required"])
        self.assertEqual(grade(rule, ["3", "", "3"], label=label)["reason"], "dimension_conflict")
        self.assertEqual(grade(rule, ["3米", "3米", "3米"], label=label)["reason"], "unparsed_integer:3米")
        self.assertEqual(grade(rule, ["m", "米", "m"], readers="aba")["reason"], "duplicate_reader")
        self.assertTrue(grade(rule, ["", "", ""])["required_blank"])

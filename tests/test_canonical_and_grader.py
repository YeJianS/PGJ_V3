"""Unit tests for canonical normalization, deterministic grading, and benchmark metrics."""

from __future__ import annotations

import unittest

from pgj.answer_key import (
    SCHEMA_VERSION,
    build_transcription_checklist,
    disambiguate_single_slot_labels,
    validate_answer_key,
)
from pgj.canonical import (
    matches_choice_symbol,
    matches_with_pinyin,
    normalize_text,
    parse_chinese_integer,
    parse_integer_answer,
)
from pgj.evaluator import evaluate_field, summarize_metrics
from pgj.grader import grade_deterministic


class CanonicalAndGraderTests(unittest.TestCase):
    def test_normalize_text_math_and_fullwidth(self) -> None:
        self.assertEqual(normalize_text("２×９＝１８"), "2×9=18")
        self.assertEqual(normalize_text("$16 \\div 3 = 6$"), "16÷3=6")
        self.assertEqual(normalize_text("48−18=30元"), "48-18=30元")
        self.assertEqual(normalize_text("3x8=24"), "3×8=24")

    def test_chinese_integers(self) -> None:
        self.assertEqual(parse_chinese_integer("零"), 0)
        self.assertEqual(parse_chinese_integer("八"), 8)
        self.assertEqual(parse_chinese_integer("十"), 10)
        self.assertEqual(parse_chinese_integer("十八"), 18)
        self.assertEqual(parse_chinese_integer("二十七"), 27)
        self.assertEqual(parse_chinese_integer("八十一"), 81)
        self.assertIsNone(parse_chinese_integer("不知道"))

    def test_parse_integer_answer(self) -> None:
        self.assertEqual(parse_integer_answer("written", "91").value, 91)
        self.assertEqual(parse_integer_answer("written", "=16").value, 16)
        self.assertEqual(parse_integer_answer("written", "4×8=32").value, 32)
        # Grade-3 numeric coding answers (8-digit and 18-digit codes)
        self.assertEqual(parse_integer_answer("written", "19943080").value, 19943080)
        self.assertEqual(parse_integer_answer("written", "350500196412126092").value, 350500196412126092)
        # Invalid calculation must NOT be projected as an integer
        self.assertEqual(parse_integer_answer("written", "3×9=39").state, "unparsed")
        self.assertEqual(parse_integer_answer("unclear", "8?").state, "unclear")
        self.assertEqual(parse_integer_answer("blank", "").state, "blank")

    def test_grade_deterministic_regression_cases(self) -> None:
        answer_key = {
            "rules": [
                {"rule_id": "r1", "kind": "integer", "field_ids": ["q2-f6"], "expected": 81},
                {"rule_id": "r2", "kind": "integer", "field_ids": ["q2-f7"], "expected": 27},
                {"rule_id": "r3", "kind": "integer", "field_ids": ["q1-f9"], "expected": 16},
                {"rule_id": "r4", "kind": "choice", "field_ids": ["q1-f1"], "accepted": ["二十七"], "known": ["二十七"]},
            ]
        }
        transcriptions = {
            "q2-f6": {"status": "written", "literal": "91"},
            "q2-f7": {"status": "written", "literal": "25"},
            "q1-f9": {"status": "written", "literal": "16"},
            "q1-f1": {"status": "written", "literal": "二十七"},
        }
        judgments, pending = grade_deterministic(answer_key, transcriptions)
        self.assertEqual(pending, [])
        self.assertEqual(judgments["q2-f6"].verdict, "incorrect")
        self.assertEqual(judgments["q2-f7"].verdict, "incorrect")
        self.assertEqual(judgments["q1-f9"].verdict, "correct")
        self.assertEqual(judgments["q1-f1"].verdict, "correct")

    def test_grade_deterministic_integer_range(self) -> None:
        answer_key = {
            "rules": [
                {"rule_id": "r1", "kind": "integer", "field_ids": ["q1_f1"], "expected_min": 15, "expected_max": 20},
                {"rule_id": "r2", "kind": "integer", "field_ids": ["q1_f2"], "expected_min": 15, "expected_max": 20},
                {"rule_id": "r3", "kind": "integer", "field_ids": ["q1_f3"], "expected_min": 15, "expected_max": 20},
                {"rule_id": "r4", "kind": "integer", "field_ids": ["q1_f4"], "expected_min": 15, "expected_max": 20},
            ]
        }
        transcriptions = {
            "q1_f1": {"status": "written", "literal": "15"},
            "q1_f2": {"status": "written", "literal": "20"},
            "q1_f3": {"status": "written", "literal": "14"},
            "q1_f4": {"status": "written", "literal": "21"},
        }
        judgments, pending = grade_deterministic(answer_key, transcriptions)
        self.assertEqual(pending, [])
        self.assertEqual(judgments["q1_f1"].verdict, "correct")
        self.assertEqual(judgments["q1_f2"].verdict, "correct")
        self.assertEqual(judgments["q1_f3"].verdict, "incorrect")
        self.assertEqual(judgments["q1_f4"].verdict, "incorrect")

    def test_evaluator_metrics_and_guards(self) -> None:
        rows = [
            evaluate_field(
                case="P45-R03",
                page=45,
                field_id="q2-f6",
                gold={"status": "written", "verdict": "incorrect", "literal": "91", "exact_literal": True},
                pred_transcription={"status": "written", "literal": "91"},
                pred_verdict="incorrect",
                guard=["uncertain", "incorrect"],
                baseline_verdict="incorrect",
            ),
            evaluate_field(
                case="P45-R03",
                page=45,
                field_id="q2-f7",
                gold={"status": "written", "verdict": "incorrect", "literal": "25", "exact_literal": True},
                pred_transcription={"status": "written", "literal": "27"},
                pred_verdict="correct",
                guard=["uncertain", "incorrect"],
                baseline_verdict="incorrect",
            ),
        ]
        summary = summarize_metrics(rows)
        self.assertEqual(summary["decision_rate"]["numerator"], 2)
        self.assertEqual(summary["decision_rate"]["denominator"], 2)
        self.assertEqual(summary["confirmed_error_rate"]["numerator"], 1)
        self.assertEqual(summary["guards_failed"], ["P45-R03:q2-f7"])

    def test_pinyin_choice_matching_and_skip_rules(self) -> None:
        # Positive pinyin & stray parenthesis cases from real Grade-2 homework
        self.assertTrue(matches_with_pinyin("shun时针", "顺时针"))
        self.assertTrue(matches_with_pinyin("kē jì chéng", "科技城"))
        self.assertTrue(matches_with_pinyin("图书guǎn", "图书馆"))
        self.assertTrue(matches_with_pinyin("(科技)城", "科技城"))
        self.assertTrue(matches_with_pinyin("lǜ色", "绿色"))
        self.assertTrue(matches_with_pinyin("lv色", "绿色"))
        # Negative safety cases: wrong Hanzi or wrong choice MUST stay rejected
        self.assertFalse(matches_with_pinyin("瞬时针", "顺时针"))
        self.assertFalse(matches_with_pinyin("少馆", "少年宫"))
        self.assertFalse(matches_with_pinyin("逆时针", "顺时针"))
        self.assertFalse(matches_with_pinyin("A", "D"))
        self.assertFalse(matches_with_pinyin("东", "西"))

        ak = {
            "schema": SCHEMA_VERSION,
            "page": 14,
            "status": "teacher_approved",
            "questions": [
                {
                    "question_id": "q11",
                    "title": "填空",
                    "fields": [
                        {"field_id": "q11_f1", "prompt_label": "科技城", "slot_kind": "choice"},
                        {"field_id": "q11_f2", "prompt_label": "图书馆", "slot_kind": "choice"},
                        {"field_id": "q11_f3", "prompt_label": "少年宫", "slot_kind": "choice"},
                    ],
                },
                {
                    "question_id": "q12",
                    "title": "画图",
                    "fields": [
                        {"field_id": "q12_f1", "prompt_label": "标出⊙", "slot_kind": "skip"},
                    ],
                },
            ],
            "rules": [
                {"rule_id": "r1", "field_ids": ["q11_f1"], "kind": "choice", "accepted": ["科技城"]},
                {"rule_id": "r2", "field_ids": ["q11_f2"], "kind": "choice", "accepted": ["图书馆"]},
                {"rule_id": "r3", "field_ids": ["q11_f3"], "kind": "choice", "accepted": ["少年宫"]},
                {"rule_id": "r4", "field_ids": ["q12_f1"], "kind": "skip", "basis": "作图题暂不批改"},
            ],
        }
        self.assertEqual(validate_answer_key(ak), [])
        checklist = build_transcription_checklist(ak)
        self.assertIn("q11_f1", checklist)
        self.assertNotIn("q12_f1", checklist)

        judgments, pending = grade_deterministic(
            ak,
            {
                "q11_f1": {"status": "written", "literal": "kē jì chéng"},
                "q11_f2": {"status": "written", "literal": "图书guǎn"},
                "q11_f3": {"status": "written", "literal": "少馆"},
            },
        )
        self.assertEqual(pending, [])
        self.assertEqual(judgments["q11_f1"].verdict, "correct")
        self.assertEqual(judgments["q11_f2"].verdict, "correct")
        self.assertEqual(judgments["q11_f3"].verdict, "incorrect")
        self.assertNotIn("q12_f1", judgments)

    def test_choice_symbol_normalization_for_judgement_questions(self) -> None:
        self.assertTrue(matches_choice_symbol("X", {"×", "✗"}))
        self.assertTrue(matches_choice_symbol("x", {"×"}))
        self.assertTrue(matches_choice_symbol("✘", {"×", "✗"}))
        self.assertTrue(matches_choice_symbol("✔", {"√", "✓"}))
        # Safety: must not leak across tick/cross or affect letter choices
        self.assertFalse(matches_choice_symbol("X", {"√", "✓"}))
        self.assertFalse(matches_choice_symbol("√", {"×", "✗"}))
        self.assertFalse(matches_choice_symbol("X", {"A", "C"}))

        ak = {
            "rules": [
                {"rule_id": "r1", "kind": "choice", "field_ids": ["q1_f1"], "accepted": ["×", "✗"]},
                {"rule_id": "r2", "kind": "choice", "field_ids": ["q1_f2"], "accepted": ["×", "✗"]},
                {"rule_id": "r3", "kind": "choice", "field_ids": ["q1_f3"], "accepted": ["√", "✓"]},
                {"rule_id": "r4", "kind": "choice", "field_ids": ["q1_f4"], "accepted": ["A"]},
            ]
        }
        judgments, pending = grade_deterministic(
            ak,
            {
                "q1_f1": {"status": "written", "literal": "X"},
                "q1_f2": {"status": "written", "literal": "√"},
                "q1_f3": {"status": "written", "literal": "✔"},
                "q1_f4": {"status": "written", "literal": "X"},
            },
        )
        self.assertEqual(pending, [])
        self.assertEqual(judgments["q1_f1"].verdict, "correct")
        self.assertEqual(judgments["q1_f1"].reason, "choice_symbol_match")
        self.assertEqual(judgments["q1_f2"].verdict, "incorrect")
        self.assertEqual(judgments["q1_f3"].verdict, "correct")
        self.assertEqual(judgments["q1_f4"].verdict, "incorrect")

    def test_open_question_ordered_factors_inferred_from_basis(self) -> None:
        ak = {
            "page": 50,
            "rules": [
                {
                    "rule_id": "r14",
                    "kind": "open_question",
                    "field_ids": ["q3_2_f1"],
                    "requires_solution": True,
                    "basis": "碰碰车每次9元、2次，按每份数在前9×2=18元。",
                },
                {
                    "rule_id": "r15",
                    "kind": "open_question",
                    "field_ids": ["q3_3_f1"],
                    "requires_solution": True,
                    "ordered_factors": False,
                    "basis": "按每份数在前9×2=18元（已显式关闭顺序要求）。",
                },
            ],
        }
        _, pending = grade_deterministic(
            ak,
            {
                "q3_2_f1": {"status": "written", "literal": "2×9=18"},
                "q3_3_f1": {"status": "written", "literal": "2×9=18"},
            },
        )
        by_rid = {p["rule_id"]: p for p in pending}
        self.assertTrue(by_rid["r14"]["ordered_factors"])
        self.assertFalse(by_rid["r15"]["ordered_factors"])

    def test_multi_blank_prompt_label_validation_and_disambiguation(self) -> None:
        ak = {
            "schema": SCHEMA_VERSION,
            "page": 14,
            "status": "draft",
            "questions": [
                {
                    "question_id": "q11",
                    "title": "11. 根据右图填空。",
                    "fields": [
                        {
                            "field_id": "q11_f6",
                            "prompt_label": "⑤科技城的（ ）面有学校",
                            "display_template": "⑤科技城的({{slot}})面有学校和",
                            "slot_kind": "choice",
                        },
                        {
                            "field_id": "q11_f7",
                            "prompt_label": "⑤科技城的（ ）面有学校和（ ）",
                            "display_template": "{{slot}}。",
                            "slot_kind": "choice",
                        },
                    ],
                }
            ],
            "rules": [
                {"rule_id": "r8", "field_ids": ["q11_f6"], "kind": "choice", "accepted": ["西"]},
                {"rule_id": "r9", "field_ids": ["q11_f7"], "kind": "choice", "accepted": ["图书馆"]},
            ],
        }
        errs = validate_answer_key(ak)
        self.assertTrue(any("q11_f7" in e and "multiple empty blanks" in e for e in errs))

        # Non-mutating checklist generation already disambiguates legacy stored keys
        checklist = build_transcription_checklist(ak)
        self.assertIn("q11_f7（口诀/文字空）：⑤科技城的___面有学校和（ ）", checklist)
        self.assertEqual(ak["questions"][0]["fields"][1]["prompt_label"], "⑤科技城的（ ）面有学校和（ ）")

        # Explicit disambiguation fixes the key in-place so validation passes
        changed = disambiguate_single_slot_labels(ak)
        self.assertEqual(changed, 1)
        self.assertEqual(ak["questions"][0]["fields"][1]["prompt_label"], "⑤科技城的___面有学校和（ ）")
        self.assertEqual(validate_answer_key(ak), [])

    def test_integer_with_unit_and_compound_unit_conversion(self) -> None:
        from pgj.answer_key import format_integer_expected

        ak = {
            "schema": SCHEMA_VERSION,
            "page": 38,
            "status": "teacher_approved",
            "questions": [
                {
                    "question_id": "q4",
                    "title": "4. 测量吉他",
                    "fields": [
                        {
                            "field_id": "q4_f1",
                            "prompt_label": "吉他的长约（ ）",
                            "display_template": "吉他的长约({{slot}})",
                            "slot_kind": "integer",
                        },
                        {
                            "field_id": "q4_f2",
                            "prompt_label": "估算宽约（ ）",
                            "display_template": "估算宽约({{slot}})",
                            "slot_kind": "integer",
                        },
                        {
                            "field_id": "q4_f3",
                            "prompt_label": "共（ ）个",
                            "display_template": "共({{slot}})",
                            "slot_kind": "integer",
                        },
                    ],
                }
            ],
            "rules": [
                {"rule_id": "r1", "field_ids": ["q4_f1"], "kind": "integer", "expected": 120, "unit": "厘米"},
                {
                    "rule_id": "r2",
                    "field_ids": ["q4_f2"],
                    "kind": "integer",
                    "expected_min": 55,
                    "expected_max": 65,
                    "unit": "cm",
                },
                {"rule_id": "r3", "field_ids": ["q4_f3"], "kind": "integer", "expected": 6, "unit": "个"},
            ],
        }
        self.assertEqual(validate_answer_key(ak), [])
        self.assertEqual(format_integer_expected(ak["rules"][0]), "120厘米")
        self.assertEqual(format_integer_expected(ak["rules"][1]), "55-65cm")
        checklist = build_transcription_checklist(ak)
        self.assertIn("数值+单位空，请连同手写单位原样抄录", checklist)

        # Invalid unit containing digits should fail validation
        bad_ak = {
            **ak,
            "rules": [
                {"rule_id": "r1", "field_ids": ["q4_f1"], "kind": "integer", "expected": 120, "unit": "12cm"},
                ak["rules"][1],
                ak["rules"][2],
            ],
        }
        self.assertTrue(any("unit must be" in e for e in validate_answer_key(bad_ak)))

        # Equivalent unit spellings and compound unit conversions -> correct
        for literal in (
            "120厘米",
            "120cm",
            "120 CM",
            "120 Cm",
            "120limi",
            "120(厘米)",
            "=120cm",
            "1米20厘米",
            "1m20cm",
            "1米20cm",
            "1mi20limi",
            "1.2米",
            "1米2分米",
            "12分米",
            "1200毫米",
            "6×20=120厘米",
        ):
            with self.subTest(correct_literal=literal):
                judgments, _ = grade_deterministic(
                    {"rules": [ak["rules"][0]]},
                    {"q4_f1": {"status": "written", "literal": literal}},
                )
                self.assertEqual(judgments["q4_f1"].verdict, "correct")

        # Missing unit, wrong unit, or wrong value -> incorrect
        for literal, expected_prefix in (
            ("120", "missing_unit"),
            ("一百二十", "missing_unit"),
            ("120米", "expected_120厘米_got_"),
            ("120克", "wrong_unit"),
            ("120个", "wrong_unit"),
            ("100厘米", "expected_120厘米_got_"),
            ("1米10厘米", "expected_120厘米_got_"),
        ):
            with self.subTest(incorrect_literal=literal):
                judgments, _ = grade_deterministic(
                    {"rules": [ak["rules"][0]]},
                    {"q4_f1": {"status": "written", "literal": literal}},
                )
                self.assertEqual(judgments["q4_f1"].verdict, "incorrect")
                self.assertTrue(judgments["q4_f1"].reason.startswith(expected_prefix), judgments["q4_f1"].reason)

        # Malformed compound order -> uncertain (safe teacher review)
        for literal in ("20厘米1米", "10厘米20厘米", "6×20=100厘米"):
            with self.subTest(uncertain_literal=literal):
                judgments, _ = grade_deterministic(
                    {"rules": [ak["rules"][0]]},
                    {"q4_f1": {"status": "written", "literal": literal}},
                )
                self.assertEqual(judgments["q4_f1"].verdict, "uncertain")

        # Range + unit
        j_range, _ = grade_deterministic(
            {"rules": [ak["rules"][1]]},
            {"q4_f2": {"status": "written", "literal": "6分米"}},
        )
        self.assertEqual(j_range["q4_f2"].verdict, "correct")
        j_range_miss, _ = grade_deterministic(
            {"rules": [ak["rules"][1]]},
            {"q4_f2": {"status": "written", "literal": "60"}},
        )
        self.assertEqual(j_range_miss["q4_f2"].verdict, "incorrect")

        # Custom unit (non-standard dimension)
        j_custom_ok, _ = grade_deterministic(
            {"rules": [ak["rules"][2]]},
            {"q4_f3": {"status": "written", "literal": "6ge"}},
        )
        self.assertEqual(j_custom_ok["q4_f3"].verdict, "correct")
        j_custom_miss, _ = grade_deterministic(
            {"rules": [ak["rules"][2]]},
            {"q4_f3": {"status": "written", "literal": "6"}},
        )
        self.assertEqual(j_custom_miss["q4_f3"].verdict, "incorrect")

    def test_choice_unit_equivalence_without_affecting_ordinary_choices(self) -> None:
        rules = {
            "rules": [
                {"rule_id": "r1", "field_ids": ["f_cm"], "kind": "choice", "accepted": ["厘米"]},
                {"rule_id": "r2", "field_ids": ["f_m"], "kind": "choice", "accepted": ["米"]},
                {"rule_id": "r3", "field_ids": ["f_letter"], "kind": "choice", "accepted": ["A"]},
            ]
        }
        # Standard unit choice accepts Chinese, English abbreviation (case-insensitive), and pinyin
        for lit in ("厘米", "cm", "CM", "Cm", "limi"):
            j, _ = grade_deterministic(rules, {"f_cm": {"status": "written", "literal": lit}})
            self.assertEqual(j["f_cm"].verdict, "correct", lit)
        for lit in ("米", "m", "M", "mi"):
            j, _ = grade_deterministic(rules, {"f_m": {"status": "written", "literal": lit}})
            self.assertEqual(j["f_m"].verdict, "correct", lit)

        # Wrong unit is still rejected
        j_wrong, _ = grade_deterministic(rules, {"f_cm": {"status": "written", "literal": "m"}})
        self.assertEqual(j_wrong["f_cm"].verdict, "incorrect")
        j_wrong2, _ = grade_deterministic(rules, {"f_m": {"status": "written", "literal": "cm"}})
        self.assertEqual(j_wrong2["f_m"].verdict, "incorrect")

        # Ordinary letter choices remain strict
        j_let, _ = grade_deterministic(rules, {"f_letter": {"status": "written", "literal": "m"}})
        self.assertEqual(j_let["f_letter"].verdict, "incorrect")


if __name__ == "__main__":
    unittest.main()

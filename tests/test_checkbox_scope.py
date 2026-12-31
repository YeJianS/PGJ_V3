"""Synthetic rows, in-memory readers and frozen legacy evidence only."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from test_objective import Reader, Readers, jpeg, make_key

from pgj.answer_scope import checkbox_stems, not_required_fields
from pgj.collector_feedback import device_summary, student_verdicts
from pgj.objective import objective_ids, objective_key, page_prompt
from pgj.report_bank import page_items, report_catalog
from pgj.service import _sha256_json, build_exception_list

if Readers:
    from pgj.objective_service import (
        correct_checkbox_scope,
        grade_objective_submission,
        replay_objective_records,
        request_photo_review,
    )


def sheet(values=("25", "250"), *, choice=False):
    label = "一支铅笔长约（ ）毫米"
    suffix = "。 " + " ".join(v + "□" for v in values)
    number = {"kind": "choice", "accepted": ["250"]} if choice else {"kind": "integer", "expected": 250}
    key = make_key(
        {**number, "label": label},
        *({"kind": "choice", "label": label + "，选项" + v, "accepted": ["√", "✓"] if v == "250" else []}
          for v in values),
    )
    q = key["questions"][0]
    q["title"] = "7. 选择合适的答案，在对应的□里画“√”。"
    for field in q["fields"]:
        field["question_text"] = "（2）" + label + suffix
    q["fields"][0]["display_template"] = label.replace(" ", "{{slot}}") + suffix
    for field, value in zip(q["fields"][1:], values, strict=True):
        field["display_template"] = value + "{{slot}}"
    return key


class CheckboxScopeTests(unittest.TestCase):
    def test_editable_rules_cannot_exempt_real_answers_or_omissions(self):
        key = make_key({"kind": "integer", "expected": 3, "checkbox_stem": True},
                       {"kind": "skip", "printed_example": True, "checkbox_stem": True})
        projected = objective_key(key)
        self.assertEqual(not_required_fields(projected), [])
        self.assertEqual(objective_ids(projected), ["a1"])

    def test_multiple_choices_and_integer_or_choice_placeholder(self):
        for choice in (True, False):
            key = sheet(("25", "250", "2"), choice=choice)
            original = deepcopy(key)
            projected = objective_key(key)
            self.assertEqual(key, original)
            self.assertEqual(checkbox_stems(key), {"a1": ["a2", "a3", "a4"]})
            self.assertEqual(objective_ids(projected), ["a2", "a3", "a4"])
            prompt = page_prompt(projected)
            self.assertNotIn("a1", prompt)
            self.assertEqual(prompt.count("只抄手写标记"), 3)
            self.assertEqual(projected["rules"][1:], key["rules"][1:])
            bank = page_items(key, "practice", report_catalog("curriculum-g2a.json"), _sha256_json(key))
            self.assertEqual([f for item in bank for f in item["field_ids"]], ["a2", "a3", "a4"])

    def test_rejects_ambiguous_rows_explicit_instructions_and_incomplete_keys(self):
        for name, edit in {
            "draft": lambda k, q, f, r: k.update(status="draft"),
            "fill and tick": lambda k, q, f, r: q.update(title="先填数，再在对应的□里画√。"),
            "fill in stem": lambda k, q, f, r: q.update(stem="先在括号里填一填。"),
            "tick in parentheses": lambda k, q, f, r: q.update(title="在括号里打√。"),
            "reviewed direction": lambda k, q, f, r: r[0].update(basis="括号内必填数字"),
            "separate score": lambda k, q, f, r: r[0].update(basis="括号内单独计分"),
            "additional action": lambda k, q, f, r: r[2].update(basis="括号与勾选均需作答"),
            "unit": lambda k, q, f, r: r[0].update(unit="毫米"),
            "range": lambda k, q, f, r: r[0].update(expected_min=100, expected_max=250),
            "wrong number": lambda k, q, f, r: r[0].update(expected=25),
            "skip": lambda k, q, f, r: r[1].update(kind="skip"),
            "required cross": lambda k, q, f, r: r[1].update(accepted=["×"]),
            "two ticks": lambda k, q, f, r: r[1].update(accepted=["√"]),
            "no ticks": lambda k, q, f, r: r[2].update(accepted=[]),
            "missing box": lambda k, q, f, r: (r.pop(), f.pop()),
            "different row": lambda k, q, f, r: f[2].update(question_text=f[2]["question_text"].replace("（2）", "（1）")),
            "template": lambda k, q, f, r: f[1].update(display_template="250{{slot}}"),
            "label": lambda k, q, f, r: f[1].update(prompt_label=f[2]["prompt_label"]),
            "explicit mode": lambda k, q, f, r: f[0].update(response_mode="objective"),
            "ungraded": lambda k, q, f, r: f[1].update(response_mode="drawing"),
            "linked": lambda k, q, f, r: k.update(answer_groups=[["a1", "a2"]]),
            "duplicate": lambda k, q, f, r: r.append(r[-1]),
        }.items():
            with self.subTest(name):
                key = sheet()
                q = key["questions"][0]
                edit(key, q, q["fields"], key["rules"])
                self.assertFalse(checkbox_stems(key))
                self.assertIn("a1", objective_ids(objective_key(key)))


@unittest.skipUnless(Readers, "Requires capture dependencies")
class CheckboxRunTests(unittest.TestCase):
    def grade(self, key, left="", right="√", *, legacy=False):
        readers = Readers(*(Reader(str(i), {"a1": "", "a2": left, "a3": right}) for i in range(3)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.jpg"
            path.write_bytes(jpeg())
            if legacy:
                with patch("pgj.objective_service.objective_key", return_value=objective_key(key, checkbox_scope=False)):
                    run = grade_objective_submission(readers, submission_id="old", image_path=path, answer_key=key)
                run["frozen_inputs"]["policy_version"] = "objective-consensus-v12"
            else:
                run = grade_objective_submission(readers, submission_id="new", image_path=path, answer_key=key)
        self.assertEqual(replay_objective_records(run, key), run["records"])
        return run

    def test_only_the_boxes_count_and_wrong_or_missing_marks_survive(self):
        key = sheet()
        for left, right, expected in [
            ("", "√", "全对"), ("", "", "待定"), ("√", "", "错1题"), ("√", "√", "错1题"),
            ("", {"literal": "", "status": "unclear"}, "待定"),
        ]:
            with self.subTest(left=left, right=right):
                run = self.grade(key, left, right)
                self.assertEqual(run["not_required_fields"], ["a1"])
                self.assertEqual(run["excluded_fields"], [])
                for call in run["calls"]["objective"]:
                    self.assertNotIn("a1", call["field_ids"])
                self.assertEqual(set(run["records"]), {"a2", "a3"})
                self.assertEqual(device_summary(run, key["questions"], student_verdicts(run, {}))["grade"], expected)
                self.assertEqual(build_exception_list([run])["teacher_burden_metrics"]["total_fields"], 2)
                old = self.grade(key, left, right, legacy=True)
                self.assertEqual(old["records"]["a1"]["reason"], "required_blank")
                before = deepcopy(old)
                corrected = correct_checkbox_scope(old, key)
                self.assertEqual(old, before)
                self.assertEqual(corrected["checkbox_correction"]["previous_digest"], _sha256_json(old))
                self.assertEqual(corrected["checkbox_correction"]["removed_records"], {"a1": old["records"]["a1"]})
                for attr in ("calls", "frozen_inputs", "totals", "display_questions", "created_at", "excluded_fields"):
                    self.assertEqual(corrected[attr], old[attr])
                self.assertEqual(corrected["records"], {f: old["records"][f] for f in ("a2", "a3")})
                self.assertEqual(replay_objective_records(corrected, key), corrected["records"])
                self.assertEqual(device_summary(corrected, key["questions"], student_verdicts(corrected, {}))["grade"], expected)

    def test_frozen_corrections_cannot_hide_review_or_another_field(self):
        key = sheet()
        old = self.grade(key, legacy=True)
        with self.assertRaises(ValueError):
            correct_checkbox_scope(request_photo_review(old, {"a1": "photo_blank"}), key)
        with self.assertRaises(ValueError):
            correct_checkbox_scope(old, {**key, "page": 234})
        changed = correct_checkbox_scope(old, key)
        with self.assertRaises(ValueError):
            correct_checkbox_scope(changed, key)
        for edit in (
            lambda r: r["not_required_fields"].append("a2"),
            lambda r: r["not_required_fields"].append("a1"),
            lambda r: r["checkbox_correction"].pop("previous_digest"),
            lambda r: r["checkbox_correction"]["removed_records"]["a1"].update(evidence_box=[0, 0, 1, 1]),
            lambda r: r["checkbox_correction"]["removed_records"].update(a2=r["records"].pop("a2")),
            lambda r: r["checkbox_correction"]["removed_records"]["a1"].update(verdict="correct"),
            lambda r: r["calls"]["objective"][0]["field_ids"].append("unknown"),
            lambda r: r["excluded_fields"].append("a1"),
            lambda r: r["excluded_fields"].append("a2"),
        ):
            bad = deepcopy(changed)
            edit(bad)
            with self.assertRaises(ValueError):
                replay_objective_records(bad, key)

    def test_disputed_mark_and_ungraded_question_remain_visible(self):
        key = sheet()
        key["questions"].append({"question_id": "q8", "title": "8. 画一画",
                                 "fields": [{"field_id": "other", "prompt_label": "画一画"}]})
        key["rules"].append({"rule_id": "other", "field_ids": ["other"], "kind": "skip"})
        readers = Readers(*(Reader(str(i), {"a2": "", "a3": mark}) for i, mark in enumerate(["√", "×", "√"])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.jpg"
            path.write_bytes(jpeg())
            run = grade_objective_submission(readers, submission_id="mixed", image_path=path, answer_key=key)
        self.assertEqual(replay_objective_records(run, key), run["records"])
        self.assertEqual(run["records"]["a3"]["verdict"], "uncertain")
        self.assertEqual(run["excluded_fields"], ["other"])
        summary = device_summary(run, key["questions"], student_verdicts(run, {}))
        self.assertEqual(summary["grade"], "待定")
        self.assertEqual(summary["omission"]["note"], "第8题未批")

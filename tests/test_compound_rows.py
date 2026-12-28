"""Synthetic diagrams with independent row counts and two handwritten operators."""

import unittest
from copy import deepcopy

from pgj.compound_rows import judge, project_compound, tokens
from pgj.objective import objective_ids, objective_key, page_prompt
from pgj.written_equations import (
    equation_rules,
    expand_call,
    grade_rows,
    written_prompt,
)


def diagram(index=0):
    owners = ["甲组", "乙组"]
    boxes = "□○□○□＝□（朵）"
    fields = []
    for i, who in enumerate(owners):
        for j, (pos, role) in enumerate(zip((0, 1, 2, 3, 4, 6),
                                            ("第一个□", "第一个○", "第二个□", "第二个○", "第三个□", "得数□"))):
            fields.append({
                "field_id": f"group{i}_{j}",
                "slot_kind": "choice" if pos in (1, 3) else "integer",
                "display_template": boxes[:pos] + "{{slot}}" + boxes[pos + 1:],
                "question_text": f"{who}得到了多少朵红花？",
                "prompt_label": who + ("得到红花列式：" if not j else "列式") + boxes + " " + role,
            })
    question = {
        "title": "7. 下图是甲组和乙组这周得到红花的情况。算一算，他们分别得到了多少朵红花？",
        "layout_cols": 2, "fields": fields,
    }
    data = ("三行红花数为6、6、1，共13。接受6×2+1=13", "五行红花数7、7、7、6、6，共33。接受7×5−2=33")
    rule = {
        "rule_id": f"rule{index}", "kind": "open_question", "requires_solution": True,
        "field_ids": [f["field_id"] for f in fields[6*index:6*index+6]], "ordered_factors": False,
        "basis": f"图中{owners[index]}{data[index]}或其他正确对应图意的算式。",
    }
    return rule, question


class CompoundRowTests(unittest.TestCase):
    def test_two_independent_diagrams_keep_their_positions_and_ids(self):
        for i, formula in enumerate(["6×2+1=13", "7×5-2=33"]):
            r, q = diagram(i)
            before = deepcopy((r, q))
            actual = project_compound(r, q)
            self.assertEqual((r, q), before)
            self.assertEqual(actual["kind"], "written_equation")
            self.assertEqual(actual["field_ids"], r["field_ids"])
            self.assertEqual(actual["position_hint"], f"从上到下第1行，从左到右第{i+1}列")
            self.assertEqual(actual["printed_unit"], "朵")
            self.assertEqual(actual["result_unit"], "")
            self.assertEqual(actual["equation_examples"], [formula])
            self.assertEqual(judge(actual, formula), [("correct", "equation_match")] * 6)
        r, q = diagram(1)
        q.update(layout_cols=1, title="看图列式计算。")
        self.assertEqual(project_compound(r, q)["position_hint"], "从上到下第2行，从左到右第1列")

    def test_reference_must_be_explicit_true_and_explained_by_counts(self):
        r, q = diagram()
        for old, new in [
            ("三行", "四行"), ("红花数", "纸花数"), ("三行", "三三行"), ("6、6、1", "6、5、1"),
            ("6、6、1", "3、5、5"), ("共13", "共12"), ("甲组", "乙组"),
            ("6×2+1=13", "6×2+1=14"), ("6×2+1=13", "9+3+1=13"),
            ("6×2+1=13", "6×2+1=1 3"), ("接受", "拒绝"), ("6×2+1=13", "6×2+1=13或8+2+3=13"),
            ("6×2+1=13", "6×2+1"), ("算式。", "算式。须写计算过程。"),
        ]:
            with self.subTest(change=new):
                self.assertIsNone(project_compound({**r, "basis": " " + r["basis"].replace(old, new)}, q))
        for altered in [{"kind": "skip"}, {"ordered_factors": "false"}, {"requires_solution": False},
                        {"basis": None}, {"field_ids": r["field_ids"][::-1]}, {"field_ids": ["missing"] * 6}]:
            self.assertIsNone(project_compound({**r, **altered}, q))

    def test_one_wrong_label_slot_or_subject_is_not_repaired(self):
        r, q = diagram()
        for key, value in [
            ("display_template", q["fields"][0]["display_template"]),
            ("prompt_label", q["fields"][3]["prompt_label"]),
            ("question_text", q["fields"][7]["question_text"]),
            ("prompt_label", "必须写减法"), ("response_mode", "drawing"),
            ("slot_kind", "integer"), ("field_id", "unexpected"), ("question_text", None),
        ]:
            altered = deepcopy(q)
            altered["fields"][1][key] = value
            with self.subTest(field=key):
                self.assertIsNone(project_compound(r, altered))
        for change in [
            {"fields": q["fields"][6:] + q["fields"][:6]}, {"fields": q["fields"][:-1]},
            {"layout_cols": True}, {"layout_cols": 3}, {"title": "看图列式并标出多出的部分。"},
            {"stem": "写出两种不同的方法"}, {"response_mode": "drawing"},
        ]:
            self.assertIsNone(project_compound(r, {**q, **change}))

    def test_only_geometrically_justified_alternatives(self):
        for i, values in [
            (0, ["2×6+1=13", "1+6×2=13", "6×3-5=13", "6+1+6=13"]),
            (1, ["5×7-2=33", "6×5+3=33", "3+6×5=33", "7×3+12=33", "14+7+12=33"]),
        ]:
            projected = project_compound(*diagram(i))
            for s in values:
                self.assertEqual(judge(projected, s), [("correct", "equation_match")] * 6)
        r, q = diagram()
        r["ordered_factors"] = True
        self.assertEqual(judge(project_compound(r, q), "2×6+1=13"), [("uncertain", "check_solution")] * 6)
        r.update(ordered_factors=False, basis=r["basis"].replace("或其他正确对应图意的算式", ""))
        self.assertEqual(judge(project_compound(r, q), "1+6×2=13"), [("uncertain", "check_solution")] * 6)

    def test_do_not_stitch_or_invent_tokens(self):
        self.assertEqual(tokens("12×3-7=29"), ("12", "×", "3", "-", "7", "29"))
        self.assertEqual(tokens("12÷3+7=11"), ("12", "÷", "3", "+", "7", "11"))
        projected = project_compound(*diagram())
        review = [("uncertain", "check_solution")] * 6
        for v in ["6×□+1=13", "6×2+1=", "6×2+1=1 3", "6×2+1=1³", "6×2+1=13=13",
                  "6×2+1=13\n6×2+1=12", "6×2+1=?", "6×2+1=013", "6×2+1", "2+3=5", "", None]:
            self.assertIsNone(tokens(v))
            self.assertEqual(judge(projected, v), review)
        for unrelated in ("9+3+1=13", "3×4+1=13", "6+2+1=13", "7×5-2=33", "12÷0+1=13"):
            self.assertEqual(judge(projected, unrelated), review)
        self.assertEqual(judge(projected, "6×2+1=16"),
                         [("correct", "equation_match")] * 5 + [("incorrect", "equation_mismatch")])

    def test_approval_and_row_consensus_are_both_required(self):
        r, q = diagram()
        other, _ = diagram(1)
        key = {"page": 3, "questions": [q], "rules": [r, other], "status": "draft"}
        self.assertEqual(objective_ids(objective_key(key)), [])
        key["status"] = "teacher_approved"
        projected = objective_key(key)
        left, right = r["field_ids"], other["field_ids"]
        self.assertEqual(objective_ids(projected), left + right)
        prompt, ids = written_prompt(projected)
        self.assertEqual(ids, [left[0], right[0]])
        self.assertNotIn("6×2+1=13", prompt)
        self.assertNotIn("7×5", prompt)
        self.assertNotIn("红花数", prompt)
        self.assertNotIn(left[0], page_prompt(projected))

        def combined(*texts):
            calls = []
            for i, text in enumerate(texts):
                data = {
                    left[0]: {"literal": text, "status": "written"} if text else {"literal": "", "status": "unclear"},
                    right[0]: {"literal": "7⊗5⊖2＝33（朵）", "status": "written"},
                }
                calls.append(expand_call({"model": f"reader-{i}", "view": "written_equation", "readings": data},
                                         equation_rules(projected)))
            return grade_rows(projected, calls)

        rows = combined("6×2+1=13", "6⊗2⊕1=13", "6×2+1=13朵")
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(rec["verdict"] == "correct" for rec in rows.values()))
        self.assertEqual([rows[f]["literal"] for f in right], ["7", "×", "5", "-", "2", "33"])
        # Different rows where each single position would favor a correct answer.
        rows = combined("6×3+1=13", "6×2+2=13", "6×2+1=16")
        self.assertTrue(all(rows[f]["verdict"] == "uncertain" for f in left))
        self.assertTrue(all(rows[f]["verdict"] == "correct" for f in right))
        self.assertEqual(combined("6×2+1=16", "6×2+1=16", None)[left[5]]["verdict"], "uncertain")
        self.assertEqual(combined(*(["6×2+1=16"] * 3))[left[5]]["verdict"], "incorrect")
        for text in ["6×2+1=13枚", "6×2+□=13", "7×5-2=33"]:
            rows = combined(text, text, text)
            self.assertTrue(all(rows[f]["verdict"] == "uncertain" for f in left))

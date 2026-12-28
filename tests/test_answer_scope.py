"""Exercise coverage, mixed-action labels and a transferable number-line proof."""

import unittest
from copy import deepcopy

from pgj.answer_scope import (
    annotate_scope,
    disputed_estimate,
    has_omissions,
    printed_example,
)
from pgj.collector_feedback import device_summary, omitted_labels
from pgj.objective import objective_ids, objective_key
from pgj.structured_answers import expand_call, grade, prompt
from pgj.written_equations import KIND


def key(question, rules):
    return {"page": 72, "workbook_id": "G2-test", "status": "teacher_approved",
            "rules": rules, "questions": [{"question_id": "test", **question}]}


def axis():
    question = {"title": "8. 看图写出相应的乘法算式和所用的口诀。", "fields": [
        {"field_id": "equation", "slot_kind": "open_question", "prompt_label": "乘法算式：",
         "display_template": "{{slot}}○{{slot}}={{slot}}", "question_text": "数轴从0到18，每次跳6格，共跳3次，写出乘法算式。"},
        {"field_id": "phrase", "slot_kind": "choice", "prompt_label": "口诀：", "display_template": "口诀：{{slot}}"},
    ]}
    proof = ("【标准结果】数轴0～18，图上印有3条弧线，端点对齐0、6、12、18，即每次跳6格、共跳3次到18。"
             "按‘每份数在前、份数在后’：算式6×3=18，口诀：三六十八。"
             "【允许解法】连加6+6+6=18，对应乘法每份数在前写6×3=18；"
             "因本题口诀为‘三六十八’，交换因数的3×6=18与口诀自洽，作为等价解一并判对。"
             "【关键要求】口诀须与算式对应。")
    rules = [{"kind": "open_question", "field_ids": ["equation"], "rule_id": "first",
              "requires_solution": True, "ordered_factors": True, "basis": proof},
             {"kind": "choice", "field_ids": ["phrase"], "rule_id": "second",
              "accepted": ["三六十八"], "basis": "三六十八"}]
    return key(question, rules)


def observe(key, literals):
    calls = []
    for i, value in enumerate(literals):
        raw = {"status": "written" if value else "blank", "literal": value}
        calls.append(expand_call({"model": str(i), "view": KIND, "readings": {"equation": raw}}, key))
    return grade(key, calls)["equation"]


class ScopeTests(unittest.TestCase):
    def test_axis_proof_requires_each_cross_check_and_explicit_alternative(self):
        source = axis()
        original = deepcopy(source)
        projected = objective_key(source)
        self.assertEqual(source, original)
        self.assertEqual(objective_ids(projected), ["equation", "phrase"])
        text, ids = prompt(projected)
        self.assertEqual(ids, ["equation"])
        self.assertNotRegex(text, "6×3|3×6|三六十八|6格|18")
        for s in ("6×3=18", "3×6=18"):
            self.assertEqual(observe(projected, [s] * 3)["verdict"], "correct")
        self.assertEqual(observe(projected, ["6×3=18", "6×3=18", "3×6=18"])["verdict"], "uncertain")
        self.assertEqual(observe(projected, ["9×2=18"] * 3)["verdict"], "uncertain")
        for before, after in (("0、6、12", "0、6、13"), ("一并判对", "不能判对"), ("6+6+6", "6+6"),
                              ("3×6=18", "6×3=18"), ("口诀须", "还要画出图。口诀须")):
            copy = axis()
            copy["rules"][0]["basis"] = copy["rules"][0]["basis"].replace(before, after)
            self.assertNotIn("equation", objective_ids(objective_key(copy)), before)
        for edit in ("draft", "phrase", "context", "skip"):
            copy = axis()
            if edit == "draft":
                copy["status"] = "draft"
            elif edit == "phrase":
                copy["rules"][1]["accepted"] = ["二九十八"]
            elif edit == "context":
                copy["questions"][0]["fields"][0]["question_text"] = "数轴从0到18，每次跳3格，共跳6次，写出乘法算式。"
            else:
                copy["rules"][0]["kind"] = "skip"
            self.assertEqual(objective_ids(objective_key(copy)), ["phrase"])

    def test_printed_example_is_not_a_missing_response(self):
        field = {"field_id": "example", "prompt_label": "乘法：___（示例已给出3×5）",
                 "slot_kind": "skip", "display_template": "乘法：{{slot}}"}
        rule = {"kind": "skip", "rule_id": "eg", "field_ids": ["example"],
                "basis": "底页已经印出乘法示例3×5，此处不计分。"}
        self.assertTrue(printed_example(rule, field))
        self.assertFalse(printed_example({**rule, "basis": rule["basis"].replace("3×5", "5×3")}, field))
        source = key({"title": "算一算", "fields": [field, {"field_id": "answer", "slot_kind": "integer"}]},
                     [rule, {"rule_id": "n", "field_ids": ["answer"], "kind": "integer", "expected": 15}])
        run = annotate_scope({"scope": "objective", "records": {"answer": {}}, "excluded_fields": ["example"]},
                             objective_key(source))
        self.assertFalse(has_omissions(run))
        self.assertEqual(run["not_required_fields"], ["example"])
        result = device_summary(run, source["questions"], {"answer": "correct"})
        self.assertEqual(result["grade"], "全对")
        self.assertNotIn("未批", result["summary"])

    def test_independent_numbers_never_complete_a_drawing_action(self):
        fields = [{"field_id": fid, "slot_kind": "integer", "prompt_label": f"每份(){u}",
                   "display_template": "每份({{slot}})"+u} for fid, u in (("a", "个"), ("b", "颗"))]
        rules = [{"kind": "integer", "rule_id": f"rule-{fid}", "field_ids": [fid], "expected": 4}
                 for fid in ("a", "b")]
        source = key({"title": "5. 圈一圈，填一填。", "fields": fields}, rules)
        projected = objective_key(source)
        self.assertEqual(objective_ids(projected), ["a", "b"])
        run = annotate_scope({"scope": "objective", "excluded_fields": [], "records": {"a": {}, "b": {}},
                              "display_questions": source["questions"]}, projected)
        self.assertTrue(has_omissions(run))
        self.assertEqual(omitted_labels(run), ["第5题圈画"])
        summary = device_summary(run, source["questions"], {"a": "correct", "b": "correct"})
        self.assertEqual(summary["grade"], "已批全对")
        self.assertIn("第5题圈画未批", summary["summary"])
        self.assertNotIn("仅批客观题", summary["summary"])
        for f in fields:
            f["response_mode"] = "drawing"
        self.assertFalse(objective_ids(objective_key(source)))

    def test_rejected_estimate_must_have_an_explicit_counterexample(self):
        field = {"prompt_label": "活动室长估计( )米"}
        for proof, choices in (("填写3米、4米等合理估计均可", ["3", "4"]),
                               ("填写3～5米等符合实际环境的合理估计均可", ["3", "4", "5"])):
            rule = {"kind": "integer", "basis": "无唯一固定数值。" + proof}
            for value in map(str, range(20)):
                self.assertEqual(disputed_estimate(rule, field, value), value in choices)
            self.assertFalse(disputed_estimate(rule, {"prompt_label": "活动室长估计( )厘米"}, "3"))
            self.assertFalse(disputed_estimate({**rule, "basis": "例如3米。"}, field, "3"))

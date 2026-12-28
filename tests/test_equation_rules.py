"""Synthetic evidence for whole handwritten equations and adjoining number/operator boxes."""

import unittest
from copy import deepcopy

from pgj.equation_rules import project_equation
from pgj.objective import objective_ids, objective_key, page_prompt
from pgj.written_equations import written_prompt


def figure(basis="标准结果：15cm。允许解法：5×3=15（每段5cm，共3段）或5+5+5=15。",
           label="每段5cm、共3段，求总长的算式"):
    rule = {"rule_id": "diagram", "kind": "open_question", "field_ids": ["line"], "basis": basis,
            "ordered_factors": True, "requires_solution": True, "knowledge_ids": ["sample"]}
    question = {"question_id": "fig", "title": "7. 看图写算式。", "fields": [
        {"field_id": "line", "display_template": "{{slot}}", "prompt_label": label, "slot_kind": "open_question"},
    ]}
    return rule, question


def boxes(values="8、×、3、24", unit="个", story="每盘有8个苹果，有3盘，一共有（ ）个苹果。"):
    row = "□○□=□" + (f"（{unit}）" if unit else "")
    ids = ["n1", "op", "n2", "result"]
    fields = []
    for fid, pos, role in zip(ids, (0, 1, 2, 4), ("左边第一个数", "中的运算符号", "左边第二个数", "的得数")):
        fields.append({
            "field_id": fid, "display_template": row[:pos] + "{{slot}}" + row[pos+1:],
            "question_text": f"（8）{story}\n{row}", "prompt_label": "第（8）题算式" + role,
        })
    rule = {"rule_id": "boxed", "kind": "open_question", "field_ids": ids, "ordered_factors": False,
            "requires_solution": False, "basis": f"条件联动空（{'、'.join(ids)}）：参考值为 {values}。"}
    return rule, {"question_id": "fruit", "title": "9.", "fields": fields}


class EquationRuleTests(unittest.TestCase):
    def test_approved_diagram_preserves_alternatives_ids_and_units(self):
        rule, question = figure()
        frozen = deepcopy((rule, question))
        result = project_equation(rule, question)
        self.assertEqual(result, {**rule, "kind": "written_equation", "equation_examples": ["5×3=15", "5+5+5=15"],
                                  "result_unit": "cm", "printed_unit": ""})
        self.assertEqual((rule, question), frozen)

    def test_length_difference_equal_shares_and_group_count(self):
        for label, total, method, equation, unit in [
            ("总长35厘米、其中一段9厘米，求另一段长度的算式", "26厘米",
             "35−9＝26（总长35厘米，去掉9厘米的一段）", "35-9=26", "厘米"),
            ("总长35米、平均分成5段，求每段长度的算式", "7米",
             "35÷5=7（总长35米，平均分成5段）", "35÷5=7", "米"),
            ("总长35cm、每段7cm，求可分段数的算式", "5段",
             "35÷7=5（总长35cm，每段7cm）", "35÷7=5", "段"),
            ("完整算式", "18个", "10+8=18（个）", "10+8=18", "个"),
        ]:
            with self.subTest(label=label):
                p = project_equation(*figure(f"标准结果：{total}。允许解法：{method}。", label))
                self.assertEqual(p["equation_examples"], [equation])
                self.assertEqual(p["result_unit"], unit)

    def test_no_selected_example_from_an_ambiguous_or_conflicting_basis(self):
        rule, question = figure()
        for old, new in [
            ("15cm", "15米"), ("15cm", "16cm"), ("共3段", "共4段"),
            ("5×3=15", "3×5=15"), ("5×3=15", "5×3=16"), ("每段5cm", "每段5毫米"),
            ("5+5+5=15", "5+5+5=16"), ("5+5+5=15", "4+5+6=15"),
            ("5+5+5=15", "3+3+3+3+3=15"), ("5×3=15", "5×2+5=15"),
            ("每段5cm，共3段", "不得交换，须写答句"), ("5×3=15", "5×3=1 5"),
            ("允许解法", "答案不唯一，举例"), ("允许解法", "严禁写"),
        ]:
            with self.subTest(change=new):
                self.assertIsNone(project_equation({**rule, "basis": rule["basis"].replace(old, new)}, question))
        for addendum in ["还要回答原因。", "也可不写单位。", "或任选一种。", "只接受连加。"]:
            self.assertIsNone(project_equation({**rule, "basis": rule["basis"] + addendum}, question))
        for expression in ["3×7=20", "11÷2=5", "0÷0=0", "1+2=3，3×4=12", "5×3", "2=2", ""]:
            result = expression.rsplit("=", 1)[-1]
            self.assertIsNone(project_equation(*figure(f"标准结果：{result}个。允许解法：{expression}。", "算式")))

    def test_missing_or_inconsistent_evidence_is_skipped(self):
        rule, question = figure()
        for changes in [{"kind": "skip"}, {"field_ids": ["other"]}, {"field_ids": None}, {"basis": None},
                        {"ordered_factors": "false"}, {"requires_solution": False}, {"unit": "米"}]:
            self.assertIsNone(project_equation({**rule, **changes}, question))
        for changes in [{"stem": "再说说理由"}, {"title": "看图写算式并画图"}, {"fields": []}]:
            self.assertIsNone(project_equation(rule, {**question, **changes}))
        for changes in [{"display_template": "□={{slot}}"}, {"question_text": "要求画线"},
                        {"prompt_label": "编号"}, {"prompt_label": "每段5cm、共4段，求总长的算式"}]:
            field = {**question["fields"][0], **changes}
            self.assertIsNone(project_equation(rule, {**question, "fields": [field]}))

    def test_row_covers_all_box_ids_with_matching_printed_unit(self):
        for values, unit, story, expected in [
            ("8、×、3、24", "个", "每盘有8个苹果，有3盘，一共有（ ）个苹果。", "8×3=24"),
            ("24、÷、6、4", "袋", "24个苹果，每袋装6个，能装（ ）袋。", "24÷6=4"),
            ("24、÷、4、6", "个", "24个苹果，平均装成4袋，每袋装（ ）个。", "24÷4=6"),
            ("7、－、5、2", "", "", "7-5=2"),
        ]:
            with self.subTest(row=expected):
                rule, question = boxes(values, unit, story)
                question["fields"].insert(0, {"field_id": "separate"})
                self.assertEqual(project_equation(rule, question), {
                    **rule, "kind": "written_equation", "equation_examples": [expected],
                    "result_unit": "", "printed_unit": unit,
                })

    def test_row_rejects_unordered_inconsistent_or_unrelated_hints(self):
        rule, question = boxes()
        for old, new in [
            ("n1、op", "op、n1"), ("n1、op", "n1、other"), ("n1、op", "n1、n1"), ("n2、result", "n2"),
            ("24。", "24，顺序可互换且不可重复。"), ("24。", "24。仅为举例。"),
            ("8、×、3、24", "8、+、3、11"), ("8、×、3、24", "8、×、3、25"), ("8、×、3、24", "3、×、8、24"),
        ]:
            with self.subTest(change=new):
                self.assertIsNone(project_equation({**rule, "basis": rule["basis"].replace(old, new)}, question))
        fields = question["fields"]
        for changed in [fields[::-1], fields[:2] + [{"field_id": "other"}] + fields[2:], fields + fields[:1]]:
            self.assertIsNone(project_equation(rule, {**question, "fields": changed}))
        for changes in [{"display_template": fields[1]["display_template"]}, {"slot_kind": "choice"},
                        {"display_template": "{{slot}}○□=□（袋）"}, {"question_text": "另一小题"},
                        {"prompt_label": "第（2）题算式左边第一个数"}, {"prompt_label": "第（8）题算式的得数"}]:
            altered = [{**fields[0], **changes}, *fields[1:]]
            self.assertIsNone(project_equation(rule, {**question, "fields": altered}))
        self.assertIsNone(project_equation(*boxes(unit="箱")))
        self.assertIsNone(project_equation(*boxes(story="每盘有8个苹果，有4盘，一共有（ ）个苹果。")))

    def test_single_boxed_product_requires_agreement_with_story_and_unit(self):
        rule, question = figure("每盒7支铅笔，4盒，共28支。算式7×4=28。", "第(6)小题的完整乘法算式")
        question["title"] = "3. 一共有多少支铅笔？"
        text = "(6) 4盒文具，每盒7支铅笔，一共有多少支铅笔？□○□=□(支)"
        question["fields"][0]["question_text"] = text
        projected = project_equation(rule, question)
        self.assertEqual(projected["equation_examples"], ["7×4=28"])
        self.assertEqual((projected["printed_unit"], projected["result_unit"]), ("支", ""))
        for bad in [text.replace("7支", "8支"), text.replace("(6)", "(5)"), text.replace("(支)", "(个)")]:
            question["fields"][0]["question_text"] = bad
            self.assertIsNone(project_equation(rule, question))

    def test_four_box_product_requires_consistent_quantity_and_order_policy(self):
        rule, question = boxes(unit="瓶")
        question["title"] = "6. 看图列式计算。"
        for f, role in zip(question["fields"], ["第一个□", "中的运算符号○", "第二个□", "得数□"]):
            f.update(question_text="(5) 一共有多少瓶？", prompt_label="(5) 列式□○□=□(瓶) " + role)
        rule.update(requires_solution=True, basis="8箱，每箱5瓶，5×8=40瓶或正确等价列式。")
        self.assertEqual(project_equation(rule, question)["equation_examples"], ["5×8=40"])
        self.assertIsNone(project_equation({**rule, "ordered_factors": True}, question))
        for bad in ["8箱，每箱5瓶，8×5=40瓶。", "8箱，每箱6瓶，5×8=40瓶。", "8箱，每箱5瓶，5×8=40箱。"]:
            self.assertIsNone(project_equation({**rule, "basis": bad}, question))

    def test_projection_is_approved_only_and_never_leaks_examples_to_transcription(self):
        rule, question = boxes()
        key = {"page": 8, "status": "draft", "questions": [question], "rules": [rule]}
        self.assertEqual(objective_ids(objective_key(key)), [])
        key["status"] = "teacher_approved"
        projected = objective_key(key)
        self.assertEqual(objective_ids(projected), rule["field_ids"])
        prompt, row_ids = written_prompt(projected)
        self.assertEqual(row_ids, ["n1"])
        self.assertNotIn("8×3=24", prompt)
        self.assertNotIn("参考值", prompt)
        self.assertNotIn("n1", page_prompt(projected))
        question["fields"][2]["response_mode"] = "drawing"
        self.assertEqual(objective_ids(objective_key(key)), [])

"""Synthetic reviewed tasks. Position hints must never contain the reference answer."""

import unittest
from copy import deepcopy

from pgj.extra_equations import (
    normalize_extra_reading,
    project_extra,
    project_subtraction,
)


def field(fid, label, text="", template="{{slot}}", kind="open_question"):
    return {"field_id": fid, "slot_kind": kind, "prompt_label": label, "question_text": text,
            "display_template": template}


def task(title, fields, basis, *, index=0, ordered=False, solution=True, cols=1):
    rule = {"rule_id": "test", "kind": "open_question", "field_ids": [fields[index]["field_id"]],
            "basis": basis, "ordered_factors": ordered, "requires_solution": solution}
    return rule, {"question_id": "q", "title": title, "fields": fields, "layout_cols": cols}


def printed_boxes():
    return task("看图列式计算。", [
        field("a", "（1）一共有多少颗糖？列式", "（1）一共有多少颗糖？□○□=□（颗）"),
        field("b", "（2）一共有多少颗糖？列式", "（2）一共有多少颗糖？□○□=□（颗）"),
    ], "【标准结果】共21颗。图中有3袋糖，每袋有7颗。每份数在前：7×3=21（颗）；也可用加法7+7+7=21。"
       "严禁写份数在前的3×7=21。单位：颗。", index=1, ordered=True, cols=2)


def quotient():
    return task("11. 看图列式计算。", [
        field("a", "5把扇子共35元，每把?元。列式：□○□=□( )"),
        field("b", "每把扇子7元，35元能买?把。列式：□○□=□( )"),
    ], "【标准结果】35÷7=5（把）。【允许解法】唯一列式35÷7=5（把）；也可用想乘法：7×5=35（元），"
       "但算式栏填35÷7=5。【单位要求】单位是“把”，括号里填“把”。", index=1, cols=2)


def blank_series():
    fields = []
    for col, givens in (("左", ["12÷4=", "16÷4=", "20÷4="]), ("右", ["16÷2=", "24÷3=", "32÷4="])):
        fields += [field(f"{col}{i}", x, template=x+"{{slot}}", kind="integer") for i, x in enumerate(givens, 1)]
        fields += [field(f"{col}{i}", f"{col}框第{i}行按规律接写的算式（□÷□=□）",
                         template="({{slot}})÷({{slot}})=({{slot}})") for i in (4, 5)]
    return task("根据规律接着往下写。", fields,
                "【标准结果】右框第5行接写：48÷6=8。【允许解法】被除数加8、除数加1，商仍为8，"
                "写48÷6=8即可；被除数、除数、商须为48、6、8。", index=9, solution=False, cols=2)


def fraction():
    prompt = "（2）菜地占这块地的几分之几？"
    return task("8. 一片地用1/5种草，2/5种树，其余留作菜地。", [
        field("drawing", "画出种植示意图"),
        field("f", "菜地占这块地的分数", prompt, prompt+"{{slot}}"),
    ], "菜地占这块地的2/5。可直接答出2/5（5份中草地1份、树2份、菜地2份），"
       "也可列式1-1/5-2/5=2/5、5/5-1/5-2/5=2/5，只要得出2/5均判正确。", index=1, solution=False)


def divisors():
    return task("按要求分一分。", [field("d", "平均分成（ ）份", template="平均分成({{slot}})份")],
                "【标准结果】共3行×6列=18块，能平均分的份数是18的因数：可填2、3、6、9、18"
                "（常见答案填6，每份含3块）。本题为开放填空无需列式。", solution=False)


class WrittenExtraTests(unittest.TestCase):
    def test_printed_unit_and_explicit_order(self):
        rule, question = printed_boxes()
        frozen = deepcopy((rule, question))
        out = project_extra(rule, question)
        self.assertEqual(out, {**rule, "kind": "written_equation", "result_unit": "", "printed_unit": "颗",
                               "equation_examples": ["7×3=21", "7+7+7=21"], "position_hint": "小题（2）的算式"})
        self.assertEqual((rule, question), frozen)
        self.assertIsNone(project_extra({**rule, "ordered_factors": False}, question))
        for before, after in [("7+7+7", "7+7"), ("7×3=21", "7×3=12"), ("共21颗", "共12颗"),
                              ("3×7=21", "3×6=18"), ("每袋有7颗", "每袋有3颗"), ("单位：颗", "单位：只"),
                              ("严禁写份数在前的", "或"), ("7×3=21（颗）", "7×3=21（盒）")]:
            with self.subTest(change=after):
                self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))

    def test_commutative_addition_uses_the_printed_unit(self):
        rule, question = printed_boxes()
        rule["field_ids"] = ["a"]
        rule["basis"] = "【标准结果】共13颗。一袋8颗，另一袋5颗。允许解法：8+5=13或5+8=13。单位：颗。"
        out = project_extra(rule, question)
        self.assertEqual((out["result_unit"], out["printed_unit"], out["equation_examples"]),
                         ("", "颗", ["8+5=13", "5+8=13"]))
        question["fields"][0]["display_template"] = "{{slot}}（只）"
        self.assertIsNone(project_extra(rule, question))

    def test_inverse_is_verification_only_and_empty_brackets_need_units(self):
        rule, question = quotient()
        out = project_extra(rule, question)
        self.assertEqual(out["equation_examples"], ["35÷7=5"])
        self.assertEqual(out["position_hint"], "从上到下第1行，从左到右第2列")
        self.assertEqual((out["printed_unit"], out["result_unit"]), ("", "把"))
        for before, after in [("想乘法：", "或"), ("7×5=35", "7×4=35"), ("35÷7=5", "35÷0=5"),
                              ("把", "元"), ("35÷7=5", "35÷7+1=6"), ("35÷7=5", "35÷7=05")]:
            with self.subTest(change=after):
                self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))

    def test_answer_blank_is_separate_and_must_exist(self):
        row = field("expr", "（3）每组分8个，可以分几组？算式：", template="算式：{{slot}}")
        answer = field("ans", "（3）答：可以分（ ）组。", kind="integer")
        rule, question = task("有56个球。", [row, answer],
                              "【标准结果】56÷8=7（组）。【允许解法】56÷8=7；答语填7。单位为组。")
        self.assertEqual(project_extra(rule, question)["field_ids"], ["expr"])
        self.assertIsNone(project_extra(rule, {**question, "fields": [row]}))
        for f, label in ((answer, "（4）答："), (row, "每组分8个，可以分几组？算式：")):
            old, f["prompt_label"] = f["prompt_label"], label
            self.assertIsNone(project_extra(rule, question))
            f["prompt_label"] = old

    def test_multiplication_both_orders_and_repeated_addition(self):
        rule, question = task("解决问题。", [field("x", "（1）一盒装9只，3盒一共有多少只？")],
                              "【标准结果】27只。9×3=27（只）或3×9=27（只），交换均可；也接受9+9+9=27。单位“只”。")
        out = project_extra(rule, question)
        self.assertEqual(out["equation_examples"], ["9×3=27", "3×9=27", "9+9+9=27"])
        self.assertFalse(out["ordered_factors"])
        self.assertIsNone(project_extra({**rule, "ordered_factors": True}, question))
        self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace("9+9+9", "8+9+10")}, question))

    def test_unitless_quotient_requires_a_numeric_task(self):
        rule, question = task("3. 列式计算。", [field("d", "被除数是42，除数是7，商是几？",
                                               "（2）被除数是42，除数是7，商是几？", "({{slot}})")],
                              "【标准结果】商是6，列式42÷7=6。【允许解法】42÷7=6，结果为6即可。")
        out = project_extra(rule, question)
        self.assertEqual((out["position_hint"], out["result_unit"]), ("小题（2）的算式", ""))
        self.assertIsNone(project_extra(rule, {**question, "title": "看图解决问题。"}))
        self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace("商是6", "商是7")}, question))

    def test_sequence_position_and_progression_both_matter(self):
        rule, question = blank_series()
        out = project_extra(rule, question)
        self.assertEqual((out["position_hint"], out["equation_examples"]), ("右框第5行", ["48÷6=8"]))
        left = {**rule, "field_ids": ["左4"], "basis": "【标准结果】左框第4行接写：24÷4=6。也可写24÷4=6。"}
        self.assertEqual(project_extra(left, question)["position_hint"], "左框第4行")
        for before, after in [("右框", "左框"), ("第5", "第4"), ("48÷6=8", "40÷5=8"),
                              ("加8", "加6"), ("48、6、8", "48、8、6"), ("48÷6=8", "48÷6=80")]:
            with self.subTest(change=after):
                self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))
        self.assertIsNone(project_extra(rule, {**question, "layout_cols": 2.0}))
        question["fields"][6] = field("b", "21÷3=", template="21÷3={{slot}}", kind="integer")
        self.assertIsNone(project_extra(rule, question))

    def test_mnemonic_has_to_agree_with_both_equation_and_order(self):
        rule, question = task("根据口诀写乘法算式。", [field("m", "六六三十六：", template="六六三十六 {{slot}}")],
                              "【标准结果】6×6=36。只有6×6=36一种写法；积必须等于36。必须是乘法算式，对应口诀六六三十六。",
                              ordered=True)
        self.assertEqual(project_extra(rule, question)["equation_examples"], ["6×6=36"])
        for old, new in [("积必须等于36", "积必须等于63"), ("6×6=36", "6×6=35"), ("口诀六六三十六", "口诀六七四十二")]:
            self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(old, new)}, question))
        fields = [field("a", "六七四十二：", template="六七四十二 {{slot}}")]
        rule, question = task(question["title"], fields, "【标准结果】6×7=42。交换因数7×6=42也对应口诀六七四十二。", ordered=True)
        result = project_extra(rule, question)
        self.assertEqual(result["equation_examples"], ["6×7=42"])
        self.assertEqual(result["review_equations"], ["7×6=42"])
        self.assertNotIn("review_equations", project_extra({**rule, "ordered_factors": False}, question))

    def test_equivalent_divisions_carry_different_units(self):
        f = field("x", "第一幅图（12个苹果分三盘）除法算式：", template="({{slot}})")
        rule, question = task("不是平均分的，先改成平均分，再写除法算式。", [f],
                              "【标准结果】第一幅图共12个苹果（三盘分别为3个、4个、5个），不是平均分，改成平均分："
                              "3盘每盘4个，算式12÷3=4（个）。也可改为每4个一盘分3盘，写12÷4=3（盘）。")
        result = project_extra(rule, question)
        self.assertEqual(result["equation_units"], {"12÷3=4": "个", "12÷4=3": "盘"})
        self.assertEqual(result["equation_examples"], list(result["equation_units"]))
        for before, after in [("3个、", "4个、"), ("3（盘）", "3（个）"), ("每4个", "每5个"), ("12÷4=3", "12÷3=4")]:
            self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))
        rule["basis"] = "【标准结果】第一幅图共12个苹果，三盘各4个，已是平均分，直接写算式12÷3=4（个）。（每盘4个、共3盘，总数12，验算3×4=12。）"
        self.assertEqual(project_extra(rule, question)["equation_examples"], ["12÷3=4"])

    def test_interval_endpoints_and_explicit_result_permission(self):
        title = "设置了6个路标，每两个路标之间相距7米，第一个路标与最后一个路标之间相距多少米？"
        rule, question = task(title, [field("line", "解答", title)],
                              "【标准结果】6个路标之间共有5个间隔，每个间隔7米，共35米。"
                              "【允许解法】7×5=35（米）或5×7=35（米）；单位为米，答案35米即可给分。")
        out = project_extra(rule, question)
        self.assertTrue(out["allow_result"])
        self.assertEqual(out["result_unit"], "米")
        self.assertIsNone(project_extra(rule, {**question, "title": title.replace("6个", "5个")}))
        bad = rule["basis"].replace("5个间隔", "6个间隔")
        self.assertIsNone(project_extra({**rule, "basis": bad}, question))

    def test_subset_must_match_the_bracketed_count(self):
        f = field("x", "多少片叶子？列式：□○□=□（片）", "多少片叶子？", "{{slot}}（片）")
        rule, question = task("看图填空。", [f], "下括号只含左侧3棵树，每棵8片，8×3=24片。")
        question["stem"] = "3棵8片叶子的树，括号仅括住左边3棵树。"
        self.assertEqual(project_extra(rule, question)["printed_unit"], "片")
        self.assertIsNone(project_extra(rule, {**question, "stem": question["stem"].replace("左边3棵", "左边4棵")}))

    def test_regular_price_only_below_threshold(self):
        prompt = "（1）买2瓶果汁要多少元？"
        rule, question = task("超市购物。", [field("a", prompt, prompt)],
                              "买2瓶不满5瓶，不能优惠，仍按原价每瓶7元计算，共14元。允许解法：7×2=14（元）、"
                              "7+7=14（元）等，结果14正确即可。乘法必须每瓶7元在前、2瓶在后"
                              "（只能写7×2，不能写2×7），需带单位“元”。", ordered=True)
        question["stem"] = "果汁原价每瓶7元。买5瓶及以上，每瓶优惠1元。"
        self.assertEqual(project_extra(rule, question)["equation_examples"], ["7×2=14", "7+7=14"])
        self.assertIsNone(project_extra(rule, {**question, "stem": question["stem"].replace("5瓶", "2瓶")}))
        self.assertIsNone(project_extra({**rule, "ordered_factors": False}, question))

    def test_legacy_single_solution_preserves_the_answer_requirement(self):
        f = field("a", "（1）用C种盒子装满4盒", "（1）用C种盒子装满4盒，共装多少个？")
        del f["display_template"]
        rule, question = task("C种盒子每盒能装7个，D种盒子每盒能装9个。", [f],
                              "C种每盒7个、装满4盒，列式7×4=28（个），答共装28个；须写出算式、计算过程和答语", ordered=True)
        out = project_extra(rule, question)
        self.assertTrue(out["require_answer"])
        self.assertEqual((out["answer_sample"], out["answer_unit"]), ("共装28个", "个"))
        self.assertIsNone(project_extra(rule, {**question, "title": question["title"].replace("7个", "6个")}))
        self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace("共装28", "共装29")}, question))
        f["prompt_label"] = f["question_text"] = "（1）买3个蛋糕要多少钱？"
        rule["basis"] = "7元/个买3个，列式7×3=21元并答语"
        out = project_extra(rule, question)
        self.assertIsNone(out)  # Named categories in the stem conflict with the standalone rate.
        out = project_extra(rule, {**question, "title": "看图解决问题。"})
        self.assertTrue(out["require_answer"])
        self.assertNotIn("answer_sample", out)

    def test_subtraction_verification_is_not_the_quotient(self):
        q = "21连续减多少个7后，得数是0？"
        rule, question = task("列式计算。", [field("a", q, "（3）"+q, "({{slot}})")],
                              "【标准结果】减3个7后得数是0，列式21÷7=3（个）。【允许解法】21÷7=3，"
                              "或连续减验证21-7-7-7=0，共减3个，结果为3个。")
        self.assertEqual(project_extra(rule, question)["equation_examples"], ["21÷7=3"])
        self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace("21-7-7-7", "21-7-7")}, question))

    def test_subtraction_steps_retain_the_count_field_and_review_only_division(self):
        stem = "把24块糖平均分给6个同学，每个同学分到（ ）块。"
        fields = [field("answer", "（1）"+stem, stem, "每个同学分到({{slot}})块。", "integer"),
                  field("work", "（1）用减法表示：", "用减法表示上面的分法。", "用减法表示：{{slot}}")]
        rule, question = task("填一填。", fields,
                              "【标准结果】用连减表示平均分：24-6-6-6-6=0，一共减了4次正好减完，即每个同学分到4块。"
                              "【多种允许解法】24-6-6-6-6=0（块）；等价写法24÷6=4（块）；"
                              "也可逐步连减24-6=18，18-6=12，12-6=6，6-6=0。"
                              "【关键要求】平均分给6个同学，每轮共减6（每轮每个分1块），减到0为止；结果须带单位“块”，最终减到0。",
                              ordered=True, index=1)
        self.assertIsNone(project_extra(rule, question))
        result = project_subtraction(rule, question)
        self.assertEqual(result["kind"], "worked_solution")
        self.assertEqual(result["subtraction_chain"], "24-6-6-6-6=0")
        self.assertEqual(result["subtraction_steps"], ["24-6=18", "18-6=12", "12-6=6", "6-6=0"])
        self.assertEqual((result["count_field_id"], result["expected_count"], result["answer_unit"]), ("answer", 4, "块"))
        self.assertEqual(result["review_equations"], ["24÷6=4"])
        for old, new in [("18-6=12", "18-6=10"), ("24÷6=4", "24÷4=6"), ("减了4次", "减了0次"),
                         ("分到4块", "分到0块"), ("分1块", "分6块"), ("24-6-6-6-6=0", "24-6-6-6=0")]:
            self.assertIsNone(project_subtraction({**rule, "basis": rule["basis"].replace(old, new)}, question))
        self.assertIsNone(project_subtraction(rule, {**question, "fields": fields[::-1]}))


class ChoiceExtraTests(unittest.TestCase):
    def test_fraction_shape_and_exact_equivalence(self):
        rule, question = fraction()
        out = project_extra(rule, question)
        self.assertEqual(out, {**rule, "kind": "choice", "extra_choice": "fraction", "accepted": ["2/5"]})
        for answer in ("2/5", "４／１０", "$\\frac{2}{5}$", r"1-\frac{1}{5}-\frac{2}{5}=4/10", "1 - 3/5 = 2/5"):
            with self.subTest(answer=answer):
                self.assertEqual(normalize_extra_reading(answer, out), "2/5")
        self.assertEqual(normalize_extra_reading("6/9", out), "2/3")
        for answer in ("", "?", "2", "0.4", "1/0", "1/00", "1/5=2/5", "1-1/5=2/5", "2/5或1/5",
                       r"2\frac{1}{5}", "2/5+1/5", "-2/5", "1/5-1/5=2/5", "1-1/5=4/5=2/5", "1 2/30"):
            with self.subTest(answer=answer):
                self.assertIsNone(normalize_extra_reading(answer, out))
        for other in ({"kind": "integer"}, {"kind": "choice"}, {"kind": "written_equation"}, None):
            self.assertIsNone(normalize_extra_reading("2/5", other))

    def test_fraction_requires_consistency_and_an_independent_answer_field(self):
        rule, question = fraction()
        self.assertIsNone(project_extra({**rule, "field_ids": ["drawing"]}, question))
        for before, after in [("1/5", "1/6"), ("2/5", "2/0"), ("其余", "剩下"), ("2/5", "02/05")]:
            self.assertIsNone(project_extra(rule, {**question, "title": question["title"].replace(before, after)}))
        for before, after in [("直接答出", "先画图再答出"), ("菜地2份", "菜地3份"), ("1/5", "1/4"), ("2/5", "2/3")]:
            self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))

    def test_complete_divisor_list_is_the_only_accepted_set(self):
        rule, question = divisors()
        out = project_extra(rule, question)
        self.assertEqual(out, {**rule, "kind": "choice", "extra_choice": "divisors",
                               "accepted": ["2", "3", "6", "9", "18"]})
        self.assertEqual(normalize_extra_reading("１８", out), "18")
        self.assertEqual(normalize_extra_reading("7", out), "7")
        for answer in ("2/1", "2、3", "02", "2×3=6", "3份", "1 8", "2.0"):
            self.assertIsNone(normalize_extra_reading(answer, out))
        for before, after in [("3行", "6行"), ("、3、", "、"), ("、6、", "、4、"), ("答案填6", "答案填9"),
                              ("无需列式", "必须列式"), ("可填", "例如"), ("无需列式", "无需列式并画出分割线")]:
            with self.subTest(change=after):
                self.assertIsNone(project_extra({**rule, "basis": rule["basis"].replace(before, after)}, question))


class SharedGuardTests(unittest.TestCase):
    def test_missing_or_ambiguous_structure_fails_closed(self):
        rule, question = printed_boxes()
        for mutation in ({"kind": "skip"}, {"unit": "颗"}, {"accepted": ["21"]}, {"field_ids": []},
                         {"field_ids": ["a", "b"]}, {"ordered_factors": "true"}, {"requires_solution": 1}):
            self.assertIsNone(project_extra({**rule, **mutation}, question))
        for mutation in ({"title": None}, {"fields": [None]}, {"fields": []}, {"stem": 3}, {"response_mode": "draw"}):
            self.assertIsNone(project_extra(rule, {**question, **mutation}))
        for mutation in ({"prompt_label": ""}, {"prompt_label": "(1)一共有多少颗糖？"}, {"response_mode": "draw"},
                         {"display_template": "□"}, {"question_text": "(2)□○□=□(只)"}, {"slot_kind": "integer"}):
            bad = deepcopy(question)
            bad["fields"][1].update(mutation)
            self.assertIsNone(project_extra(rule, bad))
        question["fields"].append(question["fields"][1])
        self.assertIsNone(project_extra(rule, question))

    def test_extra_requirements_cannot_be_ignored(self):
        for sample in (printed_boxes, quotient, blank_series, divisors, fraction):
            rule, question = sample()
            for suffix in ("必须倒序。", "答案不唯一。", "还要写出解题过程。", "在图中画出。", "至少两种方法。"):
                with self.subTest(task=sample.__name__, suffix=suffix):
                    self.assertIsNone(project_extra({**rule, "basis": rule["basis"]+suffix}, question))
                    self.assertIsNone(project_extra(rule, {**question, "title": question["title"]+suffix}))


if __name__ == "__main__":
    unittest.main()

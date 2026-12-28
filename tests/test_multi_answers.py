"""Synthetic variants. No workbook keys, photographs or student records required."""

import unittest
from copy import deepcopy

from pgj.multi_answers import judge, project_multi


def _field(fid, label, text, template="{{slot}}", kind="open_question"):
    return {"field_id": fid, "slot_kind": kind, "prompt_label": label, "question_text": text,
            "display_template": template}


def _rule(basis, *ids):
    return {"kind": "open_question", "field_ids": list(ids or ["answer"]), "basis": basis,
            "ordered_factors": True, "requires_solution": True}


def _sharing():
    text = "一袋葡萄有 8 颗，3 袋葡萄有多少颗？把这些葡萄平均分给 4 名学生，每名学生分到几颗？"
    field = _field("answer", "葡萄两问应用题", text)
    del field["display_template"]
    return (_rule("两问应用题，需分别列式：8×3=24颗，24÷4=6颗，并写答语"),
            {"title": "12. " + text, "fields": [field]})


def _discount():
    title = "牛奶店搞促销活动，原价每瓶9元，现在买4瓶只要28元。"
    ask = "现在每瓶牛奶多少钱？每瓶比原来便宜多少钱？"
    return (_rule("【标准结果】现在每瓶牛奶7元，每瓶比原来便宜2元。"
                  "【允许解法】第一步：28÷4=7（元）；第二步：9-7=2（元）。"
                  "单位为元；若写“28÷4=7元，9-7=2元”即可，思路用算式体现即可。"),
            {"title": title, "stem": title + ask, "fields": [_field("answer", ask, title + ask)]})


def _tickets():
    text = ("8个小朋友玩1次滑梯要40元，滑梯的票价是多少元？"
            "秋千的票价比滑梯便宜2元，秋千的票价是多少元？")
    fields = [_field(k, k + "每人每次( )元", "", k + "每人每次({{slot}})元", "integer")
              for k in ("滑梯", "秋千")]
    fields.extend([_field("answer", "(1) " + text, text), _field("next", "(2) 再玩一次。", "再玩一次。")])
    return (_rule("【标准结果】滑梯票价每人每次5元，填入表格；秋千票价每人每次3元，填入表格。"
                  "【允许解法】滑梯：40÷8=5（元）；秋千：5-2=3（元）。"
                  "【关键要求】单位：元；两个票价都要填入表格对应括号内。"),
            {"title": "公园购票。", "fields": fields})


def _purchase():
    ask = "买了几个沙包？花了多少钱？"
    stem = "陈老师去玩具店买一些礼物，如果全买皮球，需要45元钱。她觉得价格有点高，就买了同样数量的沙包。陈老师" + ask
    field = _field("answer", "解答（写算式与答语）", "陈老师" + ask + "（皮球9元/个，沙包6元/个）")
    return (_rule("【标准结果】45÷9=5（个），买5个沙包；6×5=30（元），花了30元。"
                  "【多种允许的正确列式解法】个数：45÷9=5；钱数：6×5=30 或 45-45÷9×3 等合理列式，结果正确即可。"
                  "【必要单位或关键要求】乘法列式须每份数在前（6×5），个数单位“个”、钱数单位“元”；答案为5个、30元。"),
            {"title": "陈老师去玩具店买一些礼物……" + ask, "stem": stem, "fields": [field]})


def _diagrams():
    fields = []
    for name in ("1号展厅", "2号展厅"):
        fields.append(_field(name, name + "照片数（写算式）", name + "展出了几张风景照片？用算式表示。"))
        fields.append(_field(name + "另", name + "照片数（或写另一种算式）", name + "：或写出另一种算式。", "或{{slot}}"))
    question = {"title": "下面两个展厅分别展出了几张风景照片？用算式表示。", "fields": fields, "layout_cols": 2}
    end = "【关键要求】乘法每份数在前、份数在后，单位：张。"
    rows = _rule("【标准结果】1号展厅共14张。【数图核对】顶层4张，下面2行每行5张，4+5+5=14。"
                 "【允许解法】5×2+4=14、4+5×2=14、4+5+5=14；也可按列数：每列2张的有1列、每列3张的有4列，"
                 "2×1+3×4=14；或5×3-1=14（补满3行再减去缺的1张）。其他合理分块、按行或按列计数、"
                 "平移重排等价列式且结果14正确即可。" + end, "1号展厅", "1号展厅另")
    tiers = _rule("【标准结果】2号展厅共15张。【数图核对】金字塔形三层：顶层1张、中层5张、底层9张，1+5+9=15。"
                  "【允许解法】1+5+9=15、9+5+1=15；按列数：中间列3张、左右相邻4列各2张、最外4列各1张，"
                  "3+2+2+2+2+1+1+1+1=15；也可平移重排：把底层最外4张移到顶层，三行变为5、5、5，5×3=15。"
                  "其他合理分块计数等价列式且结果15正确即可。" + end, "2号展厅", "2号展厅另")
    return rows, tiers, question


class MultiAnswersTests(unittest.TestCase):
    def test_sharing_both_steps_and_units_or_confirming_conclusions(self):
        rule = project_multi(*_sharing())
        for answer in ("8×3=24（颗）\n24÷4=6颗", "８ x ３＝２４颗 ２４÷４＝６颗", "(1)8×3=24颗；(2)24÷4=6颗",
                       "第一步:8×3=24颗，第二步:24÷4=6颗。", "8×3=24（kē）；24÷4=6颗",
                       "8×3=24；24÷4=6。答：3袋葡萄有24颗，每名学生分到6颗。",
                       "8×3=24颗，24÷4=6，答：每人分到6颗。"):
            with self.subTest(answer=answer):
                self.assertEqual(judge(rule, [answer]), [("correct", "equation_match")])
        self.assertEqual(judge(rule, ["3×8=24颗；24÷4=6颗"]), [("incorrect", "factor_order")])
        self.assertEqual(judge(rule, ["8×3=24颗；24÷4=8颗"]), [("incorrect", "equation_mismatch")])

    def test_no_completion_and_no_credit_for_unrelated_or_contradictory_work(self):
        rule = project_multi(*_sharing())
        for answer in ("", "24颗，6颗", "8×3=24颗", "8×3=24；24÷4=6", "8×3=24颗；24÷4=6元",
                       "8×3=24颗；24÷4=6颗。答：共有24颗，每人7颗。",
                       "8×3=24颗；24÷4=6颗。答：每人没有分到6颗。",
                       "24÷4=6颗；8×3=24颗", "4×6=24颗；24÷4=6颗", "8×3=24颗；12÷2=6颗",
                       "8×3=2 4颗；24÷4=6颗", "8×³=24颗；24÷4=6颗", "8×3=24颗；24÷4=6颗；1=1",
                       "8×3=24颗；24÷4=6颗？", "8×3=24颗；24÷=6颗", None):
            with self.subTest(answer=answer):
                self.assertEqual(judge(rule, [answer])[0][0], "uncertain")

    def test_prices_order_and_units(self):
        rule = project_multi(*_discount())
        self.assertEqual(judge(rule, ["28÷4=7元 9−7=2元"])[0][0], "correct")
        self.assertEqual(judge(rule, ["28÷4=7（元）9-7=2元 答：现在每瓶牛奶7元，每瓶比原来便宜2元。"])[0][0],
                         "correct")
        self.assertEqual(judge(rule, ["28÷4=7瓶 9-7=2元"])[0][1], "check_unit")
        self.assertEqual(judge(rule, ["28÷4=7元 7-9=2元"])[0][0], "uncertain")

    def test_table_has_its_own_fields_and_ownership(self):
        source, question = _tickets()
        rule = project_multi(source, question)
        self.assertEqual(rule["field_ids"], ["answer"])
        self.assertEqual(rule["required_numbers"], {"滑梯": 5, "秋千": 3})
        self.assertTrue(all(type(n) is int for n in rule["required_numbers"].values()))
        self.assertIn("表格外", rule["position_hints"][0])
        self.assertEqual(judge(rule, ["滑梯：40÷8=5元；秋千：5-2=3元"])[0][0], "correct")
        for literal in ("5，3", "秋千：40÷8=5元；滑梯：5-2=3元", "5；3；40÷8=5元；5-2=3元"):
            self.assertEqual(judge(rule, [literal])[0][0], "uncertain")
        question["fields"][0], question["fields"][1] = question["fields"][1], question["fields"][0]
        self.assertIsNone(project_multi(source, question))

    def test_table_links_only_the_two_named_integer_slots_not_neighbouring_answers(self):
        source, question = _tickets()
        for f, fid in zip(question["fields"], ("price_z", "price_a", "answer", "extra"), strict=True):
            f["field_id"] = fid
        projected = project_multi(source, question)
        self.assertEqual(projected["required_numbers"], {"price_z": 5, "price_a": 3})
        for index in (0, 1):
            for change in ({"slot_kind": "choice"}, {"display_template": "票价({{slot}})元"},
                           {"prompt_label": "每人每次()元"}, {"question_text": "请填写每两次的票价。"},
                           {"field_id": "extra"}, {"response_mode": "drawing"}):
                bad = deepcopy(question)
                bad["fields"][index].update(change)
                self.assertIsNone(project_multi(source, bad))
        for before, after in (("8个小朋友", "4个小朋友"), ("玩1次", "玩2次"), ("便宜2元", "便宜1元")):
            bad = deepcopy(question)
            for key in ("prompt_label", "question_text"):
                bad["fields"][2][key] = bad["fields"][2][key].replace(before, after)
            self.assertIsNone(project_multi(source, bad))
        for other in (_purchase, _sharing, _discount):
            self.assertNotIn("required_numbers", project_multi(*other()))

    def test_equal_count_and_two_methods_for_final_price(self):
        rule = project_multi(*_purchase())
        for answer in ("45÷9=5个，6×5=30元", "45÷9=5个\n45-45÷9×3=30元",
                       "45÷9=5；6×5=30 答：陈老师买了5个沙包，花了30元。"):
            self.assertEqual(judge(rule, [answer])[0][0], "correct")
        self.assertEqual(judge(rule, ["45÷9=5个，5×6=30元"])[0][1], "factor_order")
        self.assertEqual(judge(rule, ["45÷9=5个，45-15=30元"])[0][0], "uncertain")
        self.assertEqual(judge(rule, ["45÷9=5元，6×5=30个"])[0][1], "check_unit")

    def test_separate_alternative_lines_cannot_borrow_or_repeat(self):
        rows, tiers, question = _diagrams()
        a = project_multi(rows, question)
        b = project_multi(tiers, question)
        self.assertEqual([v for v, _ in judge(a, ["5×2+4=14张", "5×3-1=14张"])], ["correct"] * 2)
        self.assertEqual([v for v, _ in judge(b, ["3+2+2+2+2+1+1+1+1=15张", "5×3=15张"])], ["correct"] * 2)
        self.assertEqual([v for v, _ in judge(a, ["5×2+4=14张", "2×1+3×4=13张"])], ["correct", "incorrect"])
        for other in ("5×2+4=14(张)", "", "5×3-1=14", "12+2=14张", "2×5+4=14张", "5×3-1=14张；4+5+5=14张"):
            self.assertEqual([v for v, _ in judge(a, ["5×2+4=14张", other])], ["correct", "uncertain"])
        self.assertEqual([v for v, _ in judge(b, ["1+5+9=15", "9+5+1=15张"])], ["uncertain", "correct"])
        self.assertEqual([v for v, _ in judge(a, ["5×2+4=14张"])], ["uncertain"] * 2)

    def test_inconsistent_diagrams_or_unproven_examples_do_not_project(self):
        rows, tiers, question = _diagrams()
        for r, a, b in ((rows, "下面2行", "下面3行"), (rows, "5×2+4", "2×5+4"), (rows, "缺的1张", "缺的2张"),
                        (rows, "2×1+3×4", "2×4+3×2"), (tiers, "1+5+9", "2+5+8"), (tiers, "最外4张", "最外3张"),
                        (tiers, "左右相邻4列", "左右相邻3列")):
            self.assertIsNone(project_multi({**r, "basis": r["basis"].replace(a, b)}, question))
        self.assertIsNone(project_multi({**rows, "field_ids": tiers["field_ids"]}, question))
        self.assertIsNone(project_multi({**rows, "field_ids": list(reversed(rows["field_ids"]))}, question))
        question["fields"][1]["display_template"] = "{{slot}}"
        self.assertIsNone(project_multi(rows, question))

    def test_reject_inconsistent_facts_and_changed_requirements(self):
        for create, a, b in ((_sharing, "8×3", "3×8"), (_discount, "9-7", "10-8"),
                             (_tickets, "5-2", "6-3"), (_purchase, "45-45÷9×3", "45-45÷9×4")):
            rule, q = create()
            before = deepcopy((rule, q))
            projection = project_multi(rule, q)
            self.assertEqual(projection["kind"], "worked_solution")
            self.assertEqual(len(projection["position_hints"]), len(rule["field_ids"]))
            self.assertNotRegex("".join(projection["position_hints"]), "[=+÷×]")
            self.assertEqual((rule, q), before)
            self.assertIsNone(project_multi({**rule, "basis": rule["basis"].replace(a, b)}, q))
            self.assertIsNone(project_multi({**rule, "basis": rule["basis"] + "还要画图。"}, q))
            self.assertIsNone(project_multi({**rule, "requires_solution": False}, q))
            self.assertIsNone(project_multi(rule, {**q, "response_mode": "drawing"}))
            selected = next(f for f in q["fields"] if f["field_id"] == "answer")
            selected["question_text"] += "必须画图。"
            self.assertIsNone(project_multi(rule, q))


if __name__ == "__main__":
    unittest.main()

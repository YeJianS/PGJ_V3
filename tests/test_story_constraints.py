"""Synthetic stories, with independent challenges to the roles of quantities and units."""

import unittest
from copy import deepcopy

from pgj.story_constraints import certify_story


def story(title, prompt, basis, *, stem="", body=None, template="{{slot}}", count=1):
    field = {"field_id": "work", "slot_kind": "open_question", "prompt_label": prompt,
             "question_text": body if body is not None else prompt}
    if template:
        field["display_template"] = template
    fields = [{"field_id": f"prior{i}"} for i in range(count-1)] + [field]
    question = {"title": "8. "+title, "stem": stem, "fields": fields}
    rule = {"kind": "open_question", "field_ids": ["work"], "ordered_factors": True,
            "requires_solution": True, "basis": basis}
    return rule, question, field


def shopping(quantity=True):
    title = "小红带了45元钱去买玩具。"
    if quantity:
        return story(title, "(2)如果先买了1把扇子，那么剩下的钱还可以买几盒积木？",
                     "【标准结果】先买1把扇子花9元，剩45-9=36（元），积木6元/盒，36÷6=6（盒）。"
                     "【允许解法】45-9=36，36÷6=6；或（45-9）÷6=6。"
                     "【关键要求】单位“盒”，先扣扇子9元再除以积木单价6元。", stem=title, count=2)
    return story(title, "(3)如果买了1盒积木和1辆小车后剩19元，那么1辆小车多少元？",
                 "【标准结果】剩19元，买1盒积木和1辆小车共花45-19=26（元），积木6元/盒，小车26-6=20（元）。"
                 "【允许解法】45-19=26，26-6=20；或45-6-19=20；或6+19=25，45-25=20。"
                 "【关键要求】单位“元”，小车单价20元/辆。", stem=title, count=3)


def cuts():
    title = "一段铁丝长2米，先剪下40厘米，再剪下65厘米。这段铁丝一共剪去多少厘米？"
    return story(title, "这段铁丝一共剪去多少厘米？",
                 "标准结果：105厘米。允许解法：40+65=105（厘米）、65+40=105（厘米）；"
                 "也可用2米=200厘米，200-（200-40-65）=105（厘米）。结果正确并注明“厘米”即可。", body=title)


def half():
    title = "一根绳子先剪去一半，又剪去6分米，最后还剩9分米。这根绳子原来有多长？"
    return story(title, "这根绳子原来有多长？",
                 "标准结果：30分米。允许解法：9+6=15（分米），15×2=30（分米）；"
                 "或（9+6）×2=30（分米）；或9+6=15（分米），15+15=30（分米）。"
                 "乘法表示2个15分米，应写15×2。", body=title, template=title+"{{slot}}")


def packages():
    return story("仓库有2名工人正在装苹果，有C，D两种箱子，C种箱子每箱能装8个，D种箱子每箱能装7个。",
                 "(2)小李用C种3箱、D种1箱", "C种每箱8个，3箱8×3=24个，再加D种1箱7个共31个，每份数在前。",
                 body="(2)小李用C种箱子装满了3箱，用D种箱子装满了1箱，共装了多少个？", template=None, count=2)


def discount():
    return story("买果汁问题。", "（2）买5瓶果汁要多少元？",
                 "买5瓶正好满5瓶，享受优惠，每瓶9-3=6（元），共30元。允许解法：6×5=30（元）、"
                 "（9-3）×5=30（元）、9×5=45（元），3×5=15（元），45-15=30（元）等，思路合理且结果30正确即可。"
                 "乘法必须每份数在前、份数在后（如6×5、3×5、9×5，不能写5×6、5×3、5×9），需带单位“元”。",
                 stem="果汁原价每瓶9元。现在买5瓶及以上，每瓶优惠3元。", count=2)


class StoryConstraintsTests(unittest.TestCase):
    def reject_change(self, example, key, old, new):
        rule, question, field = deepcopy(example)
        for name in key.split("+"):
            holder = rule if name == "basis" else question if name in ("title", "stem") else field
            self.assertIn(old, holder[name])
            holder[name] = holder[name].replace(old, new)
        self.assertIsNone(certify_story(rule, question, field), (key, old, new))

    def test_purchase_preserves_currency_and_quantity_as_distinct_units(self):
        source = shopping()
        original = deepcopy(source)
        out = certify_story(*source)
        self.assertEqual((out["total"], out["unit"]), ("6", "盒"))
        self.assertEqual(out["method_units"], {"45-9=36": "元", "36÷6=6": "盒", "(45-9)÷6=6": "盒"})
        self.assertEqual(source, original)
        for key, old, new in [
            ("title+stem", "45元", "51元"), ("basis", "36（元）", "36（盒）"),
            ("title+stem", "带了", "没有"), ("title+stem", "带了", "约有"),
            ("question_text+prompt_label", "1把", "2把"), ("basis", "积木6元", "积木9元"),
            ("basis", "积木单价6元", "积木单价9元"), ("basis", "扣扇子", "扣积木"),
            ("basis", "36÷6=6；", "48÷8=6；"), ("basis", "单位“盒”", "单位“元”"),
        ]:
            self.reject_change(source, key, old, new)

    def test_balance_is_not_the_price(self):
        source = shopping(False)
        out = certify_story(*source)
        self.assertEqual((out["total"], out["unit"]), ("20", "元"))
        self.assertIn(["6+19=25", "45-25=20"], out["methods"])
        self.reject_change(source, "question_text+prompt_label", "剩19元", "剩18元")
        self.reject_change(source, "basis", "6+19=25", "7+18=25")
        self.reject_change(source, "basis", "20元/辆", "20元/盒")
        self.reject_change(source, "question_text+prompt_label", "1辆小车多少元", "1盒积木多少元")

    def test_length_checks_both_cut_amounts_conversion_and_the_actual_question(self):
        source = cuts()
        out = certify_story(*source)
        self.assertEqual((out["total"], out["unit"]), ("105", "厘米"))
        self.assertEqual(out["methods"][-1], ["200-(200-40-65)=105"])
        self.reject_change(source, "basis", "2米=200", "2米=20")
        self.reject_change(source, "title+question_text", "40厘米", "42厘米")
        self.reject_change(source, "title+question_text+prompt_label", "一共剪去", "还剩")
        self.reject_change(source, "title+question_text+prompt_label", "多少厘米", "多少分米")
        self.reject_change(source, "basis", "40+65=105", "35+70=105")
        rule, q, f = source
        for obj, name in [(q, "title"), (f, "question_text")]:
            obj[name] = obj[name].replace("长2米", "长1米")
        rule["basis"] = rule["basis"].replace("2米", "1米").replace("200", "100")
        self.assertIsNone(certify_story(rule, q, f))

    def test_half_requires_the_right_operation_order_and_result(self):
        source = half()
        out = certify_story(*source)
        self.assertIn(["9+6=15", "15×2=30"], out["methods"])
        self.assertEqual((out["total"], out["unit"]), ("30", "分米"))
        self.reject_change(source, "title+question_text+display_template", "一半", "三分之一")
        self.reject_change(source, "title+question_text+display_template", "6分米", "6米")
        self.reject_change(source, "basis", "15×2", "2×15")
        self.reject_change(source, "basis", "9+6=15", "12+3=15")
        self.reject_change(source, "basis", "15×2=30", "5×6=30")
        source[1]["stem"] = "可以先画一画图，再计算哦！"
        self.assertIsNotNone(certify_story(*source))
        source[1]["stem"] = "请先画一画图，再计算哦！"
        self.assertIsNone(certify_story(*source))

    def test_named_package_capacity_count_and_output_unit_are_bound(self):
        source = packages()
        self.assertEqual(certify_story(*source)["methods"], [["8×3=24", "24+7=31"], ["8×3+7=31"]])
        self.reject_change(source, "title", "8个", "9个")
        self.reject_change(source, "question_text", "装满了", "装了")
        self.reject_change(source, "question_text", "多少个", "多少箱")
        self.reject_change(source, "prompt_label", "3箱", "4箱")
        self.reject_change(source, "basis", "8×3", "3×8")
        self.reject_change(source, "basis", "D种", "C种")

    def test_discount_threshold_and_all_intermediate_totals(self):
        source = discount()
        out = certify_story(*source)
        self.assertEqual((out["total"], out["unit"]), ("30", "元"))
        self.assertIn(["9-3=6", "6×5=30"], out["methods"])
        self.assertIn(["9×5=45", "3×5=15", "45-15=30"], out["methods"])
        for key, old, new in [
            ("stem", "5瓶及以上", "6瓶及以上"), ("stem", "优惠3元", "优惠4元"), ("basis", "正好满5瓶", "正好满4瓶"),
            ("basis", "9×5=45", "3×15=45"), ("basis", "3×5=15", "5×3=15"),
            ("basis", "不能写5×6", "不能写6×5"), ("question_text+prompt_label", "5瓶", "6瓶"),
        ]:
            self.reject_change(source, key, old, new)

    def test_unsupported_requirements_and_malformed_inputs_never_fall_back_to_the_total(self):
        for source in [shopping(), shopping(False), cuts(), half(), discount(), packages()]:
            rule, question, field = source
            for suffix in ("还要列竖式。", "或5+5=10。", "答案不唯一。", "必须画图。", "仅用加法。"):
                self.assertIsNone(certify_story({**rule, "basis": rule["basis"]+suffix}, question, field))
                self.assertIsNone(certify_story(rule, {**question, "title": question["title"]+suffix}, field))
            for change in [{"field_ids": ["other"]}, {"kind": "skip"}, {"requires_solution": False},
                           {"ordered_factors": False}, {"accepted": ["1"]}, {"basis": None}]:
                self.assertIsNone(certify_story({**rule, **change}, question, field))
            self.assertIsNone(certify_story(rule, {**question, "fields": [field, field]}, field))
            self.assertIsNone(certify_story(rule, {**question, "response_mode": "draw"}, field))
            self.assertIsNone(certify_story(rule, {**question, "fields": None}, field))


if __name__ == "__main__":
    unittest.main()

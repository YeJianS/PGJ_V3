"""New quantities, subjects and settings for every reviewed short-proof structure."""

import unittest
from copy import deepcopy

from pgj.reasoning_answers import KIND, judge, project_reasoning


def task(title, label, basis, *, text="", stem="", template="{{slot}}", solution=True):
    rule = {"rule_id": "work", "kind": "open_question", "field_ids": ["response"], "basis": basis,
            "requires_solution": solution, "ordered_factors": solution}
    question = {"title": "19. " + title, "stem": stem, "fields": [
        {"field_id": "response", "slot_kind": "open_question", "prompt_label": label,
         "display_template": template, "question_text": text}]}
    return rule, question


def triangle():
    title = "量一量左面三角形三条边的长度，你发现了什么？"
    return task(title, "我的发现：（ ）",
                "本题是测量操作题，无唯一固定数值。用量尺量得三条边长度都相等（4厘米，以实际测量为准），"
                "发现：这是一个等边三角形，三条边一样长。只要答出“三条边相等/这是等边三角形”即可，无需列式计算。",
                stem=title, solution=False, template="({{slot}})")


def tickets():
    title = "叔叔带云云（身高1米9厘米）和贝贝（身高1米32厘米）一起去公园玩。叔叔准备用42元钱买门票，够吗？"
    return task(title, "解答：",
                "【标准结果】云云身高1米9厘米≤1米25厘米免费，只需买成人票1张和贝贝儿童票1张：25+11=36（元），"
                "36<42，42元够。【多种允许的正确列式解法】25+11=36（元）；或25+11×1=36（元）等，"
                "结果36元且与42元比较得出“够”即可。【关键要求】云云（1米9厘米）免费，不能计入票价；单位为元，比较36与42说明够。",
                text=title, stem=title)


def route():
    return task("根据信息找位置。", "小林从车站到公园的路线和路程",
                "向南90米后再向东70米；或答向东70米后再向南90米均可。只要围绕向南90米与向东70米即可。"
                "还要回答一共走了160米，或者列式90+70=160（米），只要算出160米即可。",
                text="（4）小林从车站到公园应该怎么走？走了多少米？")


def ice():
    prompt = "要把这些钱都用完，小芳还可以选择买哪种雪糕？可以买几支？"
    return task("小芳带的钱正好可以买4支西瓜雪糕。" + prompt, "还可以选择买哪种雪糕、买几支",
                "小芳有24元（4×6），选能正好用完的雪糕种类并列式算支数并答语；"
                "参考答案为④8元/支买3支，其他能整除的合理选择亦可", text=prompt, template="")


def ride():
    text = "小松和小禾花了同样多的钱玩了不同的项目，已知小松玩了3次秋千，小禾玩了什么项目？玩了几次？"
    return task("公园购票。", "(5) " + text,
                "【标准结果】小松3次秋千花 8×3=24（元），小禾玩了轮船，玩了4次（6×4=24元，花钱同样多24元）。"
                "【允许解法】先求小松花的钱：8×3=24（元）；再验证小禾：轮船6元一次，6×4=24（元）；"
                "验证转椅5元：24÷5不能正好整除，排除；转椅5×4=20≠24，排除。"
                "【关键要求】乘法列式必须每份数（单价）在前、次数（份数）在后，即只能写 8×3=24、6×4=24，"
                "严禁写 3×8、4×6；答案：小禾玩了轮船，玩了4次。", text=text)


def packing():
    label = "最多可以包装成多少个这样的礼袋？"
    start = "一共有28支红铅笔、30支蓝铅笔，" + label
    end = "每袋放7支红铅笔、6支蓝铅笔。"
    return task("铅笔包装问题。", label,
                "最多包装成4袋。允许解法：①28÷7=4（袋），30÷6=5（袋），4＜5，红铅笔只够装4袋，故最多4袋；"
                "②验证法：装4袋需红7×4=28（支）正好用完，需蓝6×4=24（支）＜30（支）够用；"
                "装5袋需红7×5=35（支）＞28（支）不够，故最多4袋。关键：红铅笔是限制因素，单位为“袋”，答案必须是4。"
                "乘法列式必须每份数在前（如7×4、6×4、7×5），不得写成4×7、4×6、5×7。",
                stem=start + end, text=start + "（" + end + "）")


def minimum():
    label = "如果△有12个，那么□最少有多少个？"
    stem = "△△□□□△△□□□……按这样的规律排列，" + label
    return task("按规律排列问题。", label,
                "□最少有15个。允许解法：把△△□□□看作一组，12÷2=6（组△）；因为求“最少”，"
                "最后一组△△后面可以不再排□，所以□只有6-1=5（组），列式3×5=15（个）；也可用连加3+3+3+3+3=15（个）。"
                "关键要求：必须说明“最少”即末尾一组的△△后面不排□；乘法只能写3×5=15（每组3个在前、5组在后），写5×3=15不得分。",
                stem=stem, text=stem)


def classification():
    text = "（3）根据上面的分类结果，将“餐具”继续分，你会怎样分？"
    return task("将下面的用品分类。", "餐具的进一步分类方法",
                "餐具共4个：铁勺、钢叉、铝勺、玻璃杯。可继续按材质分为金属制品3个和玻璃制品1个；"
                "也可按形态分为勺/叉3个、杯类1个。其他分类只要类别清楚、每类数量与图中物品对应且总数为4即可。",
                text=text, template=text + "{{slot}}", solution=False)


def ask(two=False):
    expr = "7×2+3" if two else "7+3"
    work = expr + ("=17(个)" if two else "=10(个)")
    name = work + " 问题："
    stem = "阿姨买了2袋雪梨和1袋橘子，雪梨每袋7个，橘子每袋3个。小禾根据这些信息列出了下面两个算式，写一写这两个算式能解决的问题。"
    return task("写出算式能解决的问题", name,
                f"开放提问，答案不唯一。{work}解决的问题应为：{2 if two else 1}袋雪梨和1袋橘子一共有多少个？"
                f"（只要能用{expr}列式解决的合理问题均给分）", stem=stem, text=work + "，写一写这个算式能解决的问题。",
                template=name + "{{slot}}", solution=False)


def measurement_name():
    return task("估一估，量一量。", "测量的量",
                "开放填写。可选择大门宽、操场长、窗台高等便于估计和测量的对象；例如填写“操场长”。",
                text="填写自己选择的测量对象", template="测量的量：({{slot}})", solution=False)


class ReasoningAnswerTests(unittest.TestCase):
    def cases(self, sample, *, correct=(), incorrect=(), uncertain=()):
        rule, question = sample
        original = deepcopy(sample)
        p = project_reasoning(rule, question)
        self.assertIsNotNone(p)
        self.assertEqual(sample, original)
        self.assertEqual(p["kind"], KIND)
        self.assertEqual(p["field_ids"], ["response"])
        self.assertNotRegex(p["position_hint"], r"[×+÷=]|等边|够|轮船|④|金属|雪梨|礼袋|叔叔|小林")
        for status, examples in (("correct", correct), ("incorrect", incorrect), ("uncertain", uncertain)):
            for literal in examples:
                with self.subTest(literal=literal):
                    self.assertEqual(judge(p, literal)[0], status)
        for literal in correct:
            self.assertEqual(judge(p, literal + "。另有不同意见。")[0], "uncertain")
        return p

    def test_recognizes_the_discovery_without_claiming_to_measure_a_photo(self):
        self.cases(triangle(),
                   correct=["这是一个等边三角形。", "我发现三条边一样长，所以是正三角形。", "这个三角形的3条边长度都相等",
                            "等边三角形的三条边相等", "三条边一样长所以是等边三角形"],
                   incorrect=["三边不相等", "这不是等边三角形"],
                   uncertain=["4厘米", "三边都长8厘米", "两条边相等", "等腰三角形", "三边一样长，不是等边三角形"])

    def test_ticket_cost_must_include_exactly_one_paid_child_and_a_real_comparison(self):
        self.cases(tickets(),
                   correct=["25+11=36（元）\n36<42", "１１＋２５＝３６元 42＞36，够了", "25+11×1=36元＜42元，42元够。",
                            "云云免费，25+11=36元，36元小于42元。答：够。"],
                   incorrect=["25+11×2=47元，47>42，不够", "25+11=36元，36＞42", "25+11=36元，36<42，不够",
                              "25+11=37元，37<42，够"],
                   uncertain=["够", "42元够", "36<42", "25+11=36元", "25+11=36，36<42", "25+11=36角，36<42",
                              "25+11=36元，够", "25+11=36元，36<47", "24+12=36元，36<42", "25+11=3636<42"])

    def test_route_requires_both_direction_distance_pairs_as_well_as_total(self):
        self.cases(route(),
                   correct=["向南90米后再向东70米，一共走了160米", "小林从车站出发，先往东走70米，然后向南走90米。70+90=160（米）",
                            "往南90m，向东70m，一共要走160m"],
                   incorrect=["向东90米，向南70米，160米", "向南90米，向东70米，150米", "向北90米向东70米，90+70=160米"],
                   uncertain=["90+70=160米", "向东再向南，共160米", "向东70米再向南90米", "向东70米向南90米，共160千米"])

    def test_open_choice_accepts_only_a_proved_option_and_calculation(self):
        self.cases(ice(), correct=["6×4=24元，24÷8=3（支）。选④，买3支。", "④：24÷8=3支", "8×3=24元，买④号雪糕3支"],
                   uncertain=["④3支", "24÷8=3支", "选②，24÷4=6支", "24÷8=3支，选④，6支", "④，3×8=24元，3支",
                              "4×6=24元，24÷8=3支，④"])

    def test_equal_expenditure_needs_the_activity_and_count(self):
        self.cases(ride(),
                   correct=["8×3=24（元），6×4=24（元）。小禾玩了轮船，玩了4次。", "8×3=24元，24÷6=4次，轮船",
                            "8×3=24元，6×4=24元，轮船玩4次"],
                   incorrect=["3×8=24元，24÷6=4次，轮船", "8×3=24元，4×6=24元，轮船4次"],
                   uncertain=["8×3=24元，24÷6=4次", "轮船4次", "8×3=24元，6×4=24元，轮船",
                              "8×3=24元，24÷6=4次，转椅", "8×3=24元，24÷6=4次，轮船3次"])

    def test_both_stocks_must_be_checked_for_a_maximum(self):
        enough = "7×4=28支，6×4=24支＜30支，7×5=35支＞28支"
        self.cases(packing(),
                   correct=["红：28÷7=4袋。蓝：30÷6=5袋。4<5，所以最多4袋", enough + "，4袋。",
                            "30÷6=5袋，28÷7=4袋，答：最多可以包装成4个这样的礼袋"],
                   incorrect=["28÷7=4袋，30÷6=5袋，最多5袋", enough.replace("6×4", "4×6") + "，4袋"],
                   uncertain=["最多4袋", "28÷7=4袋，4袋", "28÷7=4袋，30÷6=5袋", enough, enough.replace("＜30支", "") +
                              "，4袋", enough + "，5袋，4袋", "7×4=28支，6×4=24支，最多4袋", "28÷7=4个，30÷6=5个，4袋"])

    def test_minimum_needs_an_explanation_of_the_last_group(self):
        calculation = "12÷2=6（组△），6−1=5（组），3×5=15（个）"
        why = "最后一组△△后面可以不再排□"
        self.cases(minimum(), correct=[calculation + "，" + why, "3+3+3+3+3=15个，末尾一组不排□。"],
                   incorrect=[calculation.replace("3×5", "5×3") + "，" + why],
                   uncertain=[calculation, calculation + "，最后一组还要排□", "15个", why, "3+3+3+3+3=15个"])

    def test_classification_checks_each_count_and_keeps_other_categories_open(self):
        self.cases(classification(),
                   correct=["按材质分为金属制品3个和玻璃制品1个", "玻璃1个，金属3个", "按形态分：勺/叉3个、杯类1个"],
                   incorrect=["金属1个，玻璃3个"],
                   uncertain=["有4个", "金属3个，金属3个", "按用途分：餐具2个、用具2个", "金属3个，玻璃",
                              "按形态分为金属3个和玻璃1个"])

    def test_open_questions_require_objects_quantities_and_the_correct_operation(self):
        first, second = "一袋雪梨和一袋橘子一共有多少个？", "1袋橘子与两袋雪梨共有几个？"
        self.cases(ask(), correct=[first], uncertain=[second, "10个", "7+3=10", "一袋雪梨比一袋橘子多几个？"])
        self.cases(ask(True), correct=[second], uncertain=[first, "17个", "一共买了多少个水果？"])

    def test_measurement_name_accepts_only_explicit_examples_without_claiming_a_measurement(self):
        p = self.cases(measurement_name(), correct=["大门宽", "操场长", "窗台高"],
                       uncertain=["大门高", "走廊长", "操场", "操场长和窗台高", "操场长3米", "操场长？", "操场长\n4"])
        self.assertNotRegex(p["position_hint"], r"操场|大门|窗台")
        rule, q = measurement_name()
        for old, new in [("“操场长”", "“操场宽”"), ("大门宽", "窗台高"), ("大门宽", "大门3米"),
                         ("可选择", "不可以选择")]:
            self.assertIsNone(project_reasoning({**rule, "basis": rule["basis"].replace(old, new)}, q))
        q["fields"].append({**q["fields"][0], "field_id": "duplicate"})
        self.assertIsNone(project_reasoning(rule, q))

    def test_measurement_name_respects_approval_and_preserves_other_transcriptions(self):
        from pgj import independent_review, structured_answers
        from pgj.objective import objective_key
        from pgj.written_equations import KIND as VIEW

        rule, q = measurement_name()
        q["question_id"] = "row"
        key = {"grade": 2, "questions": [q], "rules": [rule], "status": "teacher_approved"}
        for i, name in enumerate(("自选对象估计( )米", "自选对象测量( )米", "自选对象测量( )厘米")):
            fid = f"quantity{i}"
            q["fields"].append({**q["fields"][0], "field_id": fid, "prompt_label": name})
            key["rules"].append({**rule, "rule_id": fid, "field_ids": [fid], "basis": "按实际测量填写。"})
        for change in ({"status": "draft"}, {"grade": 3}):
            self.assertEqual(objective_key({**key, **change})["rules"][0]["kind"], "skip")
        projected = objective_key(key)
        self.assertEqual([r["kind"] for r in projected["rules"]], [KIND, "skip", "skip", "skip"])
        prompt, ids = structured_answers.prompt(projected)
        self.assertEqual(ids, ["response"])
        self.assertNotRegex(prompt, r"操场|大门|窗台")
        for value, expected, review in (("大门宽", "correct", False), ("图书架高", "uncertain", True),
                                        ("4.3米", "uncertain", False), ("窗台高4米", "uncertain", False)):
            calls = [{"model": str(i), "view": VIEW, "field_ids": ids,
                      "readings": {"response": {"status": "written", "literal": value}}} for i in range(3)]
            result = structured_answers.grade(projected, calls)
            self.assertEqual(set(result), {"response"})
            self.assertEqual(result["response"]["literal"], value)
            self.assertEqual(result["response"]["verdict"], expected)
            pending = independent_review.pending(projected, result)
            self.assertEqual([item["student_transcription"] for item in pending], [value] if review else [])

    def test_no_projection_from_incomplete_or_changed_proofs(self):
        for factory in (tickets, triangle, route, ice, ride, packing, minimum, classification, ask, measurement_name):
            rule, q = factory()
            for change in ({"kind": "skip"}, {"field_ids": ["other"]}, {"field_ids": ["response", "other"]},
                           {"unit": "米"}, {"accepted": ["不符"]}, {"expected": 0},
                           {"requires_solution": not rule["requires_solution"]},
                           {"basis": rule["basis"] + "必须先画图。"}, {"basis": "允许答案不唯一。"}):
                self.assertIsNone(project_reasoning({**rule, **change}, q))
            for change in ({"title": "其他题"}, {"stem": "需要解释其他选择。"}, {"response_mode": "drawing"}):
                self.assertIsNone(project_reasoning(rule, {**q, **change}))
            for change in ({"prompt_label": "另一题"}, {"slot_kind": "skip"}, {"question_text": "额外条件"},
                           {"display_template": "画一画"}, {"response_mode": "drawing"}):
                modified = deepcopy(q)
                modified["fields"][0].update(change)
                self.assertIsNone(project_reasoning(rule, modified))
            p = project_reasoning(rule, q)
            for text in ("", "80", "涂改", None, "1" * 513):
                self.assertEqual(judge(p, text)[0], "uncertain")

    def test_derive_quantities_independently_of_the_answer_example(self):
        for factory, before, after in (
            (tickets, "1米25厘米", "1米35厘米"), (tickets, "36", "35"), (tickets, "云云身高", "贝贝身高"),
            (route, "160", "151"), (route, "东70米后", "北70米后"), (ice, "买3支", "买4支"),
            (ice, "4×6", "4×9"), (ride, "24", "21"), (ride, "5×4=20", "5×4=21"),
            (packing, "30÷6=5", "30÷6=4"), (packing, "4×7", "7×4"), (minimum, "6-1=5", "6-1=4"),
            (classification, "玻璃制品1个", "玻璃制品2个"), (classification, "钢叉", "铝勺"),
            (ask, "1袋橘子", "2袋橘子"), (ask, "7+3", "8+2"),
        ):
            rule, q = factory()
            self.assertIn(before, rule["basis"])
            self.assertIsNone(project_reasoning({**rule, "basis": rule["basis"].replace(before, after)}, q))

"""Synthetic reviewed pairs with different subjects, constants and row counts."""

import unittest
from copy import deepcopy

from pgj.number_relations import grade_relation, project_product_pairs, project_relation


def pair(basis, first="{{slot}}", second="{{slot}}"):
    rule = {"rule_id": "joint", "field_ids": ["left", "right"], "kind": "open_question",
            "requires_solution": False, "ordered_factors": False, "basis": basis}
    question = {"title": "填一填。", "fields": [
        {"field_id": "left", "display_template": first, "slot_kind": "integer"},
        {"field_id": "right", "display_template": second, "slot_kind": "integer"},
    ]}
    return rule, question


def division():
    question = {"title": "填一填。", "fields": [],
                "stem": "左列为 30 ÷ □ = □（共 3 行），右列为 20 ÷ □ = □（共 3 行），每行算式答案不唯一且不能重复。"}
    for row in range(1, 4):
        for col, n in (("A", 30), ("B", 20)):
            for role, template in [("除数", str(n) + "÷({{slot}})"), ("商", "=={{slot}}" + f"（第{row}个等号右边）")]:
                question["fields"].append({
                    "field_id": f"{col}{row}{role}",
                    "prompt_label": f"{n}÷___=___（第{row}组：{role}），仅抄此处的一个手写数字",
                    "display_template": template,
                })
    return {
        "field_ids": ["A1除数", "A1商"], "rule_id": "group", "kind": "open_question",
        "requires_solution": False,
        "basis": "开放数字作答，答案不唯一：本行的除数A1除数与商A1商应为正整数，二者乘积须等于已印刷的总数30；"
                 "示例不是唯一取值或固定行序，须将两格一起核对。",
    }, question


def product_row(chosen=False):
    """A different target, row name, table range and rule names from the live keys."""
    q = {"title": "21. 填算式。（得数相同，口诀不同）", "fields": []}
    if chosen:
        q["fields"].append({"field_id": "circle", "prompt_label": "第五行圆圈中自选的得数",
                            "display_template": "{{slot}}（自选得数）", "slot_kind": "open_question"})
        first = ("第五行圆圈内自选一个数，需存在两道口诀不同的乘法算式得数相等。"
                 "常用选择（限于已学的1～7口诀范围）：12（2×6=12 与 3×4=12）等；"
                 "所填两道算式积都等于圆圈内数且口诀不同即可。")
        second = "第三、四个乘数所组成的两道算式积须等于圆圈内自选的数，且两道算式口诀不同（如12：3×4 与 2×6）。"
    else:
        first = ("得数12的两道算式口诀不同：2×6=12（二六十二）与3×4=12（三四十二），"
                 "左右两个算式各填一道，顺序可互换；允许2×6与3×4的任意位置组合。")
        second = "两个算式须分别为 4×3=12 与 6×2=12，口诀不同即可，位置不限。"
    for name, ordinal in zip("abcd", "一二三四"):
        label = f"得数是{'该数' if chosen else '12'}的第{ordinal}个乘数"
        template = "{{slot}}×□" if name in "ac" else "□×{{slot}}"
        if name in "cd":
            label += "（另一算式）"
            template += "（另一算式）"
        else:
            template += "（得数为圆圈内自选数）" if chosen else "（与□×□得数同为12）"
        q["fields"].append({"field_id": name, "prompt_label": label, "display_template": template,
                            "slot_kind": "open_question"})
    base = {"kind": "open_question", "requires_solution": False, "ordered_factors": False}
    return q, [
        {**base, "rule_id": "head", "field_ids": (["circle"] if chosen else []) + ["a", "b"],
         "basis": "【标准结果】" + first},
        {**base, "rule_id": "tail", "field_ids": ["c", "d"], "basis": "【标准结果】同 head：" + second},
    ]


def grade_row(projected, values):
    ids = projected["head"]["field_ids"] + projected["tail"]["field_ids"]
    readings = dict(zip(ids, values, strict=True))
    return [grade_relation(rule, [readings[f] for f in rule["field_ids"]], readings=readings)[0]
            for rule in (projected["head"], projected["tail"])]


class ProductPairTests(unittest.TestCase):
    def test_preserves_reviewed_groups_and_accepts_permutations_of_two_distinct_facts(self):
        q, rules = product_row()
        original = deepcopy((q, rules))
        mixed = [{"rule_id": "outside", "kind": "skip", "field_ids": ["unrelated"]}, *reversed(rules)]
        p = project_product_pairs(q, mixed)
        self.assertEqual(set(p), {"head", "tail"})
        self.assertEqual((q, rules), original)
        for rule in rules:
            self.assertEqual(p[rule["rule_id"]]["field_ids"], rule["field_ids"])
            self.assertEqual(p[rule["rule_id"]]["kind"], "number_relation")
        for values in ("2634", "6243", "3462", "4326"):
            self.assertEqual(grade_row(p, values), ["correct", "correct"])
        self.assertEqual(grade_row(p, "2662"), ["uncertain", "uncertain"])
        self.assertEqual(grade_row(p, "4343"), ["uncertain", "uncertain"])
        self.assertEqual(grade_row(p, "6134"), ["incorrect", "correct"])
        self.assertEqual(grade_row(p, ["3", "4", "1", "12"]), ["correct", "incorrect"])
        self.assertEqual(grade_relation(p["tail"], ["6", "2"])[0], "uncertain")

    def test_student_chosen_product_is_not_limited_to_examples_or_inferred_from_factors(self):
        p = project_product_pairs(*product_row(chosen=True))
        for values in (["12", "3", "4", "2", "6"], "61632", "44122", "42241"):
            self.assertEqual(grade_row(p, values), ["correct", "correct"])
        self.assertEqual(grade_row(p, "62332"), ["uncertain", "uncertain"])
        self.assertEqual(grade_row(p, "64316"), ["incorrect", "correct"])
        self.assertEqual(grade_row(p, "63213"), ["correct", "incorrect"])
        self.assertEqual(grade_row(p, ["12", "1", "12", "3", "4"]), ["incorrect", "correct"])
        self.assertEqual(grade_row(p, "63426"), ["uncertain", "uncertain"])
        self.assertEqual(grade_row(p, "71733"), ["uncertain", "uncertain"])
        for index in range(5):
            for missing in ("", None, "6?", "3→2", "③", "2×3=6"):
                row = list("61632")
                row[index] = missing
                self.assertEqual(grade_row(p, row), ["uncertain", "uncertain"])
        self.assertEqual(grade_relation(p["head"], ["6", "1", "6"],
                                        readings={"circle": "4", "c": "3", "d": "2"})[0], "uncertain")
        self.assertEqual(grade_relation(p["head"], ["", "", ""]), ("uncertain", "required_blank"))

    def test_no_implicit_links_or_overrides_of_other_constraints(self):
        for chosen in (True, False):
            q, rules = product_row(chosen)
            for subset in (rules[:1], rules[1:], rules + [rules[0]],
                           rules + [{"rule_id": "skip", "kind": "skip", "field_ids": ["c"]}]):
                self.assertEqual(project_product_pairs(q, subset), {})
            for change in ({"title": "得数相同，口诀相同"}, {"stem": "只能用偶数。"}, {"response_mode": "draw"},
                           {"fields": list(reversed(q["fields"]))}, {"fields": q["fields"][1:]}):
                self.assertEqual(project_product_pairs({**q, **change}, rules), {})
            for change in ({"display_template": "□+{{slot}}"}, {"prompt_label": "其他题"},
                           {"response_mode": "drawing"}, {"slot_kind": "choice"}, {"question_text": "不能用1"}):
                changed = deepcopy(q)
                changed["fields"][-1].update(change)
                self.assertEqual(project_product_pairs(changed, rules), {})
            for index in (0, 1):
                for change in ({"kind": "skip"}, {"ordered_factors": True}, {"requires_solution": True},
                               {"unit": "只"}, {"basis": rules[index]["basis"] + "不允许交换。"}):
                    changed = deepcopy(rules)
                    changed[index].update(change)
                    self.assertEqual(project_product_pairs(q, changed), {})

    def test_conflicting_reviewed_facts_prevent_projection(self):
        for chosen, i, old, new in [
            (False, 0, "二六十二", "三四十二"), (False, 0, "得数12", "得数14"),
            (False, 0, "允许2×6", "允许2×7"), (False, 1, "4×3", "1×12"),
            (False, 1, "6×2", "4×3"), (False, 1, "同 head", "同 other"),
            (True, 0, "1～7", "1～5"), (True, 0, "2×6=12", "2×6=11"),
            (True, 0, "第五行", "第六行"), (True, 1, "3×4", "3×5"),
        ]:
            q, rules = product_row(chosen)
            self.assertIn(old, rules[i]["basis"])
            rules[i]["basis"] = rules[i]["basis"].replace(old, new)
            self.assertEqual(project_product_pairs(q, rules), {})


class NumberRelationTests(unittest.TestCase):
    def test_every_positive_factor_pair_is_eligible(self):
        rule, question = pair("开放填空：袋数与每袋球数均为正整数且乘积为36即可。", "分成({{slot}})袋", "每袋({{slot}})个")
        before = deepcopy((rule, question))
        projected = project_relation(rule, question)
        self.assertEqual((rule, question), before)
        self.assertEqual(projected["field_ids"], ["left", "right"])
        self.assertEqual(projected["kind"], "number_relation")
        for a in range(38):
            for b in range(38):
                verdict, _ = grade_relation(projected, [str(a), str(b)])
                self.assertEqual(verdict, "correct" if a * b == 36 else "incorrect")
        self.assertEqual(grade_relation(projected, ["３", "１２"]), ("correct", "relation_match"))

    def test_check_product_against_both_templates(self):
        rule, q = pair("两空相乘必须等于35。因数可换序，不单独用取值范围判分。",
                       "（{{slot}}）×___=5×7", "___×（{{slot}}）=5×7")
        p = project_relation(rule, q)
        for v in (["1", "35"], ["7", "5"], ["5", "7"]):
            self.assertEqual(grade_relation(p, v)[0], "correct")
        self.assertEqual(grade_relation(p, ["5", "8"]), ("incorrect", "relation_mismatch"))
        self.assertIsNone(project_relation({**rule, "basis": rule["basis"].replace("35", "36")}, q))
        for invalid in ["___×({{slot}})=7×5", "___+({{slot}})=5×7", "({{slot}})×___=5×7", ""]:
            q["fields"][1]["display_template"] = invalid
            self.assertIsNone(project_relation(rule, q))

    def test_offset_must_agree_with_declared_product(self):
        rule, q = pair("两数相乘再加16等于58，所以乘积必须是42。接受所有合乎等式的整数因数组合。",
                       "({{slot}})×___+16=58", "___×({{slot}})+16=58")
        p = project_relation(rule, q)
        self.assertEqual(grade_relation(p, ["21", "2"])[0], "correct")
        self.assertEqual(grade_relation(p, ["7", "6"])[0], "correct")
        self.assertEqual(grade_relation(p, ["7", "5"])[0], "incorrect")
        for value in ("16", "58", "42"):
            self.assertIsNone(project_relation({**rule, "basis": rule["basis"].replace(value, "17")}, q))

    def test_sum_and_ordered_difference(self):
        for sign, noun in [("＋", "两个数a、b"), ("−", "被减项因数a与减项因数b")]:
            with self.subTest(sign=sign):
                rule, q = pair(f"按空位顺序读{noun}；只要6×a{sign}6×b=6×7，即a{sign}b=7即可。不要求固定拆法。",
                               "6×7=6×{{slot}}" + sign + "6×□", "6×7=6×□" + sign + "6×{{slot}}")
                p = project_relation(rule, q)
                for a in range(16):
                    for b in range(16):
                        ok = (a + b == 7) if sign == "＋" else (a - b == 7)
                        self.assertEqual(grade_relation(p, [str(a), str(b)])[0], "correct" if ok else "incorrect")
                for old, new in [("6×b", "8×b"), ("b=7", "b=6"), ("6×7", "6×9"), ("即a"+sign, "即a×")]:
                    self.assertIsNone(project_relation({**rule, "basis": rule["basis"].replace(old, new)}, q))

    def test_specific_distinct_values_in_either_order(self):
        rule, q = pair("条件联动空（left、right）：两空分别填 5 和 8（顺序可互换，5、8 或 8、5 均对；"
                       "不可重复填同一个数，图中∠5和∠8均为90°直角）。")
        p = project_relation(rule, q)
        for values in [["5", "8"], ["8", "5"]]:
            self.assertEqual(grade_relation(p, values)[0], "correct")
        for values in [["8", "8"], ["5", "5"], ["5", "9"]]:
            self.assertEqual(grade_relation(p, values)[0], "incorrect")
        for old, new in [("left、right", "right、left"), ("8、5", "7、5"), ("90°", "70°"),
                         ("∠8", "∠6"), ("顺序可互换", "顺序不可互换")]:
            self.assertIsNone(project_relation({**rule, "basis": rule["basis"].replace(old, new)}, q))

    def test_division_checks_all_rows_without_treating_reversed_equations_as_duplicates(self):
        rule, q = division()
        projected = project_relation(rule, q)
        peer_values = {"A2除数": "6", "A2商": "5", "A3除数": "3", "A3商": "10", "B3除数": "5", "B3商": "6"}
        self.assertEqual(grade_relation(projected, ["5", "6"], readings=peer_values)[0], "correct")
        self.assertEqual(grade_relation(projected, ["1", "30"], readings=peer_values)[0], "correct")
        self.assertEqual(grade_relation(projected, ["3", "0"], readings=peer_values)[0], "incorrect")
        self.assertEqual(grade_relation(projected, ["3", "9"], readings=peer_values)[0], "incorrect")
        self.assertEqual(grade_relation(projected, ["6", "5"], readings=peer_values),
                         ("uncertain", "relation_duplicate"))
        self.assertEqual(grade_relation(projected, ["5", "6"]), ("uncertain", "relation_peers"))
        peer_values["A2除数"] = None
        self.assertEqual(grade_relation(projected, ["5", "6"], readings=peer_values)[0], "correct")
        self.assertEqual(grade_relation(projected, ["6", "5"], readings=peer_values)[0], "uncertain")
        peer_values["A2除数"] = ""
        self.assertEqual(grade_relation(projected, ["6", "5"], readings=peer_values)[0], "correct")

    def test_malformed_sibling_groups_do_not_erase_the_no_repeat_condition(self):
        rule, q = division()
        for old, new in [("30", "20"), ("共 3 行", "共 2 行"), ("每行", "且只能填非零偶数，每行")]:
            self.assertIsNone(project_relation(rule, {**q, "stem": q["stem"].replace(old, new)}))
        for old, new in [("30", "31"), ("A1除数", "A2除数"), ("正整数", "整数")]:
            self.assertIsNone(project_relation({**rule, "basis": rule["basis"].replace(old, new)}, q))
        for key, value in [("prompt_label", "未知"), ("display_template", "20÷{{slot}}"), ("field_id", None)]:
            changed = deepcopy(q)
            changed["fields"][4][key] = value
            self.assertIsNone(project_relation(rule, changed))
        self.assertIsNone(project_relation(rule, {**q, "fields": q["fields"][:4]}))

    def test_rejects_incomplete_ambiguous_or_conflicting_evidence(self):
        rule = project_relation(*pair("两数均为正整数且乘积为36。"))
        for reads in (["", ""], ["", "12"], ["3"], ["3", "12", "3"], ["3", None], ["3", "1 2"],
                      ["3", "十二"], ["3", "12个"], ["③", "12"], ["3", "12→10"], ["3", "12?"],
                      ["3", "012"], ["3", "1" * 5000], ["3", "6+6"], ["3", "11.9"]):
            self.assertEqual(grade_relation(rule, reads)[0], "uncertain")
        self.assertEqual(grade_relation(rule, ["3", "12"], readings={"left": None})[0], "uncertain")
        self.assertEqual(grade_relation(rule, ["3", "12"], readings={"right": "11"})[0], "uncertain")

    def test_extra_constraints_examples_and_unrelated_fields_stay_out(self):
        rule, q = pair("两数均为正整数且乘积为36。")
        for change in ({"kind": "skip"}, {"requires_solution": True}, {"ordered_factors": True}, {"unit": "米"},
                       {"basis": "举例：4×9=36。"}, {"basis": "条件联动空（left、right）：参考值为4、9，顺序可互换且不可重复。"},
                       {"basis": rule["basis"] + "必须是两个不同的数。"}, {"field_ids": ["left", "left"]},
                       {"field_ids": ["right", "left"]}, {"field_ids": ["left", "elsewhere"]}):
            self.assertIsNone(project_relation({**rule, **change}, q))
        for change in ({"title": "只填奇数"}, {"title": "两数不得重复"}, {"response_mode": "drawing"},
                       {"fields": []}, {"fields": [q["fields"][0], {"field_id": "other"}, q["fields"][1]]}):
            self.assertIsNone(project_relation(rule, {**q, **change}))
        for change in ({"slot_kind": "choice"}, {"response_mode": "draw"}, {"question_text": "另一题"}):
            fields = [{**q["fields"][0], **change}, q["fields"][1]]
            self.assertIsNone(project_relation(rule, {**q, "fields": fields}))

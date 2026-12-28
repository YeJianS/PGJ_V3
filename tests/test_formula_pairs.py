"""Synthetic multiplication stories and a number line with optional decompositions."""

import unittest
from copy import deepcopy

from pgj.formula_pairs import KIND, formula_hints, grade_formula, project_formula


def creative():
    rule = {"rule_id": "story", "kind": "open_question", "field_ids": ["work", "words"],
            "requires_solution": True, "ordered_factors": True,
            "basis": "自创一组乘法情境，算式乘积与所写口诀相符。"}
    q = {"title": "7. 一共有多少朵桃花？", "fields": [
        {"field_id": "other", "slot_kind": "choice"},
        {"field_id": "work", "slot_kind": "open_question", "prompt_label": "第(6)小题的完整乘法算式",
         "question_text": "(6) 我来创造：自己写一道用乘法求桃花总数的算式 □○□=□(朵)", "display_template": "{{slot}}"},
        {"field_id": "words", "slot_kind": "open_question", "prompt_label": "第(6)小题的口诀",
         "display_template": "口诀：{{slot}}"},
    ]}
    return rule, q


def axis():
    rule = {"rule_id": "steps", "kind": "open_question", "field_ids": ["line", "chant"],
            "requires_solution": False, "ordered_factors": False,
            "basis": "空数轴终点18，未指定每次跳几格。接受乘积18且与所填口诀匹配的整数组合，"
                     "如2×9、9×2。仅核算式与口诀，绘图不独立判分。"}
    q = {"title": "8. 画一画，并写出相应的乘法算式和所用的口诀。", "fields": [
        {"field_id": "line", "slot_kind": "open_question", "prompt_label": "乘法算式：",
         "question_text": "画一画，并写出相应的乘法算式（每格2，跳9次到18，即2×9=18）",
         "display_template": "{{slot}}○{{slot}}={{slot}}"},
        {"field_id": "chant", "slot_kind": "choice", "prompt_label": "口诀：", "display_template": "口诀：{{slot}}"},
        {"field_id": "drawing", "slot_kind": "skip", "prompt_label": "画一画（数轴跳格图，学生自画，不单独计分）",
         "display_template": "画一画：{{slot}}"},
    ]}
    return rule, q


_TABLE = (
    "一一得一",
    "一二得二 二二得四",
    "一三得三 二三得六 三三得九",
    "一四得四 二四得八 三四十二 四四十六",
    "一五得五 二五一十 三五十五 四五二十 五五二十五",
    "一六得六 二六十二 三六十八 四六二十四 五六三十 六六三十六",
    "一七得七 二七十四 三七二十一 四七二十八 五七三十五 六七四十二 七七四十九",
    "一八得八 二八十六 三八二十四 四八三十二 五八四十 六八四十八 七八五十六 八八六十四",
    "一九得九 二九十八 三九二十七 四九三十六 五九四十五 六九五十四 七九六十三 八九七十二 九九八十一",
)


class FormulaPairTests(unittest.TestCase):
    def test_full_table_with_every_ordered_equation_and_every_phrase(self):
        story = project_formula(*creative())
        line = project_formula(*axis())
        for a in range(1, 10):
            for b in range(1, 10):
                work = f"{a}×{b}={a*b}"
                for y, row in enumerate(_TABLE, 1):
                    for x, phrase in enumerate(row.split(), 1):
                        aligned = sorted((a, b)) == [x, y]
                        self.assertEqual(grade_formula(story, [work, phrase])[0], "correct" if aligned else "incorrect")
                        self.assertEqual(grade_formula(line, [work, phrase])[0],
                                         "correct" if aligned and a*b == 18 else "incorrect")

    def test_number_line_uses_endpoint_not_example_and_leaves_drawing_ungraded(self):
        rule, q = axis()
        original = deepcopy((rule, q))
        p = project_formula(rule, q)
        self.assertEqual(p["kind"], KIND)
        self.assertEqual((rule, q), original)
        self.assertEqual(p["field_ids"], ["line", "chant"])
        self.assertEqual(grade_formula(p, ["6×3=18", "三六十八"]), ("correct", "formula_match"))
        self.assertEqual(grade_formula(p, ["9×2=18", "三六十八"]), ("incorrect", "formula_mismatch"))
        self.assertEqual(grade_formula(p, ["7×3=21", "三七二十一"]), ("incorrect", "equation_mismatch"))
        self.assertEqual(len(formula_hints(p)), 2)
        for text in formula_hints(p):
            self.assertNotRegex(text, r"[0-9×]|每格|终点|示例|跳|口诀匹配")
        self.assertIsNone(project_formula({**rule, "kind": "skip", "field_ids": ["drawing"]}, q))

    def test_creative_requires_full_multiplication_and_matching_written_fact(self):
        p = project_formula(*creative())
        self.assertTrue(p["ordered_factors"])
        self.assertTrue(p["requires_solution"])
        self.assertIn("第(6)小题", formula_hints(p)[0])
        for work, phrase in [("３✕６＝１８", "三六十八"), ("6 x 3 = 18（朵）", "三六十八"),
                             ("6⊗3=18朵", "sān liù shí bā"), ("2×5=10", "二五yi十")]:
            self.assertEqual(grade_formula(p, [work, phrase])[0], "correct")
        for work, phrase in [("3×6=19", "三六十八"), ("3×6=18", "三六十九"), ("8+2=10", "二五一十"),
                             ("8÷2=4", "二二得四"), ("8×3=24", "四六二十四"), ("3×3=9", "三三得六")]:
            self.assertEqual(grade_formula(p, [work, phrase])[0], "incorrect")

    def test_ambiguous_partial_and_non_table_responses_stay_unresolved(self):
        p = project_formula(*creative())
        self.assertEqual(grade_formula(p, ["", ""]), ("uncertain", "required_blank"))
        for reads in ([], ["3×6=18"], ["3×6=18", "三六十八", "其他"], ["", "三六十八"], ["3×6=18", None]):
            self.assertEqual(grade_formula(p, reads)[0], "uncertain")
        for work in ("3×6", "18", "3×6=1 8", "3×□=18", "3×6=18米", "3×6=18?", "③×6=18", "3×6=18→18",
                     "3×6=18\n3×6=18", "3×6=018", "3×6=¹⁸", "1×18=18", "0×6=0"):
            self.assertEqual(grade_formula(p, [work, "三六十八"])[0], "uncertain")
        for phrase in ("", "三六", "六三十八", "三六十八?", "三六十□", "三六拾八", "三六18", "san liu shi ba?",
                       "三六十八→二九十八", "三六十八\n三六十八"):
            self.assertEqual(grade_formula(p, ["3×6=18", phrase])[0], "uncertain")

    def test_missing_drawing_marker_or_conflicting_number_line_rejects_projection(self):
        rule, q = axis()
        for old, new in (("终点18", "终点12"), ("乘积18", "乘积12"), ("如2×9", "如2×8"),
                         ("未指定", "指定"), ("绘图不独立判分", "绘图需另计分")):
            self.assertIsNone(project_formula({**rule, "basis": rule["basis"].replace(old, new)}, q))
        for change in ({"requires_solution": True}, {"ordered_factors": True}):
            self.assertIsNone(project_formula({**rule, **change}, q))
        self.assertIsNone(project_formula(rule, {**q, "fields": q["fields"][:2]}))
        for index, key, value in [(2, "slot_kind", "integer"), (2, "prompt_label", "其他跳过格"),
                                  (0, "question_text", ""), (0, "question_text", "画一画，并写出相应的乘法算式（每格2，跳8次到16，即2×8=16）")]:
            changed = deepcopy(q)
            changed["fields"][index][key] = value
            self.assertIsNone(project_formula(rule, changed))

    def test_no_transfer_between_unrelated_fields_or_unreviewed_constraints(self):
        for rule, q in (axis(), creative()):
            for change in ({"kind": "skip"}, {"field_ids": list(reversed(rule["field_ids"]))},
                           {"field_ids": ["a", "b"]}, {"ordered_factors": None}, {"unit": "米"},
                           {"basis": rule["basis"] + "必须写两道算式。"}, {"basis": "举例：2×6=12，二六十二。"}):
                self.assertIsNone(project_formula({**rule, **change}, q))
            for change in ({"title": "画出图形"}, {"stem": "只能用两位数。"}, {"response_mode": "drawing"},
                           {"fields": q["fields"][:1]}):
                self.assertIsNone(project_formula(rule, {**q, **change}))
            for index in rule["field_ids"]:
                for change in ({"slot_kind": "skip"}, {"response_mode": "drawing"}, {"prompt_label": "第(2)小题的口诀"},
                               {"display_template": "画图"}, {"question_text": "每件一律为3个"}):
                    changed = deepcopy(q)
                    next(f for f in changed["fields"] if f["field_id"] == index).update(change)
                    self.assertIsNone(project_formula(rule, changed))

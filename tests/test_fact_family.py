"""Synthetic three-row arrays with an independently read product."""

import unittest
from copy import deepcopy
from itertools import product

from pgj.fact_family import judge, project_family, verified_product


def _fixture(a=7, b=6):
    total = a * b
    ids = list("abcdefghi")
    texts = [f"根据圆点图（{a}列{b}行共{total}个）列式"] + ["根据圆点图列式"] * 8
    mul = ["{{slot}}×□=□", "□×{{slot}}=□", "□×□={{slot}}"]
    div = ["{{slot}}÷□=□", "□÷{{slot}}=□", "□÷□={{slot}}"]
    labels = ["□×□=□ 第一个乘数", "□×□=□ 第二个乘数", "□×□=□ 积"]
    divide = ["□÷□=□ 被除数", "□÷□=□ 除数", "□÷□=□ 商"]
    labels += divide + [s + "（第二道）" for s in divide]
    fields = [{"field_id": f, "slot_kind": "integer", "display_template": t, "prompt_label": label,
               "question_text": text} for f, t, label, text in zip(ids, mul + div * 2, labels, texts, strict=True)]
    question = {"title": "12. 看图列式计算。", "stem": "", "layout_cols": 1, "fields": fields}
    basis = f"同组乘除算式：因数{a}和{b}，积{total}；乘数可交换，两道除法顺序可交换且不得重复。"
    rules = [{"rule_id": name, "field_ids": list(group), "kind": "open_question", "basis": basis,
              "requires_solution": False, "ordered_factors": False}
             for name, group in (("times", "ab"), ("over", "def"), ("again", "ghi"))]
    rules.insert(1, {"rule_id": "anchor", "field_ids": ["c"], "kind": "integer",
                     "expected": total, "basis": f"{a}×{b}={total}"})
    return question, rules


def _answers(a=7, b=6, *, swap_mul=False, swap_div=False):
    total = a * b
    factors = [b, a] if swap_mul else [a, b]
    div = [[total, a, b], [total, b, a]]
    if swap_div:
        div.reverse()
    return dict(zip("abcdefghi", map(str, [*factors, total, *div[0], *div[1]]), strict=True))


def _evidence():
    rule = project_family(*_fixture())["times"]
    anchor = {"field_id": "c", "status": "written", "literal": "42", "verdict": "correct"}
    readings = _answers()
    calls = []
    for view, fields in (("page", "c"), ("written_equation", "abdefghi")):
        for reader in ("alpha", "beta", "gamma"):
            raw = {fid: {"status": "written", "literal": readings[fid]} for fid in fields}
            calls.append({"model": reader, "returned_model": reader, "view": view,
                          "field_ids": list(fields), "readings": raw, "output": {"fields": raw}})
    return rule, calls, anchor


class FactFamilyTests(unittest.TestCase):
    def assert_reviews_all(self, family, inputs):
        self.assertEqual(len(family), 3)
        for rule in family.values():
            self.assertEqual(judge(rule, inputs), [("uncertain", "check_solution")] * len(rule["field_ids"]))

    def test_accepts_both_independent_order_choices_without_regrading_product(self):
        for a, b in ((7, 6), (2, 9), (12, 11), (6, 1)):
            q, rules = _fixture(a, b)
            before = deepcopy((q, rules))
            result = project_family(q, list(reversed(rules)))
            self.assertEqual((q, rules), before)
            self.assertEqual(set(result), {"times", "over", "again"})
            self.assertEqual([f for r in result.values() for f in r["field_ids"]], list("abdefghi"))
            for mul, div in product((True, False), repeat=2):
                readings = _answers(a, b, swap_mul=mul, swap_div=div)
                for r in result.values():
                    self.assertEqual(r["family_ids"], list("abcdefghi"))
                    self.assertEqual(r["family_factors"], [a, b])
                    self.assertEqual(r["family_product"], a * b)
                    self.assertEqual(r["kind"], "fact_family")
                    self.assertEqual(len(r["position_hints"]), len(r["field_ids"]))
                    self.assertNotRegex("".join(r["position_hints"]), "[=×÷和积][0-9]")
                    self.assertEqual(judge(r, readings), [("correct", "equation_match")] * len(r["field_ids"]))

    def test_each_of_nine_boxes_requires_actual_unambiguous_handwriting(self):
        family = project_family(*_fixture())
        for fid in "abcdefghi":
            values = _answers()
            values.pop(fid)
            self.assert_reviews_all(family, values)
            for invalid in ("", " ", None, "0007", "4 2", "42个", "7×6=42", "②", "0", "17", True, 42):
                self.assert_reviews_all(family, {**values, fid: invalid})
        self.assertEqual(judge(family["times"], {**_answers(), "c": "４２"})[0][0], "correct")

    def test_duplicate_inverses_wrong_positions_and_a_different_true_family(self):
        family = project_family(*_fixture())
        for changes in ({"h": "7", "i": "6"}, {"e": "6", "f": "7"}, {"e": "6"}, {"a": "6"},
                        {"g": "6", "h": "42"}, {"c": "24"}, {"c": "24", "d": "24", "g": "24"}):
            self.assert_reviews_all(family, {**_answers(), **changes})
        self.assert_reviews_all(family, _answers(2, 21))
        self.assertEqual(project_family(*_fixture(5, 5)), {})

    def test_no_implicit_opt_in_partial_activation_or_overlapping_ownership(self):
        question, rules = _fixture()
        for i in range(4):
            changed = deepcopy(rules)
            changed[i]["kind"] = "skip"
            self.assertEqual(project_family(question, changed), {})
            self.assertEqual(project_family(question, rules[:i] + rules[i+1:]), {})
        extra = {"rule_id": "other", "kind": "skip", "field_ids": ["outside"]}
        self.assertEqual(len(project_family(question, [extra, *rules])), 3)
        self.assertEqual(project_family(question, [{**extra, "field_ids": ["b"]}, *rules]), {})
        self.assertEqual(project_family(question, [{**extra, "rule_id": "times"}, *rules]), {})
        for change in ({"requires_solution": True}, {"ordered_factors": True}, {"ordered_factors": 0},
                       {"basis": rules[0]["basis"] + "还要画图。"}, {"basis": ""}, {"field_ids": ["b", "a"]}):
            self.assertEqual(project_family(question, [{**rules[0], **change}, *rules[1:]]), {})

    def test_require_array_teacher_factors_and_existing_integer_to_agree(self):
        question, rules = _fixture()
        for change in ({"expected": 43}, {"expected": 42.0}, {"basis": "2×21=42"}, {"basis": "7×6=40"}):
            changed = deepcopy(rules)
            changed[1].update(change)
            self.assertEqual(project_family(question, changed), {})
        for change in (("7和6", "2和21"), ("积42", "积41"), ("且不得重复", ""), ("7和6", "7和7")):
            changed = [{**r, "basis": r["basis"].replace(*change)} for r in rules]
            self.assertEqual(project_family(question, changed), {})
        changed = deepcopy(rules)
        changed[0]["basis"] = rules[0]["basis"].replace("7和6", "6和7")
        self.assertEqual(project_family(question, changed), {})

    def test_verify_all_nine_labels_templates_and_field_order(self):
        q, rules = _fixture()
        for i in range(9):
            for change in ({"display_template": "{{slot}}"}, {"prompt_label": "□÷□=□"},
                           {"slot_kind": "choice"}, {"question_text": "根据其它图列式"},
                           {"response_mode": "drawing"}, {"field_id": "x"}):
                altered = deepcopy(q)
                altered["fields"][i].update(change)
                self.assertEqual(project_family(altered, rules), {})
        for change in ({"title": "看图列式计算。画出来。"}, {"layout_cols": 3}, {"stem": "只能按列计算。"},
                       {"fields": q["fields"][:-1]}, {"fields": q["fields"] + [{}]}):
            self.assertEqual(project_family({**q, **change}, rules), {})
        q["fields"][0]["question_text"] = "根据圆点图（2列21行共42个）列式"
        self.assertEqual(project_family(q, rules), {})

    def test_changed_or_incomplete_projection_never_grades_a_subset(self):
        r = project_family(*_fixture())["times"]
        for change in ({"family_ids": list("abbdefghi")}, {"family_ids": None}, {"family_factors": [6, 7]},
                       {"family_product": 32}, {"field_ids": ["a", "c"]}, {"kind": "skip"}):
            self.assertEqual(judge({**r, **change}, _answers()), [("uncertain", "check_solution")] * 2)

    def test_same_two_complete_readers_must_cover_product_and_other_boxes(self):
        rule, calls, anchor = _evidence()
        before = deepcopy((rule, calls, anchor))
        self.assertEqual(verified_product(rule, calls, anchor), "42")
        self.assertEqual((rule, calls, anchor), before)
        unclear = {"status": "unclear", "literal": ""}
        calls[0]["readings"]["c"] = unclear
        calls[3]["readings"]["d"] = unclear
        self.assertEqual(verified_product(rule, calls, anchor), "42")
        calls[3], calls[4] = calls[4], calls[3]
        self.assertEqual(verified_product(rule, calls, anchor), "42")
        calls[3]["model"] = calls[3]["returned_model"] = "alpha"
        calls[4]["model"] = calls[4]["returned_model"] = "beta"
        self.assertIsNone(verified_product(rule, calls, anchor))

    def test_any_conflicting_box_vetoes_link_even_after_majority_integer_vote(self):
        for fid in "abcdefghi":
            for raw in ({"status": "blank", "literal": ""}, {"status": "written", "literal": "43"},
                        {"status": "written", "literal": "4 2"}, {"status": "written", "literal": "□"},
                        {"status": "written", "literal": "42", "correction": "43"},
                        {"status": "unclear", "literal": "43"}):
                rule, calls, anchor = _evidence()
                calls[2 if fid == "c" else 5]["readings"][fid] = raw
                self.assertIsNone(verified_product(rule, calls, anchor))

    def test_conflicting_extra_evidence_untrusted_or_repeated_reader_cannot_replace_a_vote(self):
        rule, calls, anchor = _evidence()
        extra = {**deepcopy(calls[0]), "view": "check"}
        extra["readings"]["c"]["literal"] = "43"
        self.assertIsNone(verified_product(rule, calls + [extra], anchor))
        self.assertEqual(verified_product(rule, calls + [{**extra, "superseded": True}], anchor), "42")
        self.assertIsNone(verified_product(rule, calls[1:], anchor))
        self.assertIsNone(verified_product(rule, calls + [calls[2]], anchor))
        for pos in (0, 3):
            changed = deepcopy(calls)
            changed[pos]["returned_model"] = "beta"
            self.assertIsNone(verified_product(rule, changed, anchor))
        calls[1]["output"] = {"fields": {"c": {"status": "written", "literal": "43"}}}
        self.assertIsNone(verified_product(rule, calls, anchor))

    def test_unconfirmed_product_and_non_digit_product_do_not_prove_a_family(self):
        rule, calls, anchor = _evidence()
        for changes in ({"field_id": "f"}, {"status": "unclear"}, {"literal": "43"},
                        {"verdict": "uncertain"}, {"review_required": True}, {"correction": "40"}):
            self.assertIsNone(verified_product(rule, calls, {**anchor, **changes}))
        for page in calls[:3]:
            page["readings"]["c"]["literal"] = "7×6=42"
        self.assertIsNone(verified_product(rule, calls, anchor))


if __name__ == "__main__":
    unittest.main()

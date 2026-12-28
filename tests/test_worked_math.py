"""Offline challenges to text review eligibility and arithmetic constraints."""

import unittest

from test_reasoning_answers import route, tickets
from test_story_constraints import half, shopping, story

from pgj.independent_review import _complete_response
from pgj.reasoning_answers import project_reasoning
from pgj.worked_math import judge, project_math, reviewable_method, valid_equation


def polygon():
    return story("看图列式计算。", "一共有多少根小棒？列式：",
                 "【标准结果】一共21根，每个三角形用3根、共3个，每个正方形用4根、共3个。"
                 "【允许解法】3×3+4×3=21。每份数在前，单位为根。",
                 body="左图：3个三角形和3个正方形，一共有多少根小棒？列式：")


class WorkedTest(unittest.TestCase):
    def test_bounded_integer_equalities(self):
        for expr in ("3×(14-6)=24", "21÷3+4=7+4=11", "6-3-3=0", "(8+3)×2=22"):
            self.assertIs(valid_equation(expr), True)
        for expr in ("2+4=7", "3×(6+4)=31=30", "10÷2=6"):
            self.assertIs(valid_equation(expr), False)
        for expr in ("(5÷0)=1", "1÷3=0", "0-1=-1", "05+6=11", "2××3=8", "10--2=12",
                     "2(4)=8", "5.0+2=7", "1*3=3", "x+1=1", "3+" * 100 + "3=303",
                     "99999×99999=1", "20/5+3=8", "6+1=7,8", "5=5"):
            self.assertIsNone(valid_equation(expr), expr)

    def test_verify_both_categories_and_every_printed_equation(self):
        rule, question, field = polygon()
        proof = project_math(rule, question)
        self.assertEqual(proof["math_solution"]["total"], "21")
        for correct in ("3×3+4×3=21根", "3×3=9根\n4×3=12根\n12+9=21(根)", "4×3+3×3=21（根）"):
            self.assertEqual(judge(proof, correct)[0], "correct")
        self.assertEqual(judge(proof, "3×3+4×3=20根")[0], "incorrect")
        self.assertEqual(judge(proof, "3×3+4×3=21米")[1], "check_unit")
        self.assertEqual(judge(proof, "4×3+3×3=21")[1], "check_unit")
        for old, new in (("正方形用4根", "正方形用5根"), ("一共21根", "一共19根"),
                         ("单位为根", "单位为米"), ("4×3=21", "4×3=23"), ("在前", "在后"),
                         ("在前", "在前，还要列竖式")):
            self.assertIsNone(project_math({**rule, "basis": rule["basis"].replace(old, new)}, question))
        field["question_text"] = field["question_text"].replace("3个正方形", "2个正方形")
        self.assertIsNone(project_math(rule, question))

    def test_equivalent_method_must_keep_quantities_and_factor_order(self):
        proof = project_math(*half()[:2])
        for work in ("9+6=15分米\n15×2=30(分米)", "(6+9)×2=30分米", "6+9+6+9=30分米",
                     "6+9=15分米\n15+15=30分米\n答：原来长30分米。"):
            self.assertTrue(reviewable_method(proof, work), work)
        for work in ("15×2=30分米", "2×(9+6)=30分米", "20+10=30分米", "9+6+9+6=30米", "6+9+6+9=30",
                     "6+9+6+9=30分米\n答：不是30分米", "6+9+6+9=30分米\n答：原长20分米",
                     "6+9+6+9=30分米\n20/5+3=8", "6+9=15分米\n2×(15)=30分米"):
            self.assertFalse(reviewable_method(proof, work), work)

    def test_intermediate_unit_is_preserved_even_in_parentheses(self):
        rule = project_math(*shopping()[:2])
        self.assertEqual(judge(rule, "45-9=36元\n36÷6=6盒")[0], "correct")
        self.assertEqual(judge(rule, "45-9=36(yuán)\n36÷6=6(he)")[0], "correct")
        self.assertEqual(judge(rule, "45-9=36元\n36÷6=6(hua)")[1], "check_unit")
        self.assertEqual(judge(rule, "45-9=36盒\n36÷6=6盒")[1], "check_unit")
        self.assertTrue(reviewable_method(rule, "(45-9)=36元\n36÷6=6盒"))
        self.assertFalse(reviewable_method(rule, "(45-9)=36盒\n36÷6=6盒\n答：可买6盒"))

    def test_review_must_see_a_whole_comparison_or_route(self):
        key = project_reasoning(*tickets())
        self.assertTrue(_complete_response(key, "11+25=36元\n36<42\n带的钱够用"))
        for wrong in ("36<420\n够", "36<42\n36>42\n够", "36<42\n钱不够用", "够", "36<42"):
            self.assertFalse(_complete_response(key, "11+25=36元\n" + wrong))
        self.assertFalse(_complete_response(key, "16+20=36元\n36<42\n够"))
        trip = project_reasoning(*route())
        self.assertTrue(_complete_response(trip, "向南走90米,再向东走70米\n90+70=160米"))
        self.assertFalse(_complete_response(trip, "向南走70米,再向东走90米\n90+70=160米"))
        self.assertFalse(_complete_response(trip, "向南走90米,再向东走70米\n120+40=160米"))

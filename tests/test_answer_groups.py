"""Grouping preserves every original answer, label and evidence ID."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from PIL import Image

from pgj.answer_groups import answer_group_templates, answer_groups, draft_answer_groups, group_template
from pgj.answer_key import SCHEMA_VERSION, render_teacher_review_markdown, validate_answer_key
from pgj.drafter import draft_answer_key_from_blank_page
from pgj.vlm import CallUsage, VLMResponse


def key():
    return {
        "schema": SCHEMA_VERSION, "workbook_id": "demo", "page": 9, "status": "draft",
        "questions": [{"question_id": "q", "title": "填算式", "fields": [], "layout_cols": 1}],
        "rules": [],
    }


def row(ak, prefix, equation, *, joint=False):
    ids = []
    for pos, symbol in enumerate(equation):
        if symbol not in "□○":
            continue
        fid = f"{prefix}{len(ids) + 1}"
        ids.append(fid)
        template = equation[:pos] + "{{slot}}" + equation[pos + 1:]
        kind = "open_question" if joint else ("choice" if symbol == "○" else "integer")
        ak["questions"][0]["fields"].append({
            "field_id": fid, "prompt_label": template.replace("{{slot}}", "( )"),
            "slot_kind": kind, "display_template": template, "question_text": equation,
        })
        if not joint:
            answer = {"accepted": ["×", "x"]} if symbol == "○" else {"expected": len(ids)}
            ak["rules"].append({"rule_id": "r" + fid, "kind": kind, "field_ids": [fid], **answer})
    if joint:
        ak["rules"].append({"rule_id": "r" + prefix, "kind": "open_question", "requires_solution": False,
                            "basis": "核对完整算式", "field_ids": ids})
    return ids


class AnswerGroupTests(unittest.TestCase):
    def test_same_row_excludes_nearby_prose_and_respects_repeated_rows(self):
        ak = key()
        expected, independent = [], []
        for i, unit in enumerate(("个", "袋", "个"), 1):
            independent += row(ak, f"count{i}", "每份□个")
            expected.append(row(ak, f"expr{i}", f"□○□=□（{unit}）", joint=True))
        before = deepcopy(ak)
        self.assertEqual(answer_groups(ak), expected)
        self.assertEqual(draft_answer_groups(ak, [independent]), expected)
        self.assertEqual(answer_group_templates(ak)["expr11"], "{{slot}}{{slot}}{{slot}}={{slot}}(个)")
        self.assertEqual(render_teacher_review_markdown(ak).count("□○□=□(个)"), 2)
        self.assertEqual(ak, before)

    def test_independent_arithmetic_rows_with_multiple_possible_solutions(self):
        ak = key()
        row(ak, "result", "13+14+15=□×3")
        seq = row(ak, "next", "□+□+□=□×3", joint=True)
        top = row(ak, "top", "□×□+□×□=96", joint=True)
        lower = row(ak, "lower", "□×□+□×□=96", joint=True)
        ak["rules"].reverse()
        self.assertEqual(answer_groups(ak), [seq, top, lower])
        self.assertEqual(draft_answer_groups(ak, [seq + top + lower]), [seq, top, lower])
        md = render_teacher_review_markdown(ak)
        self.assertEqual(md.count("□+□+□=□×3"), 1)
        self.assertEqual(md.count("□×□+□×□=96"), 2)
        self.assertEqual(md.count("核对完整算式"), 3)

    def test_fixed_values_remain_ordered_with_units_and_all_aliases(self):
        ak = key()
        ids = row(ak, "factor", "□○□=□")
        ak["rules"][-1]["unit"] = "厘米"
        before = deepcopy(ak["rules"])
        self.assertEqual(answer_groups(ak), [ids])
        md = render_teacher_review_markdown(ak)
        self.assertIn("× / x", md)
        self.assertIn("4厘米", md)
        self.assertEqual(ak["rules"], before)
        self.assertEqual(validate_answer_key(ak), [])

    def test_manual_links_and_unlink_override_inference_including_after_reload(self):
        ak = key()
        formula = row(ak, "f", "□×□=□")
        names = row(ak, "a", "物品□") + row(ak, "b", "物品□")
        self.assertEqual(answer_groups(ak), [formula])
        ak["answer_groups"] = [names, formula]
        self.assertEqual(answer_groups(ak), [formula, names])
        self.assertEqual(ak["answer_groups"], [names, formula])
        ak["answer_groups"] = [names]
        self.assertEqual(answer_groups(ak), [names])
        self.assertEqual(answer_group_templates(ak), {})
        self.assertEqual(validate_answer_key(ak), [])
        ak["answer_groups"] = []
        self.assertEqual(answer_groups(ak), [])
        self.assertEqual(validate_answer_key(ak), [])

    def test_old_manual_conditional_links_and_independent_shared_rules(self):
        ak = key()
        ids = row(ak, "x", "物品□和物品□", joint=True)
        self.assertEqual(answer_groups(ak), [])
        ak["rules"][0]["basis"] = "条件联动空（x1、x2）：两项必须不同。"
        self.assertEqual(answer_groups(ak), [ids])
        self.assertEqual(draft_answer_groups(ak, [ids]), [])

    def test_incomplete_or_inconsistent_shapes_are_not_joined(self):
        for second in ({"display_template": "{{slot}}+□=9"}, {"display_template": "□×{{slot}}=9"},
                       {"prompt_label": "第（2）小题"}, {"display_template": "文字{{slot}}"},
                       {"prompt_label": "（ ）+___=9"}):
            with self.subTest(second=second):
                ak = key()
                ids = row(ak, "x", "□+□=9")
                a, b = ak["questions"][0]["fields"]
                a["prompt_label"] = "（1）第一个空"
                b.update(second)
                self.assertIsNone(group_template([a, b]))
                self.assertEqual(draft_answer_groups(ak, [ids]), [])
                self.assertEqual(answer_groups(ak), [])

    def test_joint_or_proposed_fragmentary_row_requires_consistent_complete_text(self):
        ak = key()
        ids = row(ak, "x", "18÷□=□")
        a, b = ak["questions"][0]["fields"]
        a["display_template"] = "18÷{{slot}}"
        b["display_template"] = "={{slot}}"
        self.assertEqual(answer_groups(ak), [])
        self.assertEqual(draft_answer_groups(ak, [ids]), [ids])
        b["question_text"] = "24÷□=□"
        self.assertEqual(draft_answer_groups(ak, [ids]), [])

    def test_whole_equations_and_separate_named_rows_do_not_mix(self):
        ak = key()
        ids = row(ak, "x", "18÷□=□", joint=True)
        a, b = ak["questions"][0]["fields"]
        a["display_template"] = b["display_template"] = "18÷({{slot}})=({{slot}})"
        self.assertEqual(draft_answer_groups(ak, [ids]), [])
        a.update(display_template="18÷{{slot}}", prompt_label="18÷___=___（第1组：除数）")
        b.update(display_template="={{slot}}", prompt_label="18÷___=___（第2组：商）")
        self.assertEqual(answer_groups(ak), [])

    def test_subquestion_numbers_in_templates_prevent_cross_row_merges(self):
        ak = key()
        ids = row(ak, "x", "□+□=9")
        a, b = ak["questions"][0]["fields"]
        a.update(display_template="(1){{slot}}+___=9", prompt_label="第一个空", question_text="")
        b.update(display_template="（2）___+{{slot}}=9", prompt_label="第二个空", question_text="")
        self.assertEqual(answer_groups(ak), [])
        self.assertEqual(draft_answer_groups(ak, [ids]), [])
        b["display_template"] = "（1）___+{{slot}}=9"
        a["prompt_label"], b["prompt_label"] = "①第一个空", "第一小题第二个空"
        self.assertEqual(answer_groups(ak), [ids])
        for left, right in (("①", "②"), ("第一小题", "第二小题"), ("第1行", "第2行"),
                            ("第1组第1行", "第1组第2行")):
            a["display_template"], b["display_template"] = "{{slot}}+___=9", "___+{{slot}}=9"
            a["prompt_label"], b["prompt_label"] = left + "第一个空", right + "第二个空"
            self.assertEqual(answer_groups(ak), [])

    def test_mixed_rules_group_only_fields_of_an_equation(self):
        ak = key()
        other = row(ak, "count", "总数□")
        factors = row(ak, "f", "□×□")
        for f in ak["questions"][0]["fields"][1:]:
            f["display_template"] += "（得数为圆圈内自选数）"
        ak["rules"] = [{"rule_id": "r", "kind": "open_question", "basis": "核对两个数的乘积",
                        "field_ids": other + factors, "requires_solution": False}]
        self.assertEqual(answer_groups(ak), [factors])
        ak = key()
        ids = row(ak, "a", "□×□=□")
        ak["rules"][:2] = [{"rule_id": "r", "kind": "open_question", "basis": "核对两因数",
                            "field_ids": ids[:2], "requires_solution": False}]
        self.assertEqual(answer_groups(ak), [ids])

    def test_explicit_invalid_groups_are_rejected_without_falling_back(self):
        ak = key()
        a, b, c = row(ak, "f", "□÷□=□")
        ak["questions"].append({"question_id": "q2", "fields": [{"field_id": "other"}]})
        ak["rules"].append({"rule_id": "r", "field_ids": ["other"], "kind": "integer", "expected": 12})
        for groups in (None, {}, "ab", [None], [[]], [[a]], [[a, a]], [[b, a]], [[a, "unknown"]],
                       [[a, b], [b, c]], [[a, "other"]], [[a, []]]):
            with self.subTest(groups=groups):
                ak["answer_groups"] = groups
                self.assertTrue(any("answer_groups" in err for err in validate_answer_key(ak)))
                self.assertEqual(answer_groups(ak), [])
        ak["answer_groups"] = [[a, b]]
        ak["rules"][1]["kind"] = "skip"
        self.assertTrue(validate_answer_key(ak))
        del ak["answer_groups"]
        self.assertEqual(answer_groups(ak), [])

    def test_offline_drafter_fills_missing_groups_and_ignores_bad_proposals(self):
        ak = key()
        fixed = row(ak, "fixed", "□○□=□")
        expression = "□+□+□=□×3"
        joint = row(ak, "next", expression, joint=True)
        ak["answer_groups"] = [[fixed[0], joint[0]], ["unknown"]]
        client = Mock()
        client.call_json.side_effect = [
            VLMResponse(payload, "", CallUsage(0, 0, 0, 0, 0), "fixture", "mock")
            for payload in (ak, {"solutions": {"rnext": {"basis": "核对连续数", "requires_solution": False}}},
                            {"tags": {}})
        ]
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "blank.png"
            Image.new("RGB", (40, 40), "white").save(image)
            draft, errors = draft_answer_key_from_blank_page(client, image, page=9)
        self.assertEqual(errors, [])
        self.assertEqual(draft["status"], "draft")
        self.assertEqual(draft["answer_groups"], [fixed, joint])
        self.assertEqual(draft["rules"][1]["accepted"], ["×", "x"])
        self.assertEqual(draft["rules"][-1]["field_ids"], joint)
        self.assertFalse(draft["rules"][-1]["requires_solution"])
        structure, solve, tag = client.call_json.call_args_list
        self.assertIn("answer_groups", structure.kwargs["system_prompt"])
        self.assertEqual(solve.kwargs["user_text"].count(expression), 1)
        self.assertEqual(tag.kwargs["user_text"].count(expression), 1)

"""Synthetic linked number rows. No classroom files or external readers."""

import itertools
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from pgj import arithmetic_rows, structured_answers
from pgj.collector_feedback import device_summary, student_verdicts
from pgj.objective import objective_ids, objective_key
from test_independent_review import Fake
from test_objective import Readers, make_key

if Readers:
    from pgj import objective_service as service


def append_row(key, question, prefix, shape, basis):
    fields = []
    for offset in range(4):
        fid = prefix + str(offset)
        fields.append(fid)
        shape_parts = shape.split("□")
        left = "___".join(shape_parts[:offset + 1])
        right = "___".join(shape_parts[offset + 1:])
        question["fields"].append({
            "field_id": fid, "slot_kind": "open_question",
            "question_text": shape.replace("□", "（　　）"),
            "prompt_label": left + "（ ）" + right,
            "display_template": (left + "({{slot}})" + right).replace("___", "(___)"),
        })
    key["rules"].append({"kind": "open_question", "rule_id": prefix, "field_ids": fields,
                         "requires_solution": False, "ordered_factors": False, "basis": basis})


def sheet():
    key = make_key({"kind": "integer", "expected": 13, "label": "9+4=()"})
    question = key["questions"][0]
    question["title"] = "7. 根据左边算式的规律，将右边的算式填写完整。"
    question["fields"][0].update(display_template="9+4=({{slot}})", question_text="9+4=()")
    append_row(key, question, "sum", "□＋□＋□＝□×3",
               "条件联动空（sum0、sum1、sum2、sum3）：参考值为 31、32、33、32，答案不唯一，"
               "前三个空格为连续的三个自然数，第四个数是前三个数的中间数即可")
    other = {"title": "8. 想口诀，填算式。", "fields": [], "question_id": "products"}
    key["questions"].append(other)
    for prefix in ("above", "below"):
        append_row(key, other, prefix, "□×□＋□×□＝65",
                   "标准结果：7×7＋4×4＝65（49＋16＝65）。也允许填写8×7＋3×3＝65、3×3＋7×8＝65，"
                   "或交换两个乘积的位置；各因数取表内乘法口诀范围内的一位数，且两个乘积之和为65即可。")
    key["questions"].append({"title": "9. 连线。", "question_id": "draw",
                             "fields": [{"field_id": "lines", "prompt_label": "用线连起来"}]})
    key["rules"].append({"kind": "skip", "rule_id": "skip", "field_ids": ["lines"]})
    return key


class RowTests(unittest.TestCase):
    def test_disambiguate_rows_without_using_reviewed_examples(self):
        key = sheet()
        key["rules"].reverse()
        before = deepcopy(key)
        projected = objective_key(key)
        text, ids = structured_answers.prompt(projected)
        self.assertEqual(before, key)
        self.assertEqual(len(ids), 12)
        self.assertNotIn("lines", objective_ids(projected))
        self.assertNotRegex(text, r"7×7|8×7|31、|自然数|参考值|乘积之和|a1 ")
        self.assertRegex(text, r"sum2 第7大题，.*右边最下面一行.*第3个空")
        self.assertRegex(text, r"above3 第8大题，.*第1行.*第4个空")
        self.assertRegex(text, r"below0 第8大题，.*第2行.*第1个空")
        self.assertNotIn("最下面", structured_answers.prompt(projected, legacy=True)[0])
        self.assertEqual(objective_ids(objective_key({**key, "status": "draft"})), ["a1"])

    def test_refuse_inconsistent_or_incomplete_rules(self):
        for index, old, replacement in [
            (1, "sum0", "another"), (1, "31、32", "30、32"), (1, "三个自然数", "三个奇数"),
            (2, "7×7", "8×7"), (2, "16＝65", "15＝65"), (2, "8×7", "7×7"),
            (2, "之和为65", "之和为64"), (2, "一位数", "两位数"), (2, "即可。", "即可。两行不得相同。"),
        ]:
            key = sheet()
            rule = key["rules"][index]
            self.assertIn(old, rule["basis"])
            rule["basis"] = rule["basis"].replace(old, replacement)
            self.assertNotIn(rule["field_ids"][0], objective_ids(objective_key(key)))
        for change in ({"requires_solution": True}, {"ordered_factors": True}, {"unit": "斤"},
                       {"kind": "skip"}, {"field_ids": ["sum0", "sum2", "sum1", "sum3"]}):
            key = sheet()
            key["rules"][1].update(change)
            self.assertNotIn("sum0", objective_ids(objective_key(key)))
        for change in ({"title": "只用奇数填算式。"}, {"stem": "两个乘积必须相等。"},
                       {"layout_cols": 2}, {"response_mode": "draw"}):
            key = sheet()
            key["questions"][1].update(change)
            self.assertNotIn("above0", objective_ids(objective_key(key)))

    def test_do_not_move_an_answer_to_a_different_slot_or_row(self):
        for change in ({"display_template": ""}, {"prompt_label": "左边"},
                       {"question_text": "□×□+□×□=21"}, {"question_text": "", "display_template": ""}):
            key = sheet()
            fields = key["questions"][1]["fields"]
            for f in fields[:4]:
                f.update(change)
            self.assertNotIn("below0", objective_ids(objective_key(key)))
        key = sheet()
        key["rules"].append({"kind": "skip", "field_ids": ["below1"], "rule_id": "ignore"})
        self.assertNotIn("below0", objective_ids(objective_key(key)))
        for change in ({"slot_kind": "choice"}, {"response_mode": "draw"}):
            key = sheet()
            key["questions"][1]["fields"][6].update(change)
            self.assertNotIn("below0", objective_ids(objective_key(key)))

    def test_sequence_needs_a_unit_step_and_its_own_middle_number(self):
        rule = objective_key(sheet())["rules"][1]
        for a in (0, 1, 8, 29, 93, 105):
            for step in (1, -1):
                b = a + 1
                row = [b - step, b, b + step, b]
                self.assertEqual([v for v, _ in arithmetic_rows.judge(rule, list(map(str, row)))],
                                 ["correct"] * 4)
        for row in ("3575", "3333", "1322", "1230", "123", ["1", "2", "", "2"]):
            self.assertFalse(all(v == "correct" for v, _ in arithmetic_rows.judge(rule, list(row))))
        self.assertEqual([v for v, _ in arithmetic_rows.judge(rule, list("4567"))],
                         ["correct"] * 3 + ["incorrect"])

    def test_all_factor_combinations_and_impossible_single_factors(self):
        for target in (12, 65, 100, 162):
            key = make_key()
            append_row(key, key["questions"][0], "row", f"□×□+□×□={target}",
                       f"各因数取表内乘法口诀范围内的一位数，且两个乘积之和为{target}即可。")
            rule, = structured_answers.rules(objective_key(key))
            valid = {r for r in itertools.product(range(1, 10), repeat=4)
                     if r[0] * r[1] + r[2] * r[3] == target}
            possible = [{r[i] for r in valid} for i in range(4)]
            for row in itertools.product(range(11), repeat=4):
                result = arithmetic_rows.judge(rule, list(map(str, row)))
                expected = (["correct"] * 4 if row in valid else
                            ["uncertain" if v in domain else "incorrect" for v, domain in zip(row, possible)])
                self.assertEqual([v for v, _ in result], expected, row)


@unittest.skipIf(Readers is None, "requires optional capture dependencies")
class RowServiceTests(unittest.TestCase):
    def setUp(self):
        self.key = sheet()
        ids = structured_answers.field_ids(objective_key(self.key))
        self.data = dict(zip(ids, ("11", "12", "13", "12", *"1188", *"8733"), strict=True))
        self.data["a1"] = "13"

    def grade(self, *changes):
        changes = changes or ({}, {}, {})
        readers = Readers(*(Fake(str(i), {**self.data, **change}) for i, change in enumerate(changes)))
        with patch("pgj.objective_service.evidence_views", return_value=[]):
            run = service.grade_objective_submission(readers, submission_id="rows",
                image_path=SimpleNamespace(read_bytes=lambda: b"synthetic"), answer_key=self.key)
        self.assertEqual(service.replay_objective_records(run, self.key), run["records"])
        return run

    def test_whole_row_consensus_and_separate_rows(self):
        run = self.grade()
        self.assertEqual(len(run["calls"]["objective"]), 6)
        self.assertTrue(all(rec["verdict"] == "correct" for rec in run["records"].values()))
        self.assertEqual(run["excluded_fields"], ["lines"])
        self.assertEqual(device_summary(run, run["display_questions"], student_verdicts(run, {}))["omission"],
                         {"short": "未批1题", "note": "第9题未批"})
        unclear = {"status": "unclear", "literal": ""}
        for changes in [({}, {}, {"above1": "9"}), ({}, {}, {"above1": ""}), ({}, {}, {"above1": "01"}),
                        ({}, {}, {"above1": {"status": "written", "literal": "1", "correction": "2"}}),
                        ({"above0": unclear}, {"above1": unclear}, {"above2": unclear})]:
            out = self.grade(*changes)
            for fid, rec in out["records"].items():
                self.assertEqual(rec["verdict"], "uncertain" if fid.startswith("above") else "correct")
        for last, verdict in ((unclear, "uncertain"), ("14", "incorrect")):
            out = self.grade({"sum3": "14"}, {"sum3": "14"}, {"sum3": last})
            self.assertEqual(out["records"]["sum3"]["verdict"], verdict)
            self.assertTrue(out["records"]["sum3"]["review_required"])

    def test_append_only_ungraded_fields_preserve_old_evidence_and_enforce_one_prompt(self):
        key = objective_key(self.key)
        with patch("pgj.objective.project_row", return_value=None):
            old = self.grade()
        old["frozen_inputs"]["policy_version"] = "objective-consensus-v10"
        before = deepcopy(old)
        self.assertEqual(service.replay_objective_records(old, self.key), old["records"])
        recent = self.grade()["calls"]["objective"][:3]
        prior = deepcopy(key)
        prior["rules"][1]["row_context"] = ""
        earlier = [service.read_written_equations(Fake(str(i), self.data), b"synthetic", prior) for i in range(3)]
        for calls in (earlier, recent):
            updated = service.supplement_written_equations(old, self.key, calls)
            self.assertEqual(before, old)
            self.assertEqual(updated["records"]["a1"], old["records"]["a1"])
            self.assertEqual(updated["calls"]["objective"][:-3], old["calls"]["objective"])
            self.assertEqual(updated["supplements"][-1]["prompt_version"], calls[0]["prompt_version"])
            self.assertEqual(updated["excluded_fields"], ["lines"])
            deferred = service.request_photo_review(updated, {"sum1": "photo_digits"})
            self.assertEqual(service.replay_objective_records(deferred, self.key), deferred["records"])
            for fid, rec in deferred["records"].items():
                self.assertEqual(rec["verdict"], "uncertain" if fid.startswith("sum") else "correct")
            with self.assertRaises(ValueError):
                service.supplement_written_equations(updated, self.key, calls)
            previous = deepcopy(updated)
            previous["supplements"].insert(0, {"prompt_version": "length-sum-v1", "call_indices": [0]})
            self.assertEqual(service.replay_objective_records(previous, self.key), updated["records"])
            for change in ({"call_indices": [1, 2, 3]}, {"field_ids": ["a1"]}, {"prompt_version": "unknown"}):
                damaged = deepcopy(updated)
                damaged["supplements"][-1].update(change)
                with self.assertRaises(ValueError):
                    service.replay_objective_records(damaged, self.key)
            del updated["frozen_inputs"]["structured_evidence_sha256"]
            with self.assertRaises(ValueError):
                service.replay_objective_records(updated, self.key)
        with self.assertRaises(ValueError):
            service.supplement_written_equations(old, self.key, [earlier[0], *recent[1:]])

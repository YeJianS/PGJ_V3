"""Synthetic whole-row grading, evidence isolation and historical replay."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pgj.collector_feedback import device_summary, student_verdicts
from pgj.objective import objective_key
from pgj.written_equations import KIND, equation_rules, expand_call, grade_rows
from test_equation_rules import boxes, figure
from test_objective import Reader, Readers, jpeg, make_key

if Readers:
    from pgj.objective_service import (
        grade_objective_submission,
        replay_objective_records,
        request_photo_review,
        supplement_written_equations,
    )


def key_for(*pairs, plain=False):
    key = make_key(*([{"kind": "integer", "expected": 9}] if plain else []))
    if not plain:
        key["questions"].clear()
    for r, q in pairs:
        key["rules"].append(r)
        key["questions"].append(q)
    return key


def grade(pair, *texts):
    key = objective_key(key_for(pair))
    rules = equation_rules(key)
    first = rules[0]["field_ids"][0]
    calls = []
    for i, t in enumerate(texts):
        raw = t if isinstance(t, dict) else {"literal": t, "status": "written" if t else "blank"}
        calls.append(expand_call({"view": KIND, "model": str(i), "readings": {first: raw}}, rules))
    return grade_rows(key, calls)


class WrittenRows(unittest.TestCase):
    def test_unit_equivalence_and_complete_arithmetic(self):
        for t, verdict, reason in [
            ("５Ｘ３＝１５（厘米）", "correct", "equation_match"),
            ("5+5+5=15cm", "correct", "equation_match"),
            ("3×5=15cm", "incorrect", "factor_order"),
            ("5×3=15", "uncertain", "check_unit"),
            ("5×3=15段", "uncertain", "check_unit"),
            ("5+3=15cm", "incorrect", "equation_mismatch"),
            ("5×3=12cm", "incorrect", "equation_mismatch"),
            ("1+14=15cm", "uncertain", "check_solution"),
            ("⑤×3=15cm", "uncertain", "check_solution"),
            ("5×3=1 5cm", "uncertain", "check_solution"),
            ("5×3=15cm²", "uncertain", "check_solution"),
            ("", "uncertain", "required_blank"),
        ]:
            with self.subTest(t=t):
                rec = grade(figure(), t, t, t)["line"]
                self.assertEqual((rec["verdict"], rec["reason"]), (verdict, reason))
                self.assertEqual(rec["review_required"], verdict != "correct")
                self.assertEqual(rec["required_blank"], not t)
                self.assertEqual(rec["literal"], t)

    def test_consensus_requires_independent_and_uncontradicted_evidence(self):
        unclear = {"status": "unclear", "literal": ""}
        yes, no = "5×3=15cm", "5×3=10cm"
        correction = {"status": "written", "literal": no, "correction": yes}
        for texts, expected in [
            ((yes, "5×3=15(厘米)", unclear), "correct"),
            ((yes, yes), "uncertain"),
            ((yes, yes, correction), "uncertain"),
            ((yes, yes, ""), "uncertain"),
            ((yes, yes, no), "uncertain"),
            ((no, no, unclear), "uncertain"),
            ((no, no, no), "incorrect"),
        ]:
            with self.subTest(texts=texts):
                self.assertEqual(grade(figure(), *texts)["line"]["verdict"], expected)

    def test_linked_boxes_share_one_equation_and_one_source(self):
        pair = boxes()
        row = grade(pair, "3×8=24", "3⊗8=24(个)", "3x8=24")
        self.assertEqual([v["literal"] for v in row.values()], ["3", "×", "8", "24"])
        self.assertTrue(all(v["verdict"] == "correct" for v in row.values()))
        row = grade(pair, *(["8×3=27"] * 3))
        self.assertEqual([x["verdict"] for x in row.values()], ["correct"] * 3 + ["incorrect"])
        for s in ("8×□=24", "8×3=24(袋)", "8×3", "8×3=24?"):
            self.assertTrue(all(r["verdict"] == "uncertain" for r in grade(pair, s, s, s).values()))

    def test_distinct_complete_rows_can_only_confirm_undisputed_cells(self):
        row = grade(boxes(), "8×3=24", "8×3=24", "8×3=25")
        self.assertEqual([x["verdict"] for x in row.values()], ["correct"] * 3 + ["uncertain"])
        self.assertEqual(row["result"]["literal"], "")
        self.assertEqual([x["literal"] for x in row["result"]["readings"]], ["24", "24", "25"])
        row = grade(boxes(), "3×8=24", "8×3=24", "3×8=24")
        self.assertEqual([r["verdict"] for r in row.values()],
                         ["uncertain", "correct", "uncertain", "correct"])
        for t in ("", "8×□=24", {"literal": "8×3=24", "status": "written", "correction": "8×3=27"}):
            self.assertTrue(all(r["verdict"] == "uncertain"
                                for r in grade(boxes(), "8×3=24", t, "8×3=25").values()))


@unittest.skipIf(Readers is None, "requires the optional capture dependencies")
class WrittenIntegration(unittest.TestCase):
    def sample(self, fail=False):
        key = key_for(figure(), boxes(), plain=True)
        payload = [{"line": "5×3=15cm", "n1": "8×3=24"}, {"a1": "9"}]
        readers = Readers(Reader("one", payload), Reader("two", payload),
                          Reader("three", TimeoutError() if fail else payload))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sheet.jpg"
            path.write_bytes(jpeg())
            run = grade_objective_submission(readers, submission_id="example", image_path=path, answer_key=key)
        self.assertEqual(replay_objective_records(run, key), run["records"])
        return key, readers, run

    def test_mixed_page_reads_once_per_reader_and_replays(self):
        key, readers, run = self.sample()
        self.assertEqual(run["excluded_fields"], [])
        self.assertEqual(len(run["records"]), 6)
        self.assertTrue(all(r["verdict"] == "correct" for r in run["records"].values()))
        for r in readers.clients:
            rows, plain = r.prompts
            self.assertIn("line", rows)
            self.assertNotIn("15cm", rows)
            self.assertNotIn("8×3", rows)
            self.assertNotIn("a1", rows)
            self.assertNotIn("n1", plain)
            self.assertNotIn("line", plain)
        feedback = device_summary(run, run["display_questions"], student_verdicts(run, {}))
        self.assertEqual(feedback["grade"], "全对")
        self.assertNotIn("仅批", feedback["summary"])
        self.assertFalse("omission" in feedback)
        self.assertEqual(key["rules"][1]["kind"], "open_question")

    def test_error_is_frozen_and_never_retried(self):
        key, readers, run = self.sample(fail=True)
        self.assertEqual(len(readers.third.prompts), 2)
        self.assertEqual(run["totals"]["failed_calls"], 2)
        self.assertEqual(run["records"]["line"]["verdict"], "correct")
        self.assertEqual(len(run["records"]["line"]["readings"]), 2)

    def old_sample(self):
        key, _, run = self.sample()
        calls = run["calls"]["objective"][:3]
        run["calls"]["objective"] = run["calls"]["objective"][3:]
        run["excluded_fields"] = calls[0]["field_ids"][:]
        run["records"] = {"a1": replay_objective_records(
            {**run, "records": {"a1": run["records"]["a1"]}}, key)["a1"]}
        run["totals"]["estimated_cost_cny"] = 0.03
        return key, run, calls

    def test_supplement_preserves_earlier_records_and_can_defer_but_never_confirm(self):
        key, old, calls = self.old_sample()
        snapshot = deepcopy(old)
        new = supplement_written_equations(old, key, calls)
        self.assertEqual(old, snapshot)
        self.assertEqual(new["records"]["a1"], old["records"]["a1"])
        self.assertEqual(new["totals"]["estimated_cost_cny"], 0.06)
        self.assertEqual(new["supplements"][0]["call_indices"], [3, 4, 5])
        self.assertEqual(new["excluded_fields"], [])
        result = request_photo_review(new, {"a1": "photo_digits", "op": "photo_equation"})
        self.assertEqual(result["photo_review"]["a1"]["original"], old["records"]["a1"])
        self.assertEqual(result["records"]["a1"]["verdict"], "uncertain")
        self.assertEqual(result["records"]["op"]["verdict"], "uncertain")
        self.assertEqual(student_verdicts(result, {"op": "incorrect"})["op"], "incorrect")
        self.assertEqual(replay_objective_records(result, key), result["records"])
        for reasons in ({"a1": "photo_digits"}, {"bad": "photo_blank"}, {"n1": "correct"}):
            with self.assertRaises(ValueError):
                request_photo_review(result, reasons)

    def test_supplement_guards_evidence_key_and_scope(self):
        key, old, calls = self.old_sample()
        for change in ({"prompt_sha256": "other"}, {"image_sha256": "other"}, {"row_readings": {}},
                       {"readings": {}}, {"field_ids": ["n1"]}, {"model": "other"}, {"superseded": True}):
            with self.assertRaises(ValueError):
                supplement_written_equations(old, key, [{**calls[0], **change}, *calls[1:]])
        for r in ({**old, "records": {}}, {**old, "excluded_fields": []},
                  {**old, "scope": "unrelated"}, supplement_written_equations(old, key, calls)):
            with self.assertRaises(ValueError):
                supplement_written_equations(r, key, calls)
        with self.assertRaises(ValueError):
            supplement_written_equations(old, {**key, "page": 2}, calls)
        with self.assertRaises(ValueError):
            supplement_written_equations(old, key, calls[:2])

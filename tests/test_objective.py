"""Offline tests. All images, labels and model replies here are synthetic."""

from __future__ import annotations

import copy
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from pgj.collector_feedback import grade_summary, omitted_labels
from pgj.grader import grade_deterministic
from pgj.length_sum import grade_length, length_rule, normalize_sum, sum_prompt
from pgj.objective import (
    equation_prompt,
    normalize_reading,
    objective_ids,
    objective_key,
    page_prompt,
    read_fields,
)
from pgj.service import build_exception_list
from pgj.vlm import CallUsage, VLMResponse, estimate_cost_cny
from pgj.worker import GradingWorker

try:
    from pgj.objective_ocr import GLMDigitOCR, digit_fields
    from pgj.objective_service import (
        Readers,
        _grade_fields,
        grade_objective_submission,
        replay_objective_records,
    )
    from pgj.objective_views import Evidence, evidence_views, figure_crop
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    Readers = None


def make_key(*rules):
    fields = []
    prepared = []
    for i, rule in enumerate(rules, 1):
        fid = f"a{i}"
        fields.append(
            {
                "field_id": fid,
                "prompt_label": rule.pop("label", "填空"),
                "slot_kind": rule["kind"],
            }
        )
        prepared.append({"rule_id": f"r{i}", "field_ids": [fid], **rule})
    return {
        "workbook_id": "practice",
        "status": "teacher_approved",
        "page": 8,
        "questions": [{"question_id": "item", "title": "填一填", "fields": fields}],
        "rules": prepared,
    }


def jpeg(draw=None):
    image = Image.new("RGB", (1200, 1750), "white")
    if draw:
        draw(ImageDraw.Draw(image))
    file = io.BytesIO()
    image.save(file, format="JPEG", quality=97)
    return file.getvalue()


def draw_table(draw):
    for x in (200, 400, 800):
        draw.line((x, 800, x, 1200), fill="black", width=3)
    for y in (800, 1000, 1200):
        draw.line((200, y, 800, y), fill="black", width=3)


class Reader:
    def __init__(self, model, payload):
        self.model = model
        self.payload = payload
        self.prompts = []

    def call_json(self, **kwargs):
        self.prompts.append(kwargs["user_text"])
        if isinstance(self.payload, Exception):
            raise self.payload
        payload = (
            self.payload[len(self.prompts) - 1]
            if isinstance(self.payload, list)
            else self.payload
        )
        entries = {
            f: t
            if isinstance(t, dict)
            else {"literal": t, "status": "written" if t else "blank"}
            for f, t in payload.items()
        }
        return VLMResponse(
            {"fields": entries}, "{}", CallUsage(3, 2, 5, 1, 0.01), self.model, "test"
        )


class ProjectionTests(unittest.TestCase):
    def test_ungraded_items_named_even_when_every_scored_answer_matches(self):
        key = make_key({"kind": "integer"}, {"kind": "open_question", "label": "作图"})
        labels = omitted_labels({"display_questions": key["questions"], "excluded_fields": ["a2"]})
        result = grade_summary({"a1": "correct"}, {"a1": "1"}, objective_only=True, omitted=labels)
        self.assertEqual(result["grade"], "已批全对")
        self.assertIn("未批：第1题 作图", result["summary"])

    def test_length_sum_requires_explicit_consistent_approved_examples(self):
        field = {"prompt_label": "长方形周长"}
        rule = {"kind": "open_question", "field_ids": ["s"], "rule_id": "r", "requires_solution": True}
        for basis in ("", "【标准结果】周长是20厘米。", "【标准结果】周长是20厘米。【允许解法】7＋3＝10（厘米）",
                      "【标准结果】周长是20厘米。【允许解法】7＋3＋7＋3＝20（厘米）、7＋3＝10（厘米）"):
            self.assertIsNone(length_rule({**rule, "basis": basis}, field))
        rule.update(basis="【标准结果】周长是20厘米。【允许解法】7＋3＋7＋3＝20（厘米）。", ordered_factors=True)
        projected = length_rule(rule, field)
        for verdict, samples in {
            "correct": ["3＋3＋7＋7＝20（厘米）", "7cm×2+3cm×2=20cm", "3x2+7十7=20(Cm)"],
            "incorrect": ["3+7+7+3=22cm", "3+7+7+3+3=23cm", "2×7+2×3=20cm", "7>3"],
            "uncertain": ["", "20厘米", "7+7+3+3=20", "10×2=20cm", "7+7+3+3=2 0cm", "不清楚"],
        }.items():
            for text in samples:
                self.assertEqual(grade_length(projected, normalize_sum(text)).verdict, verdict, text)

    def test_glm_reference_rates_and_cache(self):
        self.assertAlmostEqual(estimate_cost_cny("glm-ocr", 1000, 100), 0.00022)
        self.assertAlmostEqual(
            estimate_cost_cny("glm-4.6v", 1000, 100, cached_tokens=500), 0.0009
        )
        self.assertAlmostEqual(estimate_cost_cny("glm-4.6v-flashx", 1000, 100), 0.0003)
        self.assertAlmostEqual(
            estimate_cost_cny("glm-5.3-flash", 1000, 100, cached_tokens=500), 0.000795
        )
        self.assertAlmostEqual(estimate_cost_cny("glm-4.6v", 32768, 100), 0.066136)
        self.assertAlmostEqual(
            estimate_cost_cny("glm-4.6v-flashx", 32768, 100), 0.0101304
        )

    def test_scope_and_frozen_key(self):
        ak = make_key(
            {"kind": "integer", "expected": 4567, "label": "身高（ ）米"},
            {"kind": "choice", "accepted": ["秘密答案"], "label": "连一连"},
            {"kind": "choice", "accepted": ["蓝色"], "label": "在图中标出"},
            {"kind": "open_question", "basis": "自由作答"},
        )
        original = copy.deepcopy(ak)
        key = objective_key(ak)
        self.assertEqual(ak, original)
        self.assertEqual(objective_ids(key), ["a1"])
        prompt = page_prompt(key)
        for token in ("4567", "秘密答案", "a2", "a3", "a4", "自由作答"):
            self.assertNotIn(token, prompt)
        ak["questions"][0].update(response_mode="drawing")
        ak["questions"][0]["fields"][0].update(response_mode="objective")
        self.assertEqual(objective_ids(objective_key(ak)), ["a1"])

    def test_closed_codes_and_equations(self):
        key = objective_key(
            make_key(
                {
                    "kind": "open_question",
                    "label": "编号",
                    "basis": "标准结果：00218。",
                    "requires_solution": False,
                },
                {
                    "kind": "open_question",
                    "label": "门牌号",
                    "basis": "标准结果：2—5—601。",
                    "requires_solution": False,
                },
                {
                    "kind": "open_question",
                    "label": "算出编号",
                    "basis": "标准结果：12345。",
                    "requires_solution": True,
                },
                {
                    "kind": "open_question",
                    "label": "完整算式",
                    "basis": "接受2×6=12或6×2=12。按题意。",
                },
                {
                    "kind": "open_question",
                    "label": "完整算式",
                    "basis": "接受2×3=6或其他合理解法。",
                },
                {
                    "kind": "open_question",
                    "label": "完整算式",
                    "basis": "接受2×3=6或3×2=6。",
                    "ordered_factors": True,
                },
            )
        )
        self.assertEqual(objective_ids(key), ["a1", "a2", "a4"])
        self.assertNotIn("00218", page_prompt(key))
        self.assertNotIn("a4", page_prompt(key))
        text, ids = equation_prompt(key)
        self.assertEqual(ids, ["a4"])
        self.assertNotIn("=12", text)
        for i, literal, expected in [
            (0, "答：00 21 8。", "00218"),
            (1, "2–5–601", "2-5-601"),
            (1, "2-5601", "2-5601"),
            (3, "(6)×(2)=(15)", "6×2=15"),
            (3, "6×?=12", None),
        ]:
            self.assertEqual(
                normalize_reading(
                    {"status": "written", "literal": literal}, key["rules"][i]
                ),
                expected,
            )

    def test_malformed_is_not_blank(self):
        raw = {
            "a1": {"literal": "32", "status": "blank"},
            "a2": "2",
            "a4": {"literal": "", "status": "written"},
        }
        self.assertEqual(
            {r["status"] for r in read_fields(raw, ["a1", "a2", "a3", "a4"]).values()},
            {"unclear"},
        )

    def test_unlabelled_integer_still_uses_field_id_without_answer(self):
        key = make_key({"kind": "integer", "expected": 750})
        del key["questions"][0]["fields"][0]["prompt_label"]
        prompt = page_prompt(objective_key(key))
        self.assertIn("a1", prompt)
        self.assertNotIn("750", prompt)

    def test_grade_summary_scope(self):
        self.assertEqual(grade_summary({}, {}, objective_only=True)["grade"], "未评")
        result = grade_summary({"a": "correct"}, {"a": "1"}, objective_only=True)
        self.assertEqual(result["grade"], "全对")
        self.assertIn("仅批客观题", result["summary"])


@unittest.skipIf(Readers is None, "requires the optional capture dependencies")
class ConsensusTests(unittest.TestCase):
    def test_sums_have_their_own_answer_free_view_and_replay(self):
        key = make_key({"kind": "integer", "label": "左边长", "expected": 6},
                       {"kind": "open_question", "label": "三角形的总长", "requires_solution": True,
                        "basis": "【标准结果】总长为18厘米。【允许解法】6＋6＋6＝18（厘米）。"})
        before = copy.deepcopy(key)
        text, ids = sum_prompt(objective_key(key))
        self.assertEqual(ids, ["a2"])
        self.assertNotIn("18", text)
        self.assertNotIn("a2", page_prompt(objective_key(key)))
        readers = Readers(*(Reader(m, [{"a2": "6+6+6=19cm"}, {"a1": n}])
                            for m, n in zip("ABC", ["6", "6", "8"], strict=True)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.jpg"
            path.write_bytes(jpeg())
            run = grade_objective_submission(readers, image_path=path, answer_key=key, submission_id="s")
        self.assertEqual(key, before)
        self.assertEqual(run["excluded_fields"], [])
        self.assertEqual(run["records"]["a2"]["verdict"], "incorrect")
        self.assertEqual(run["records"]["a1"]["reason"], "dimension_conflict")
        self.assertEqual(replay_objective_records(run, key), run["records"])
        legacy = copy.deepcopy(run)
        legacy["excluded_fields"] = ["a2"]
        del legacy["records"]["a2"]
        legacy["calls"]["objective"] = legacy["calls"]["objective"][3:]
        self.assertEqual(list(replay_objective_records(legacy, key)), ["a1"])

    def test_no_automatic_pass_on_conflicting_or_missing_solution(self):
        key = objective_key(make_key({"kind": "open_question", "label": "总长", "requires_solution": True,
                                     "basis": "【标准结果】总长是9厘米。【允许解法】2＋3＋4＝9（厘米）。"}))
        for values, reason in [
            (["", "", "9"], "possible_blank"),
            (["", "", ""], "required_blank"),
            (["2+3+4=9cm", "2+3+4=9cm", "2+3+4=8cm"], "equation_conflict"),
            (["2+3+4=8cm", "2+3+4=8cm", None], "equation_conflict"),
        ]:
            calls = self.calls("sum", "ABC", *[[s] for s in values])
            rec = _grade_fields(key, calls, [])["a1"]
            self.assertTrue(rec["review_required"])
            self.assertEqual(rec["reason"], reason)

    @staticmethod
    def calls(view, models, *answers):
        calls = []
        for model, row in zip(models, answers, strict=True):
            data = {}
            for i, text in enumerate(row, 1):
                status = "unclear" if text is None else "written" if text else "blank"
                data[f"a{i}"] = {"literal": text or "", "status": status}
            calls.append(
                {
                    "model": model,
                    "view": view,
                    "field_ids": list(data),
                    "readings": data,
                }
            )
        return calls

    def test_optional_length_units_keep_the_range_and_original_readings(self):
        key = make_key(
            {"kind": "integer", "label": "彩带的估计长度", "expected_min": 11,
             "expected_max": 13, "basis": "估计值合理范围为11～13厘米。"},
            {"kind": "integer", "label": "彩带的测量长度", "expected": 12, "unit": "厘米"},
        )
        before = copy.deepcopy(key)
        for text, verdict in [
            ("12", "correct"), ("11cm", "correct"), ("13（厘米）", "correct"),
            ("12（cm）", "correct"), ("１２ ＣＭ", "correct"), ("12厘米", "correct"),
            ("12lí mǐ", "correct"), ("10厘米", "incorrect"), ("14(cm)", "incorrect"),
            ("12米", "uncertain"), ("12厘", "uncertain"), ("12cm²", "uncertain"),
            ("12(cm", "uncertain"), ("12cm)", "uncertain"), ("12cm3mm", "uncertain"),
            ("12厘×米", "uncertain"), ("12厘米÷", "uncertain"), ("⑫cm", "uncertain"),
            ("12厘米？", "uncertain"), ("12cm+1", "uncertain"), ("", "uncertain"),
        ]:
            with self.subTest(text=text):
                calls = self.calls("page", "abc", *([[text, "12"]] * 3))
                result = _grade_fields(key, calls, [])
                direct = grade_deterministic(key, calls[0]["readings"])[0]
                self.assertEqual(direct["a1"].verdict, verdict)
                self.assertEqual(result["a1"]["verdict"], verdict)
                self.assertEqual(result["a1"]["readings"][0]["literal"], text)
                self.assertEqual(result["a2"]["reason"], "measurement_policy")
        self.assertEqual(key, before)

    def test_estimate_units_require_unambiguous_approved_evidence(self):
        rule = {"kind": "integer", "label": "估计长度", "expected_min": 11, "expected_max": 13,
                "basis": "约11～13分米。"}
        calls = self.calls("page", "abc", *([["12（dm）"]] * 3))
        for change in ({"basis": "通常填12分米。"}, {"basis": "约10～13分米。"},
                       {"basis": "约11～13分米/秒。"}, {"basis": "约11～13dm^2。"},
                       {"basis": "11～13分米或11～13厘米。"}, {"label": "实测长度"},
                       {"label": "估计长度（ ）米"}, {"label": "数量"}, {"unit": "米"}):
            with self.subTest(change=change):
                key = make_key({**rule, **change})
                self.assertNotEqual(_grade_fields(key, calls, [])["a1"]["verdict"], "correct")
        key = make_key(rule.copy())
        key["status"] = "draft"
        self.assertEqual(_grade_fields(key, calls, [])["a1"]["verdict"], "uncertain")

    def test_optional_unit_does_not_bypass_disputed_estimate(self):
        key = make_key({"kind": "integer", "label": "估计（ ）米", "expected_min": 11,
                        "expected_max": 13, "basis": "无唯一固定数值。填写11～14米等合理估计均可。"})
        for text, expected in [("12（m）", "correct"), ("14（米）", "uncertain"), ("15m", "incorrect")]:
            calls = self.calls("page", "abc", *([[text]] * 3))
            self.assertEqual(_grade_fields(key, calls, [])["a1"]["verdict"], expected)
            self.assertEqual(grade_deterministic(key, calls[0]["readings"])[0]["a1"].verdict, expected)

    def test_conflicting_estimate_units_and_digits_defer(self):
        key = make_key({"kind": "integer", "label": "估计长度", "expected_min": 11,
                        "expected_max": 13, "basis": "约11～13分米。"})
        for other in ("12m", "12分", "13dm", "120", "12dm²"):
            with self.subTest(other=other):
                calls = self.calls("page", "abc", ["12dm"], ["12dm"], [other])
                self.assertTrue(_grade_fields(key, calls, [])["a1"]["review_required"])

    def test_cross_view_recovery_requires_an_independent_masked_reader(self):
        key = make_key({"kind": "integer", "expected": 24})
        for page, grid, detail, models, literal in (
            (("7", "24", "7"), ("24",) * 3, ("24",) * 2, "abo", "24"),
            (("7", "24", "7"), ("24",) * 3, ("24",) * 2, "abc", ""),
            (("3", "3", "9"), ("9",) * 3, ("9",) * 2, "abc", ""),
            (("7",) * 3, ("1", "1", "7"), ("1",) * 2, "abo", "7"),
            (("7",) * 3, ("1", "1", None), ("1",) * 2, "abo", ""),
            (("7",) * 3, ("1", "1", "7"), ("1", ""), "abo", ""),
            (("81", "81", "91"), ("91", "91", "81"), ("91", "81"), "abo", ""),
        ):
            with self.subTest(page=page, grid=grid, detail=detail, models=models):
                calls = (
                    self.calls("page", "abc", *zip(page))
                    + self.calls("digits", models, *zip(grid))
                    + self.calls("detail", "ab", *zip(detail))
                )
                rec = _grade_fields(key, calls, [])["a1"]
                self.assertEqual(rec["literal"], literal)
                self.assertEqual(rec["review_required"], not literal)
                self.assertEqual(len(rec["readings"]), 8)
                if literal == "7":
                    self.assertEqual(rec["verdict"], "incorrect")
        calls = self.calls("page", "abc", ["6"], ["6"], ["6"])
        calls[0]["returned_model"] = "b"
        self.assertEqual(
            _grade_fields(key, calls, [])["a1"]["reason"], "duplicate_reader"
        )

    def test_sibling_evidence_must_be_structural_and_cannot_resolve_dropped_zero(self):
        key = make_key(*({"kind": "integer", "expected": 6} for _ in range(3)))
        a = ["6", "6", "6"]
        for other, verdict in [
            (["9", "7", "7"], "uncertain"),
            (["9", "个", "7"], "correct"),
            (["9", "7", "个"], "uncertain"),
            (["9", "错", "7"], "uncertain"),
            (["9", "七", "7"], "uncertain"),
            (["60", "个", "7"], "uncertain"),
        ]:
            calls = self.calls("page", "abc", other, a, a)
            self.assertEqual(_grade_fields(key, calls, [])["a1"]["verdict"], verdict)
        a = ["6", "4", "5"]
        calls = self.calls("page", "abc", a, a, ["12", "6", "9"])
        local = self.calls("digits", "abo", a, a, a)
        for c in local:
            c["field_ids"].remove("a1")
        self.assertEqual(
            _grade_fields(key, calls + local, [])["a1"]["method"], "page_alignment"
        )
        calls[-1]["readings"]["a2"]["literal"] = "7"
        self.assertTrue(_grade_fields(key, calls + local, [])["a1"]["review_required"])

    def test_repeated_intermediate_work_requires_matching_local_and_original(self):
        key = make_key(
            {"kind": "integer", "expected": 20}, {"kind": "integer", "expected": 8}
        )
        for f, text in zip(key["questions"][0]["fields"], ["3×6+2=", "12÷2+2="]):
            f["display_template"] = text + "{{slot}}"
        page = ["21", "8"]
        calls = self.calls("page", "abc", page, page, page)
        calls[1]["readings"]["a1"]["correction"] = "18"
        grid = self.calls("digits", "abo", page, page, [None, "8"])
        self.assertEqual(
            _grade_fields(key, calls + grid, [])["a1"]["reason"], "correction"
        )
        calls[1]["readings"]["a2"]["correction"] = "6"
        before = copy.deepcopy(calls + grid)
        records = _grade_fields(key, calls + grid, [])
        self.assertEqual(calls + grid, before)
        self.assertEqual(records["a1"]["verdict"], "incorrect")
        self.assertEqual(records["a1"]["literal"], "21")
        self.assertEqual(records["a1"]["readings"][1]["correction"], "18")
        self.assertEqual(records["a2"]["verdict"], "correct")
        for conflict in ("20", "", None):
            grid = self.calls("digits", "abo", page, [conflict, "8"], page)
            self.assertEqual(
                _grade_fields(key, calls + grid, [])["a1"]["reason"], "correction"
            )
        calls[1]["readings"]["a1"]["correction"] = "20"
        grid = self.calls("digits", "abo", page, page, page)
        self.assertEqual(
            _grade_fields(key, calls + grid, [])["a1"]["reason"], "correction"
        )

    def test_equation_alignment_requires_a_unique_closed_shift_and_repeated_operators(
        self,
    ):
        expressions = ["2×7=15", "14÷2=7", "8×3=24", "24÷8=3", "3×9=27", "27÷9=3"]
        key = objective_key(
            make_key(
                *(
                    {
                        "kind": "open_question",
                        "label": "完整算式",
                        "basis": f"接受{text}。",
                    }
                    for text in ["2×7=14", *expressions[1:]]
                )
            )
        )
        shifted = expressions[1:4] + [expressions[0]] + expressions[4:]
        calls = self.calls("equation", "abc", expressions, shifted, expressions)
        records = _grade_fields(key, calls, [])
        self.assertEqual(records["a1"]["method"], "equation_alignment")
        self.assertEqual(records["a1"]["literal"], "2×7=15")
        self.assertEqual(records["a1"]["verdict"], "incorrect")
        self.assertEqual(records["a1"]["readings"][1]["literal"], shifted[0])
        self.assertEqual(records["a5"]["method"], "equation_consensus")
        for a, b in (
            (shifted, expressions),  # two readers made the same structural error
            (expressions, expressions[1:] + expressions[:1]),  # both patterns repeat
            (expressions, shifted[:3] + ["2×7=14"] + shifted[4:]),
            (expressions, [None] + shifted[1:]),
            (expressions, [expressions[1], expressions[0]] + expressions[2:]),
            (expressions, [expressions[1]] * 2 + expressions[2:]),
        ):
            with self.subTest(a=a, b=b):
                records = _grade_fields(key, self.calls("equation", "abc", a, a, b), [])
                self.assertNotIn(
                    "equation_alignment", {r["method"] for r in records.values()}
                )


@unittest.skipIf(
    Readers is None, "install capture extra to exercise the optional objective worker"
)
class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.image = Path(tmp.name) / "worksheet.jpg"
        self.image.write_bytes(jpeg())

    def run_with(self, key, *payloads):
        self.readers = Readers(*(Reader(str(i), p) for i, p in enumerate(payloads)))
        return grade_objective_submission(
            self.readers, submission_id="test", image_path=self.image, answer_key=key
        )

    def test_required_blank_expected_blank_wrong_and_no_open_judging(self):
        key = make_key(
            {"kind": "integer", "expected": 34},
            {"kind": "choice", "accepted": []},
            {"kind": "choice", "accepted": ["B"]},
            {"kind": "open_question", "basis": "自行列式"},
        )
        data = {"a1": "", "a2": "", "a3": "A"}
        run = self.run_with(key, data, data, data)
        self.assertEqual(run["excluded_fields"], ["a4"])
        self.assertEqual(len(run["calls"]["objective"]), 3)
        self.assertAlmostEqual(run["totals"]["estimated_cost_cny"], 0.03)
        self.assertTrue(run["records"]["a1"]["required_blank"])
        self.assertEqual(run["records"]["a2"]["verdict"], "correct")
        self.assertEqual(run["records"]["a3"]["verdict"], "incorrect")
        self.assertFalse(run["records"]["a3"]["review_required"])
        exc = build_exception_list([run])
        self.assertEqual(exc["teacher_burden_metrics"]["total_incorrect_fields"], 1)
        self.assertEqual(exc["teacher_burden_metrics"]["review_fields"], 1)
        self.assertEqual(
            exc["needs_review"][0]["uncertain_fields"][0]["field_id"], "a1"
        )

    def test_no_empty_clean_or_call(self):
        key = make_key({"kind": "open_question", "basis": "举例"})
        run = self.run_with(key, {}, {}, {})
        self.assertEqual(run["records"], {})
        self.assertFalse(run["calls"]["objective"])
        self.assertEqual(build_exception_list([run])["clean_submission_ids"], [])

    def test_timeout_failover_is_distinct_and_no_blind_retry(self):
        key = make_key({"kind": "integer", "expected": 42})
        run = self.run_with(key, TimeoutError("private"), {"a1": "42"}, {"a1": "42"})
        self.assertTrue(all(len(c.prompts) == 1 for c in self.readers.clients))
        self.assertEqual(run["totals"]["failed_calls"], 1)
        self.assertEqual(run["records"]["a1"]["verdict"], "correct")
        self.assertNotIn("private", str(run))
        run = self.run_with(key, {}, {}, {})
        self.assertEqual(run["records"]["a1"]["verdict"], "uncertain")
        self.assertEqual(run["records"]["a1"]["status"], "unclear")

    def test_measured_pair_separate_from_estimate_and_no_permissive_tolerance(self):
        key = make_key(
            {"kind": "integer", "expected": 3, "label": "长度测量（ ）米"},
            {
                "kind": "integer",
                "expected_min": 20,
                "expected_max": 40,
                "label": "长度测量（ ）厘米",
            },
        )
        data = {"a1": "3", "a2": "41"}
        run = self.run_with(key, data, data, data)
        self.assertEqual(run["records"]["a1"]["verdict"], "correct")
        self.assertEqual(run["records"]["a2"]["reason"], "measurement_policy")
        self.assertEqual(run["records"]["a2"]["verdict"], "uncertain")

    def test_estimate_consensus_and_frozen_policy(self):
        key = make_key({"kind": "integer", "label": "估计长度", "expected_min": 11,
                        "expected_max": 13, "basis": "约11～13分米。"})
        run = self.run_with(key, {"a1": "12（dm）"}, {"a1": "12分米"}, {"a1": "12"})
        self.assertEqual(run["records"]["a1"]["verdict"], "correct")
        self.assertEqual(run["records"]["a1"]["canonical_value"], "12")
        self.assertEqual(len(run["calls"]["objective"]), 3)
        self.assertEqual(replay_objective_records(run, key), run["records"])
        same = self.run_with(key, *([{"a1": "12dm"}] * 3))
        self.assertEqual(same["records"]["a1"]["literal"], "12dm")
        same["frozen_inputs"]["policy_version"] = "objective-consensus-v8"
        self.assertEqual(replay_objective_records(same, key)["a1"]["verdict"], "uncertain")

    def test_disagreeing_marks_and_lost_digit_are_not_majority_decisions(self):
        key = make_key(
            {"kind": "choice", "accepted": ["√"]}, {"kind": "integer", "expected": 40}
        )
        page = {"a1": "√", "a2": "40"}
        run = self.run_with(key, [page, {}], [page, {}], {"a1": "×", "a2": "4"})
        self.assertEqual(run["records"]["a1"]["reason"], "mark_conflict")
        self.assertEqual(run["records"]["a2"]["reason"], "page_conflict")
        self.assertTrue(all(r["review_required"] for r in run["records"].values()))

    def test_confusable_four_and_seven_require_confirmation_in_both_directions(self):
        for expected in (4, 7):
            key = make_key({"kind": "integer", "expected": expected})
            run = self.run_with(
                key, [{"a1": "4"}, {"a1": "4"}], [{"a1": "7"}, {"a1": "7"}], {"a1": "7"}
            )
            self.assertTrue(run["records"]["a1"]["review_required"])

    def test_negated_ordinal_and_multiple_options_cannot_become_a_vote(self):
        key = make_key({"kind": "choice", "accepted": ["①"]})
        for phrase, verdict in (
            ("我选①", "correct"),
            ("不选①", "uncertain"),
            ("选①或②", "uncertain"),
        ):
            with self.subTest(phrase=phrase):
                page = {"a1": phrase}
                reads = [page, {"a1": "①"}]
                run = self.run_with(key, reads, reads, page)
                self.assertEqual(run["records"]["a1"]["verdict"], verdict)

    def test_closed_equation_literal_is_preserved_and_never_recalculated(self):
        key = make_key(
            {
                "kind": "open_question",
                "label": "完整算式",
                "basis": "接受2×6=12或6×2=12。",
            }
        )
        run = self.run_with(
            key, {"a1": "(2)×(6)=(16)"}, {"a1": "2×6=16"}, {"a1": "2x6=16"}
        )
        self.assertEqual(run["records"]["a1"]["literal"], "2×6=16")
        self.assertEqual(run["records"]["a1"]["verdict"], "incorrect")
        for c in self.readers.clients:
            self.assertEqual(len(c.prompts), 1)
            self.assertNotIn("=12", c.prompts[0])

    def test_competing_complete_equations_are_held_even_with_a_majority(self):
        key = make_key(
            {"kind": "open_question", "label": "完整算式", "basis": "接受2×6=12。"}
        )
        for left, right in (("2×6=12", "2×6=17"), ("2×6=17", "2×6=12")):
            run = self.run_with(key, {"a1": left}, {"a1": left}, {"a1": right})
            self.assertEqual(run["records"]["a1"]["reason"], "equation_conflict")
            self.assertTrue(run["records"]["a1"]["review_required"])

    def test_distinct_readers_required(self):
        with self.assertRaises(ValueError):
            Readers(Reader("a", {}), Reader("b", {}), Reader("a", {}))

    @patch("pgj.objective_service.load_dotenv")
    @patch("pgj.vlm.load_dotenv")
    def test_glm_only_profile_and_no_implicit_provider_fallback(self, *_):
        with patch.dict(os.environ, {"PGJ_GLM_API_KEY": "example"}, clear=True):
            readers = Readers.from_env()
            self.assertEqual(
                [r.model for r in readers.clients],
                ["glm-4.6v", "glm-5.3-flash", "glm-4.6v-flashx"],
            )
            for reader in readers.clients:
                self.assertEqual(
                    reader.endpoint,
                    "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                )
            self.assertEqual(readers.digit_ocr.model, "glm-ocr")
            self.assertTrue(readers.recheck_empty_page)
        with (
            patch.dict(os.environ, {"PGJ_VLM_API_KEY": "other"}, clear=True),
            self.assertRaisesRegex(ValueError, "PGJ_GLM_API_KEY"),
        ):
            Readers.from_env()

    def test_unreadable_page_recheck_is_only_one_vote_and_both_calls_are_recorded(self):
        page = {"a1": "42"}
        readers = Readers(
            Reader("v", page),
            Reader("g", page),
            Reader("x", [{}, page]),
            recheck_empty_page=True,
        )
        key = make_key({"kind": "integer", "expected": 42})
        run = grade_objective_submission(
            readers, submission_id="test", image_path=self.image, answer_key=key
        )
        calls = run["calls"]["objective"]
        self.assertEqual(len(calls), 4)
        self.assertTrue(calls[2]["superseded"])
        self.assertTrue(calls[3]["thinking"])
        self.assertEqual(
            [r["call"] for r in run["records"]["a1"]["readings"]], [0, 1, 3]
        )
        self.assertAlmostEqual(run["totals"]["estimated_cost_cny"], 0.04)

    def test_no_extra_page_read_after_timeout_blank_partial_read_or_correction(self):
        page = {"a1": "42", "a2": "7"}
        key = make_key(
            {"kind": "integer", "expected": 42}, {"kind": "integer", "expected": 7}
        )
        correction = {"a1": {"literal": "", "status": "unclear", "correction": "4"}}
        for third in (TimeoutError(), {"a1": ""}, {"a1": "42"}, correction):
            with self.subTest(third=third):
                readers = Readers(
                    Reader("v", page),
                    Reader("g", page),
                    Reader("x", third),
                    recheck_empty_page=True,
                )
                grade_objective_submission(
                    readers, submission_id="test", image_path=self.image, answer_key=key
                )
                self.assertEqual(len(readers.third.prompts), 1)

    def test_ocr_grid_rejects_misaligned_rows_and_never_invents_a_blank(self):
        ids = ["a", "b", "c", "d", "e"]
        data = digit_fields(
            r"$$\begin{array}{l} = 0 2 = = 8 = ? \\ = 4 \\ \end{array}$$", ids
        )
        self.assertEqual(
            {k: v["literal"] for k, v in data.items()}, {"a": "02", "c": "8", "e": "4"}
        )
        self.assertEqual(digit_fields("=1=2=3=4", ids), {})
        self.assertEqual(digit_fields(r"=1=2=3 \\ 3+4=7", ids), {})
        self.assertEqual(digit_fields("<table><tr><td>42</td></tr></table>", ["a"]), {})

    @patch("pgj.objective_ocr.httpx.Client")
    @patch("pgj.objective_service.evidence_views")
    def test_ocr_only_sees_the_grid_and_replaces_the_third_local_reader(
        self, views, http
    ):
        key = make_key({"kind": "integer", "expected": 8})
        page = {"a1": "8"}
        views.return_value = [
            Evidence("digits", b"grid", "private", {"a1": [0, 0, 1, 1]})
        ]
        post = http.return_value.__enter__.return_value.post
        post.return_value.json.return_value = {
            "model": "glm-ocr",
            "md_results": "$$ =8 $$",
            "usage": {"prompt_tokens": 503, "completion_tokens": 12},
        }
        readers = Readers(
            Reader("v", page),
            Reader("g", [page, {}]),
            Reader("x", page),
            GLMDigitOCR("example"),
        )
        run = grade_objective_submission(
            readers, submission_id="test", image_path=self.image, answer_key=key
        )
        self.assertEqual(run["records"]["a1"]["method"], "page_and_digits")
        self.assertEqual(len(readers.third.prompts), 1)
        self.assertEqual(len(run["calls"]["objective"]), 6)
        self.assertEqual(run["calls"]["objective"][-1]["usage"]["total_tokens"], 515)
        self.assertEqual(post.call_count, 1)
        self.assertTrue(post.call_args.args[0].endswith("/layout_parsing"))
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"model": "glm-ocr", "file": "data:image/jpeg;base64,Z3JpZA=="},
        )
        self.assertNotIn("example", str(run))

    def test_objective_capture_and_display_use_the_same_selected_provider(self):
        from pgj.web import create_app

        readers = Readers(*(Reader(str(i), {}) for i in range(3)))
        with patch("pgj.web.ScanBoxCache") as locator:
            app = create_app(
                self.image.parent, enable_worker=False, objective_readers=readers
            )
            self.assertIs(app.state.worker.vlm_factory(), readers.primary)
            self.assertIs(locator.call_args.args[1](), readers.primary)

    def test_correction_not_joined_or_marked_correct(self):
        data = {"a1": {"status": "written", "literal": "1", "correction": "4"}}
        run = self.run_with(
            make_key({"kind": "integer", "expected": 4}), data, data, data
        )
        self.assertEqual(run["records"]["a1"]["reason"], "correction")

    def test_replay_rejects_mixed_inputs_and_ignores_old_decision(self):
        key = make_key({"kind": "integer", "expected": 54})
        data = {"a1": "56"}
        run = self.run_with(key, data, data, data)
        old = copy.deepcopy(run)
        old["records"]["a1"]["verdict"] = "correct"
        with patch("pgj.objective_service._read", side_effect=AssertionError):
            self.assertEqual(replay_objective_records(old, key), run["records"])
        self.assertEqual(old["records"]["a1"]["verdict"], "correct")
        with self.assertRaises(ValueError):
            replay_objective_records(run, make_key({"kind": "integer", "expected": 56}))
        old["calls"]["objective"][0]["image_sha256"] = "other"
        with self.assertRaises(ValueError):
            replay_objective_records(old, key)

    @patch("pgj.objective_ocr.GLMDigitOCR.layout")
    def test_illustrated_wrong_needs_two_crop_confirmations(self, layout):
        key = make_key({"kind": "integer", "expected": 378, "label": "图上约有多少"})
        key["questions"][0].update(figure_sha256="illustration", title="12.")
        size = {"width": 1200, "height": 1750}
        label = dict(label="text", content="１２、", bbox_2d=[5, 200, 40, 250], **size)
        figure = dict(label="image", bbox_2d=[70, 180, 920, 580], **size)
        for items in (
            [label, figure, label],
            [label, figure, figure],
            [label, {**figure, "width": 1150}],
            [label, {**figure, "bbox_2d": [70, 800, 920, 850]}],
        ):
            self.assertIsNone(
                figure_crop(self.image.read_bytes(), {"layout_details": [items]}, "12")
            )
        page = {"a1": "8"}
        for result, other, reason in (
            ([label, figure], page, "expected_378_got_8"),
            ([label, figure], {"a1": "9"}, "figure_unconfirmed"),
            ([label, figure], {}, "figure_unconfirmed"),
            ([], page, "figure_unconfirmed"),
            (None, page, "figure_unconfirmed"),
        ):
            with self.subTest(result=result, other=other):
                layout.reset_mock()
                layout.return_value = (
                    {"model": "glm-ocr", "layout_details": [result]},
                    1,
                )
                layout.side_effect = TimeoutError() if result is None else None
                readers = Readers(
                    Reader("a", [page, other]),
                    Reader("b", page),
                    Reader("c", page),
                    digit_ocr=GLMDigitOCR("unused"),
                )
                run = grade_objective_submission(
                    readers, image_path=self.image, submission_id="test", answer_key=key
                )
                rec = run["records"]["a1"]
                self.assertEqual(rec["reason"], reason)
                self.assertEqual(rec["review_required"], reason == "figure_unconfirmed")
                self.assertEqual(len(run["calls"]["objective"]), 6 if result else 4)
                self.assertEqual(run["totals"]["failed_calls"], int(result is None))
                layout.assert_called_once()
                self.assertEqual(run["records"], replay_objective_records(run, key))
                self.assertNotIn("378", str(readers.primary.prompts))
                if result:
                    self.assertEqual(rec["evidence_kind"], "figure")
                    self.assertEqual(
                        [r["call"] for r in rec["readings"]], [0, 1, 2, 4, 5]
                    )

    def test_only_wrapped_marks_and_grouped_identifiers_are_equivalent(self):
        key = make_key(
            {"kind": "choice", "accepted": ["√"]},
            {"kind": "choice", "accepted": ["×"]},
            {"kind": "integer", "label": "比赛编号", "expected": 1230},
            {"kind": "integer", "label": "编码的位数", "expected": 1230},
        )
        a = {"a1": "√", "a2": "×", "a3": "12 30", "a4": "12 30"}
        b = {"a1": "V", "a2": "X", "a3": "1 2 30", "a4": "1 2 30"}
        c = {"a1": "（✓）", "a2": "(√)", "a3": "123 0", "a4": "123 0"}
        run = self.run_with(key, a, b, c)
        records = run["records"]
        self.assertEqual(records["a1"]["literal"], "√")
        self.assertEqual(records["a2"]["reason"], "mark_conflict")
        self.assertEqual(records["a3"]["literal"], "1230")
        self.assertEqual(records["a3"]["readings"][0]["literal"], "12 30")
        self.assertTrue(records["a4"]["review_required"])
        for other in ("1-230", "01230", "1\n230", "1231", ""):
            run = self.run_with(key, a, b, {**c, "a3": other})
            self.assertTrue(run["records"]["a3"]["review_required"])

    def test_direction_letter_and_recheck_conflicts_are_not_overruled(self):
        key = make_key({"kind": "choice", "accepted": ["北"]})
        self.assertTrue(
            self.run_with(key, {"a1": "北"}, {"a1": "D"}, {"a1": "北"})["records"][
                "a1"
            ]["review_required"]
        )
        key = make_key({"kind": "integer", "expected": 6})
        run = self.run_with(
            key, [{"a1": "8"}, {"a1": "6"}], [{"a1": "8"}, {"a1": "6"}], {"a1": "6"}
        )
        self.assertEqual(run["records"]["a1"]["reason"], "focused_conflict")

    def test_equal_grid_uses_observed_shapes_and_never_fills_blank(self):
        def grid(pen):
            for y in (480, 548):
                for x in (350, 660):
                    for dy in (0, 8):
                        pen.line((x, y + dy, x + 27, y + dy), fill="black", width=2)

        self.image.write_bytes(jpeg(grid))
        key = make_key(*({"kind": "integer", "expected": 42} for _ in range(4)))
        key["questions"][0]["layout_cols"] = 2
        for field in key["questions"][0]["fields"]:
            field.update(display_template="7×6={{slot}}")
        page = {f"a{x}": "42" for x in range(1, 5)}
        local = {**page, "a1": "43", "a2": ""}
        checks = [page, local, {"a1": "43"}, {"a2": ""}, {"a1": "43"}]
        run = self.run_with(key, checks, checks, [page, local])
        self.assertEqual(run["records"]["a1"]["verdict"], "incorrect")
        self.assertEqual(run["records"]["a1"]["literal"], "43")
        self.assertEqual(run["records"]["a2"]["verdict"], "uncertain")
        self.assertTrue(run["records"]["a2"]["required_blank"])
        self.assertNotIn("7×6", self.readers.primary.prompts[1])
        self.assertEqual(run["records"]["a3"]["verdict"], "correct")
        self.assertEqual(run["records"]["a3"]["evidence_kind"], "digits")

    def test_table_is_not_a_single_bracket(self):
        key = make_key(
            {"kind": "integer", "expected": 6}, {"kind": "integer", "expected": 60}
        )
        key["questions"][0].update(title="完成表格")
        (view,) = evidence_views(jpeg(draw_table), key)
        self.assertEqual(view.kind, "table")
        self.assertEqual(view.boxes["a1"], view.boxes["a2"])
        self.assertEqual(evidence_views(jpeg(), key), [])

    def test_measurement_does_not_take_an_unrelated_grid(self):
        key = make_key(
            {"kind": "integer", "label": "彩带估计长度", "expected_min": 11,
             "expected_max": 13, "basis": "估计范围11～13厘米。"},
            {"kind": "integer", "label": "彩带测量长度", "unit": "厘米", "expected": 12},
            {"kind": "integer", "label": "书本数量", "expected": 3},
        )
        question = key["questions"][0]
        question.update(title="先估一估，再量一量。", layout_cols=2)
        other = question["fields"].pop()
        key["questions"].append({"question_id": "books", "title": "给图书分类", "fields": [other]})
        self.image.write_bytes(jpeg(draw_table))
        page = {"a1": "13cm", "a2": "12厘米", "a3": "3"}
        for text in ("", "把结果整理在表格中。"):
            other["question_text"] = text
            run = self.run_with(key, page, page, page)
            self.assertEqual([c["view"] for c in run["calls"]["objective"]], ["page"] * 3)
            self.assertTrue(all(r["verdict"] == "correct" for r in run["records"].values()))
            self.assertEqual(replay_objective_records(run, key), run["records"])
        # Simulate the old detector attaching a different question's grid.
        wrong = Evidence("table", jpeg(draw_table), "table", {f: [.1, .5, .6, .7] for f in ("a1", "a2")})
        with patch("pgj.objective_service.evidence_views", return_value=[wrong]):
            legacy = self.run_with(key, [page, {}], [page, {}], [page, {"a1": "2"}])
        legacy["frozen_inputs"]["policy_version"] = "objective-consensus-v9"
        self.assertEqual(legacy["records"]["a1"]["reason"], "estimate_conflict")
        self.assertEqual(legacy["records"]["a2"]["reason"], "table_conflict")
        self.assertEqual(replay_objective_records(legacy, key), legacy["records"])
        legacy["frozen_inputs"]["policy_version"] = run["frozen_inputs"]["policy_version"]
        before = copy.deepcopy(legacy)
        self.assertEqual(replay_objective_records(legacy, key), run["records"])
        self.assertEqual(legacy, before)

    def test_repeated_unit_columns_still_require_their_table(self):
        key = make_key(*(
            {"kind": "integer", "label": f"{name}测量（ ）{unit}", "expected": 3}
            for name in ("跳绳", "彩带") for unit in ("米", "厘米")
        ))
        q = key["questions"][0]
        q.update(title="测量下列物品", layout_cols=2)
        self.image.write_bytes(jpeg(draw_table))
        page = {f"a{i}": "3" for i in range(1, 5)}
        for local in (page, {}, {**page, "a1": "4"}):
            run = self.run_with(key, *([[page, local]] * 3))
            rec = run["records"]["a1"]
            self.assertEqual(rec["method"], "page_and_table" if local == page else "table_conflict")
            self.assertEqual(rec["evidence_kind"], "table")
            self.assertEqual(replay_objective_records(run, key), run["records"])
        run["calls"]["objective"][-1]["field_ids"].reverse()
        self.assertEqual(replay_objective_records(run, key), run["records"])
        run["calls"]["objective"][-1]["field_ids"].pop()
        with self.assertRaisesRegex(ValueError, "表格复读"):
            replay_objective_records(run, key)
        # A second grid, even in an ungraded subquestion, makes the crop ambiguous.
        key["questions"].append({"question_id": "drawing", "title": "画图", "fields": [
            {"field_id": "extra", "question_text": "在表格里画出图案。"}
        ]})
        self.assertEqual(evidence_views(self.image.read_bytes(), key), [])

    def test_measurement_needs_more_than_multiple_slots(self):
        key = make_key(*({"kind": "integer", "expected": 4, "label": label}
                         for label in ("线段甲", "线段乙", "线段丙", "线段丁")))
        q = key["questions"][0]
        q.update(title="量一量", layout_cols=2)
        image = jpeg(draw_table)
        self.assertEqual(evidence_views(image, key), [])
        q.update(layout_kind="table")
        self.assertEqual([v.kind for v in evidence_views(image, key)], ["table"])
        second = q["fields"].pop()
        key["questions"].append({"question_id": "other", "title": "测量长度", "fields": [second]})
        self.assertEqual(evidence_views(image, key), [])

    def test_worker_uses_approved_key_and_never_saves_overrides(self):
        store = Mock()
        store.photo_path.return_value = self.image
        store.get_answer_key.return_value = make_key(
            {"kind": "integer", "expected": 32}
        )
        readers = Readers(*(Reader(str(i), {"a1": "31"}) for i in range(3)))
        worker = GradingWorker(store, Mock(), objective_readers=readers)
        status = worker._grade_single_page(
            Mock(),
            page_id="p",
            event_id="evt",
            position=1,
            teacher_id="t",
            class_id="c",
            workbook_id="practice",
            page=8,
            student_id="s",
            photo_sha256="hash",
        )
        self.assertEqual(status, "graded")
        run = store.save_submission.call_args.kwargs["run"]
        self.assertEqual(run["scope"], "objective")
        self.assertFalse(build_exception_list([run])["needs_review"])
        self.assertEqual(build_exception_list([run])["clean_submission_ids"], [])
        store.save_field_override.assert_not_called()

    def test_unit_integer_and_unit_choice_consensus_normalizes_case_and_spaces(self):
        key = make_key(
            {"kind": "integer", "expected": 120, "unit": "厘米"},
            {"kind": "choice", "accepted": ["厘米"]},
        )
        run = self.run_with(
            key,
            {"a1": "120 cm", "a2": "CM"},
            {"a1": "120CM", "a2": "cm"},
            {"a1": "120cm", "a2": "Cm"},
        )
        self.assertEqual(run["records"]["a1"]["verdict"], "correct")
        self.assertEqual(run["records"]["a1"]["literal"], "120cm")
        self.assertFalse(run["records"]["a1"]["review_required"])
        self.assertEqual(run["records"]["a2"]["verdict"], "correct")
        self.assertEqual(run["records"]["a2"]["literal"], "cm")
        self.assertFalse(run["records"]["a2"]["review_required"])

        # Compound unit "1米20厘米" is directly graded correct; missing unit "120" is graded incorrect
        run2 = self.run_with(
            key,
            {"a1": "1米20厘米", "a2": "limi"},
            {"a1": "1 米 20 厘米", "a2": "limi"},
            {"a1": "1米20厘米", "a2": "limi"},
        )
        self.assertEqual(run2["records"]["a1"]["verdict"], "correct")
        self.assertEqual(run2["records"]["a2"]["verdict"], "correct")

        run3 = self.run_with(
            key,
            {"a1": "120", "a2": "m"},
            {"a1": "120", "a2": "m"},
            {"a1": "120", "a2": "m"},
        )
        self.assertEqual(run3["records"]["a1"]["verdict"], "incorrect")
        self.assertTrue(run3["records"]["a1"]["reason"].startswith("missing_unit:"))
        self.assertEqual(run3["records"]["a2"]["verdict"], "incorrect")

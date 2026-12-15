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

from pgj.collector_feedback import grade_summary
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
    from pgj.objective_service import Readers, grade_objective_submission
    from pgj.objective_views import Evidence, evidence_views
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
        self.assertEqual(result["grade"], "客观题全对")
        self.assertIn("仅批客观题", result["summary"])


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
        def table(draw):
            for x in (200, 400, 800):
                draw.line((x, 800, x, 1200), fill="black", width=3)
            for y in (800, 1000, 1200):
                draw.line((200, y, 800, y), fill="black", width=3)

        key = make_key(
            {"kind": "integer", "expected": 6}, {"kind": "integer", "expected": 60}
        )
        key["questions"][0].update(title="完成表格")
        (view,) = evidence_views(jpeg(table), key)
        self.assertEqual(view.kind, "table")
        self.assertEqual(view.boxes["a1"], view.boxes["a2"])
        self.assertEqual(evidence_views(jpeg(), key), [])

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

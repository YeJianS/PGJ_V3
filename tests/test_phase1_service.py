"""Unit tests for Phase 1 answer key schema, drafter, replayable service, and exception list."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

from pgj.answer_key import (
    SCHEMA_VERSION,
    CurriculumCatalog,
    build_transcription_checklist,
    render_teacher_review_markdown,
    validate_answer_key,
)
from pgj.drafter import draft_answer_key_from_blank_page
from pgj.service import GRADING_RUN_SCHEMA, build_exception_list, grade_submission
from pgj.vlm import CallUsage, VLMResponse, extract_json_object


class _FakeVLMClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def call_json(self, **kwargs: Any) -> VLMResponse:
        self.calls.append(kwargs)
        payload = self._responses.pop(0)
        return VLMResponse(
            parsed_json=payload,
            raw_text="{}",
            usage=CallUsage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                latency_ms=500,
                estimated_cost_cny=0.003,
            ),
            model="qwen3-vl-plus",
            input_sha256="deadbeef" * 8,
        )


def _sample_answer_key() -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "workbook_id": "WB-G2A-2025",
        "page": 50,
        "status": "draft",
        "questions": [
            {
                "question_id": "q1",
                "title": "直接写出得数",
                "layout_hint": "1行2列",
                "fields": [
                    {"field_id": "q1_f1", "prompt_label": "42÷7=", "slot_kind": "integer"},
                    {"field_id": "q1_f2", "prompt_label": "64÷8=", "slot_kind": "integer"},
                ],
            },
            {
                "question_id": "q2",
                "title": "解决问题",
                "layout_hint": "解答区",
                "fields": [
                    {"field_id": "q2_f1", "prompt_label": "每个便宜几元", "slot_kind": "open_question"},
                ],
            },
        ],
        "rules": [
            {
                "rule_id": "r1",
                "field_ids": ["q1_f1"],
                "kind": "integer",
                "expected": 6,
                "basis": "42÷7=6",
                "knowledge_ids": ["KP-U01-01"],
                "competency_ids": ["COMP-04"],
            },
            {
                "rule_id": "r2",
                "field_ids": ["q1_f2"],
                "kind": "integer",
                "expected": 8,
                "basis": "64÷8=8",
                "knowledge_ids": ["KP-U01-01"],
                "competency_ids": ["COMP-04"],
            },
            {
                "rule_id": "r3",
                "field_ids": ["q2_f1"],
                "kind": "open_question",
                "basis": "27÷3=9元，10-9=1元",
                "requires_solution": True,
                "knowledge_ids": ["KP-U01-01"],
                "competency_ids": ["COMP-04"],
            },
        ],
    }


class Phase1ServiceTests(unittest.TestCase):
    def test_precheck_failures_are_distinguishable_without_logging_response_text(self) -> None:
        from unittest.mock import patch

        from pgj.vlm import VLMClient, VLMInvalidJSON, VLMOutputTruncated, VLMServiceError

        with patch("pgj.vlm.load_dotenv"), patch("pgj.vlm.httpx.Client") as http:
            client = VLMClient(endpoint="https://example.invalid", api_key="fixture", model="test")
            post = http.return_value.__enter__.return_value.post
            for payload, expected in (
                ({"base_resp": {"status_code": 1}}, VLMServiceError),
                ({"choices": [{"finish_reason": "length", "message": {"content": "..."}}]}, VLMOutputTruncated),
                ({"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}, VLMOutputTruncated),
                ({"choices": [{"finish_reason": "stop", "message": {"content": "?"}}]}, VLMInvalidJSON),
            ):
                post.return_value.json.return_value = payload
                with self.assertRaises(expected):
                    client.call_json(system_prompt="test", user_text="test")
            self.assertEqual(post.call_count, 4)

    def test_extract_json_object_handles_fences_and_trailing_text(self) -> None:
        self.assertEqual(extract_json_object('```json\n{"a": 1}\n```\nextra'), {"a": 1})
        self.assertEqual(extract_json_object('prefix {"x": {"y": 2}} trailing {"z": 3}'), {"x": {"y": 2}})
        self.assertEqual(extract_json_object('<think>let me check {not json}</think>\n{"ok": true}'), {"ok": True})

    def test_curriculum_catalog_and_validation(self) -> None:
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        self.assertEqual(len(cat.competencies), 11)
        self.assertGreaterEqual(len(cat.knowledge), 18)

        ak = _sample_answer_key()
        self.assertEqual(validate_answer_key(ak, catalog=cat), [])

        # Reject coordinates inside answer key
        bad = _sample_answer_key()
        bad["questions"][0]["fields"][0]["box"] = [0, 0, 10, 10]
        errs = validate_answer_key(bad, catalog=cat)
        self.assertTrue(any("coordinates" in e for e in errs))

        # Reject unknown knowledge id
        bad2 = _sample_answer_key()
        bad2["rules"][0]["knowledge_ids"] = ["KP-NONEXISTENT"]
        errs2 = validate_answer_key(bad2, catalog=cat)
        self.assertTrue(any("KP-NONEXISTENT" in e for e in errs2))

        # Accept valid integer range and reject inverted range
        ranged = _sample_answer_key()
        ranged["rules"][0].pop("expected")
        ranged["rules"][0]["expected_min"] = 15
        ranged["rules"][0]["expected_max"] = 20
        self.assertEqual(validate_answer_key(ranged, catalog=cat), [])
        ranged["rules"][0]["expected_min"] = 25
        self.assertTrue(validate_answer_key(ranged, catalog=cat))

    def test_teacher_review_markdown_and_checklist(self) -> None:
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        ak = _sample_answer_key()
        md = render_teacher_review_markdown(ak, catalog=cat)
        self.assertIn("第 50 页答案表核对稿", md)
        self.assertIn("`q1_f1`", md)
        self.assertIn("运算能力", md)

        checklist = build_transcription_checklist(ak)
        self.assertIn("42÷7=", checklist)
        self.assertNotIn("27÷3=9", checklist)  # Must NOT leak answers

    def test_drafter_always_sets_draft_and_filters_hallucinated_ids(self) -> None:
        cat = CurriculumCatalog.load("curriculum-g2a.json")
        step1_resp = {
            "questions": [
                {
                    "question_id": "q1",
                    "title": "直接写出得数",
                    "layout_cols": 2,
                    "fields": [
                        {"field_id": "q1_f1", "prompt_label": "42÷7=", "display_template": "42÷7={{slot}}", "slot_kind": "integer"},
                        {"field_id": "q1_f2", "prompt_label": "64÷8=", "display_template": "64÷8={{slot}}", "slot_kind": "integer"},
                    ],
                },
                _sample_answer_key()["questions"][1],
            ],
            "rules": [
                {
                    "rule_id": "r1",
                    "field_ids": ["q1_f1"],
                    "kind": "integer",
                    "expected": "7",  # Deliberately wrong; Python cross-check must fix to 6
                    "basis": "42÷7",
                },
                {
                    "rule_id": "r2",
                    "field_ids": ["q1_f2"],
                    "kind": "integer",
                    "expected": 8,
                    "basis": "64÷8",
                },
                {
                    "rule_id": "r3",
                    "field_ids": ["q2_f1"],
                    "kind": "open_question",
                    "basis": "placeholder",
                    "requires_solution": True,
                },
            ],
        }
        step2_solve_resp = {
            "solutions": {
                "r3": {
                    "basis": "便宜1元。允许解法：27÷3=9（元），10-9=1（元）。",
                    "requires_solution": True,
                    "ordered_factors": True,
                }
            }
        }
        step3_tag_resp = {
            "tags": {
                "r1": {"knowledge_ids": ["KP-U01-01", "KP-FAKE"], "competency_ids": ["COMP-04"]},
                "r2": {"knowledge_ids": ["KP-U01-01"], "competency_ids": ["COMP-04"]},
                "r3": {"knowledge_ids": ["KP-U01-01"], "competency_ids": ["COMP-04", "COMP-BAD"]},
            }
        }
        client = _FakeVLMClient([step1_resp, step2_solve_resp, step3_tag_resp])
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "blank.png"
            Image.new("RGB", (200, 300), "white").save(img_path)
            ak, errs = draft_answer_key_from_blank_page(client, img_path, page=50, catalog=cat)
        self.assertEqual(errs, [])
        self.assertEqual(ak["status"], "draft")
        self.assertEqual(ak["rules"][0]["expected"], 6)  # Corrected by Python arithmetic verifier
        self.assertEqual(ak["rules"][0]["knowledge_ids"], ["KP-U01-01"])
        self.assertEqual(ak["rules"][2]["competency_ids"], ["COMP-04"])
        self.assertIn("便宜1元", ak["rules"][2]["basis"])
        self.assertTrue(ak["rules"][2]["ordered_factors"])
        self.assertEqual(len(client.calls), 3)
        self.assertIsNone(client.calls[2]["image_bytes"])  # Step 3 tagging must be text-only

        # Grade 3 defaults ordered_factors=False
        cat_g3 = CurriculumCatalog.load("curriculum-g3.json")
        step2_g3 = {"solutions": {"r3": {"basis": "便宜1元。", "requires_solution": True, "ordered_factors": False}}}
        step3_g3 = {"tags": {"r1": {"knowledge_ids": [], "competency_ids": []}}}
        client_g3 = _FakeVLMClient([step1_resp, step2_g3, step3_g3])
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "blank_g3.png"
            Image.new("RGB", (200, 300), "white").save(img_path)
            ak_g3, _ = draft_answer_key_from_blank_page(
                client_g3, img_path, page=10, workbook_id="WB-G3A-2025", catalog=cat_g3
            )
        self.assertFalse(ak_g3["rules"][2]["ordered_factors"])

    def test_replayable_grade_submission_and_exception_list(self) -> None:
        ak = _sample_answer_key()
        client = _FakeVLMClient(
            [
                # Submission 1: all correct
                {
                    "fields": {
                        "q1_f1": {"status": "written", "literal": "6"},
                        "q1_f2": {"status": "written", "literal": "8"},
                        "q2_f1": {"status": "written", "literal": "27÷3=9元\n10-9=1元"},
                    }
                },
                {"judgments": {"r3": {"verdict": "correct", "reason": "两步均正确"}}},
                # Submission 2: 1 incorrect integer, 1 unclear open
                {
                    "fields": {
                        "q1_f1": {"status": "written", "literal": "7"},
                        "q1_f2": {"status": "written", "literal": "8"},
                        "q2_f1": {"status": "unclear", "literal": ""},
                    }
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "student.jpg"
            Image.new("RGB", (200, 300), "white").save(img_path, format="JPEG")
            run1 = grade_submission(client, submission_id="S01", image_path=img_path, answer_key=ak)
            run2 = grade_submission(client, submission_id="S02", image_path=img_path, answer_key=ak)

        self.assertEqual(run1["schema"], GRADING_RUN_SCHEMA)
        self.assertEqual(run1["records"]["q1_f1"]["verdict"], "correct")
        self.assertEqual(run1["records"]["q2_f1"]["verdict"], "correct")
        self.assertEqual(run2["records"]["q1_f1"]["verdict"], "incorrect")
        self.assertEqual(run2["records"]["q2_f1"]["verdict"], "uncertain")
        # Open grader must NOT receive image bytes, and must receive ordered_factors
        self.assertIsNone(client.calls[1]["image_bytes"])
        self.assertIn('"ordered_factors": true', client.calls[1]["user_text"])

        exc = build_exception_list([run1, run2])
        m = exc["teacher_burden_metrics"]
        self.assertEqual(m["clean_submissions"], 1)
        self.assertEqual(m["submissions_needing_review"], 1)
        self.assertEqual(m["total_uncertain_fields"], 1)
        self.assertEqual(m["total_incorrect_fields"], 1)
        self.assertEqual(exc["clean_submission_ids"], ["S01"])
        self.assertEqual(exc["needs_review"][0]["submission_id"], "S02")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for blank-page semantic anchors, question_boxes derivation, and 3-tier fallback crops."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from pgj.answer_key import SCHEMA_VERSION
from pgj.review_context import derive_question_boxes, question_crop
from pgj.vlm import CallUsage, VLMResponse
from pgj.web import create_app


def _make_printed_page_bytes(seed: int, *, add_handwriting: bool = False) -> bytes:
    im = Image.new("RGB", (800, 1200), (248, 248, 245))
    draw = ImageDraw.Draw(im)
    draw.rectangle([30, 30, 770, 1170], outline=(35, 35, 35), width=3)
    for row in range(12):
        y = 90 + row * 85
        offset = ((seed * 37 + row * 29) % 180)
        if seed % 2 == 0:
            draw.rectangle([60 + offset, y, 240 + offset, y + 40], outline=(25, 25, 25), width=3)
            draw.line([300, y + 20, 720, y + 20], fill=(30, 30, 30), width=3)
            for k in range(5):
                x = 320 + k * 75 + ((seed * 13 + row * 7) % 25)
                draw.ellipse([x, y + 5, x + 26, y + 31], outline=(20, 20, 20), width=3)
        else:
            draw.polygon(
                [(90 + offset, y + 40), (160 + offset, y), (230 + offset, y + 40)],
                outline=(25, 25, 25),
                width=3,
            )
            for k in range(4):
                x = 340 + k * 90
                draw.rectangle([x, y, x + 45, y + 45], outline=(20, 20, 20), width=3)
                draw.line([x, y, x + 45, y + 45], fill=(20, 20, 20), width=2)
    if add_handwriting:
        for row in range(4):
            y = 110 + row * 180
            draw.line([420, y, 480, y + 20], fill=(70, 70, 70), width=4)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _DummyVLM:
    def __init__(self) -> None:
        self.calls = 0

    def call_json(self, **kwargs: Any) -> VLMResponse:
        self.calls += 1
        return VLMResponse(
            parsed_json={"slots": {"q1_f1": [320, 240]}},
            raw_text="{}",
            usage=CallUsage(100, 20, 120, 40, 0.0001),
            model="glm-5.3-flash",
            input_sha256="a" * 64,
        )


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class BlankAnchorTests(unittest.TestCase):
    def test_derive_question_boxes_merges_fields_with_padding(self) -> None:
        questions = [
            {"question_id": "q1", "fields": [{"field_id": "q1_f1"}, {"field_id": "q1_f2"}]},
            {"question_id": "q2", "fields": [{"field_id": "q2_f1"}]},
        ]
        anchors = {"q1_f1": [200, 150], "q1_f2": [600, 210]}
        qboxes = derive_question_boxes(questions, anchors)
        self.assertEqual(qboxes["q1"], [40, 75, 760, 285])
        self.assertNotIn("q2", qboxes)

    def test_question_crop_projects_same_layout_and_rejects_mismatched_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blank = Path(tmp) / "blank40.jpg"
            filled = Path(tmp) / "filled40.jpg"
            other = Path(tmp) / "other41.jpg"
            blank.write_bytes(_make_printed_page_bytes(40))
            filled.write_bytes(_make_printed_page_bytes(40, add_handwriting=True))
            other.write_bytes(_make_printed_page_bytes(41))

            crop_same = question_crop(blank, filled, [80, 120, 780, 320])
            self.assertIsNotNone(crop_same)
            assert crop_same is not None
            self.assertLess(abs(crop_same[0] - 80), 40)
            self.assertLess(abs(crop_same[1] - 120), 40)
            self.assertLess(abs(crop_same[2] - 780), 40)
            self.assertLess(abs(crop_same[3] - 320), 40)

            crop_other = question_crop(blank, other, [80, 120, 780, 320])
            self.assertIsNone(crop_other)

    def test_put_slot_anchors_saves_question_boxes_and_supports_tier2_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vlm = _DummyVLM()
            app = create_app(data_dir=Path(tmp), vlm_client_factory=lambda: vlm, enable_worker=False)
            store = app.state.store
            store.create_teacher(
                teacher_id="admin1", username="admin", display_name="管理员", password="secret123", is_admin=True
            )
            store.create_class(class_id="c205", teacher_id="admin1", name="205", workbook_id="WB-G2A-2025")
            store.add_student(student_id="s1", class_id="c205", seat_no="01", name="学生一")

            blank_sha, _ = store.store_photo_bytes(_make_printed_page_bytes(40))
            photo_sha, _ = store.store_photo_bytes(_make_printed_page_bytes(40, add_handwriting=True))
            ak = {
                "schema": SCHEMA_VERSION,
                "workbook_id": "WB-G2A-2025",
                "page": 40,
                "status": "teacher_approved",
                "blank_photo_sha256": blank_sha,
                "questions": [
                    {
                        "question_id": "q1",
                        "title": "1. 填一填",
                        "fields": [
                            {"field_id": "q1_f1", "prompt_label": "空1", "slot_kind": "integer"},
                            {"field_id": "q1_f2", "prompt_label": "空2", "slot_kind": "integer"},
                        ],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "r1",
                        "field_ids": ["q1_f1"],
                        "kind": "integer",
                        "expected": 10,
                        "basis": "10",
                        "knowledge_ids": ["KP-U04-04"],
                        "competency_ids": ["COMP-02"],
                    },
                    {
                        "rule_id": "r2",
                        "field_ids": ["q1_f2"],
                        "kind": "integer",
                        "expected": 20,
                        "basis": "20",
                        "knowledge_ids": ["KP-U04-04"],
                        "competency_ids": ["COMP-02"],
                    },
                ],
            }
            store.save_answer_key(ak, approved_by="admin")
            saved_ak = store.get_answer_key("WB-G2A-2025", 40)
            assert saved_ak is not None

            with TestClient(app) as client:
                self.assertEqual(
                    client.post("/api/auth/login", json={"username": "admin", "password": "secret123"}).status_code, 200
                )
                # Only q1_f1 has an anchor; q1_f2 is intentionally missing its individual anchor
                res = client.put(
                    "/api/answer-keys/40/slot-anchors?workbook_id=WB-G2A-2025",
                    json={"anchors": {"q1_f1": [300, 220]}},
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertTrue(body["saved"])
                self.assertIn("q1", body["question_boxes"])

                # Save a submission where q1_f2 is marked incorrect; requesting its review crop must
                # fall back cleanly to q1's projected question_box with 0 paid VLM calls!
                sub_run = {
                    "schema": "pgj-v3-grading-run-v1",
                    "scope": "objective",
                    "submission_id": "sub-anchor-1",
                    "workbook_id": "WB-G2A-2025",
                    "page": 40,
                    "created_at": "2026-12-21T10:00:00+08:00",
                    "display_questions": saved_ak["questions"],
                    "frozen_inputs": {
                        "photo_sha256": photo_sha,
                        "answer_key_sha256": _sha256_json(saved_ak),
                        "model": ["glm-4.6v"],
                    },
                    "records": {
                        "q1_f1": {"field_id": "q1_f1", "verdict": "correct", "literal": "10", "status": "written"},
                        "q1_f2": {"field_id": "q1_f2", "verdict": "incorrect", "literal": "99", "status": "written"},
                    },
                }
                store.save_submission(
                    submission_id="sub-anchor-1",
                    teacher_id="admin1",
                    class_id="c205",
                    student_id="s1",
                    run=sub_run,
                )
                img_resp = client.get("/api/submissions/sub-anchor-1/highlight/q1?field_id=q1_f2")
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.headers["content-type"], "image/jpeg")
                self.assertEqual(vlm.calls, 0)
                # Ensure the returned crop is a cropped question region (smaller than full 800x1200 page)
                with Image.open(io.BytesIO(img_resp.content)) as cropped:
                    self.assertLess(cropped.size[1], 1200)


if __name__ == "__main__":
    unittest.main()

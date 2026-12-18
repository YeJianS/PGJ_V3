"""End-to-end tests for PGJ V3 Phase 2 web API, legacy collector compatibility, and visual highlight."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from pgj.answer_key import SCHEMA_VERSION
from pgj.vlm import CallUsage, VLMResponse
from pgj.web import create_app


def _make_jpeg_bytes(w: int = 300, h: int = 400) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (245, 245, 240)).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeLocatorVLM:
    def call_json(self, **kwargs: Any) -> VLMResponse:
        return VLMResponse(
            parsed_json={
                "accepted": ["Q", "F1"],
                "literal": "5",
                "question_box": [50, 50, 950, 450],
                "focus_boxes": {"q1_f1": [100, 120, 300, 180]},
            },
            raw_text="{}",
            usage=CallUsage(100, 30, 130, 120, 0.001),
            model="qwen3-vl-plus",
            input_sha256="abc" * 21 + "a",
        )


class Phase2WebTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.app = create_app(
            data_dir=Path(self._tmp.name),
            vlm_client_factory=lambda: _FakeLocatorVLM(),
        )
        self.store = self.app.state.store
        self.store.create_teacher(
            teacher_id="t1", username="teacher1", display_name="张老师", password="pw1"
        )
        self.store.create_teacher(
            teacher_id="t2", username="teacher2", display_name="李老师", password="pw2"
        )
        self.store.create_class(class_id="c205", teacher_id="t1", name="205班")
        self.store.add_student(student_id="s01", class_id="c205", seat_no="01", name="小明")
        self.device_token = self.store.issue_device_token(
            device_id="n150-205", teacher_id="t1", class_id="c205", raw_token="dev-secret-205"
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_health_and_anonymous_401_compat(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")
        # Legacy deployment smoke checks require 401 on anonymous roster & classes
        self.assertEqual(self.client.get("/api/capture-device/roster").status_code, 401)
        self.assertEqual(self.client.get("/api/classes").status_code, 401)

    def test_legacy_collector_protocol_and_idempotency(self) -> None:
        headers = {"Authorization": f"Bearer {self.device_token}"}

        roster = self.client.get("/api/capture-device/roster", headers=headers)
        self.assertEqual(roster.status_code, 200)
        data = roster.json()
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["id"], "c205")
        self.assertEqual(data[0]["students"][0]["name"], "小明")

        img_b64 = base64.b64encode(_make_jpeg_bytes()).decode("ascii")
        payload = {
            "event_id": "evt-001",
            "captured_at": "2026-12-03T10:00:00Z",
            "roster_sha256": data[0]["roster_sha256"],
            "original": img_b64,
            "pages": [img_b64],
        }
        r1 = self.client.post("/api/capture-device/events", json=payload, headers=headers)
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["duplicate"])
        self.assertIs(r1.json()["accepted"], True)
        self.assertEqual(r1.json()["event_id"], payload["event_id"])
        identifier = r1.json()["id"]

        # Idempotent retry must not duplicate
        r2 = self.client.post("/api/capture-device/events", json=payload, headers=headers)
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["duplicate"])
        self.assertEqual(r2.json()["id"], identifier)
        self.assertEqual(r2.json()["seq"], r1.json()["seq"])
        self.assertEqual(self.client.post("/api/capture-device/events", headers=headers,
                                          json={**payload, "pages": []}).status_code, 409)
        status = self.client.get(f"/api/capture-device/events/{identifier}", headers=headers).json()
        self.assertEqual((status["id"], status["event_id"], status["state"]), (identifier, payload["event_id"], "queued"))
        self.assertEqual(status["assets"], [
            {"position": i, "sha256": r1.json()["original_sha256"], "bytes": len(base64.b64decode(img_b64))}
            for i in range(2)
        ])
        self.store.update_capture_event_status(identifier, "failed")
        self.assertEqual(self.client.get(f"/api/capture-device/events/{identifier}", headers=headers).json()["state"],
                         "failed")

        upd = self.client.get("/api/capture-device/updates?after=0&source_entry=true", headers=headers)
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(len(upd.json()["events"]), 1)

        # Keep-alive endpoints for legacy N150 collector
        self.assertEqual(self.client.get("/api/capture-device/feedback", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/api/capture-device/cleanup", headers=headers).json(), [])
        self.assertEqual(self.client.get("/api/capture-device/ota", headers=headers).status_code, 200)

    def test_objective_review_queue_is_independent_of_error_report(self) -> None:
        sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes(500, 700))
        run = {
            "submission_id": "obj", "page": 8, "workbook_id": "WB-G2A-2025",
            "scope": "objective", "excluded_fields": ["drawing"],
            "frozen_inputs": {"photo_sha256": sha}, "totals": {},
            "display_questions": [{"question_id": "q1", "title": "填表", "fields": [
                {"field_id": "a", "prompt_label": "米"}, {"field_id": "b", "prompt_label": "厘米"},
            ]}],
            "records": {
                "a": {"source": "objective", "status": "written", "literal": "7", "verdict": "incorrect",
                      "review_required": False, "reason": "mismatch", "readings": [{"literal": "7"}]},
                "b": {"source": "objective", "status": "blank", "literal": "", "verdict": "uncertain",
                      "review_required": True, "reason": "required_blank",
                      "evidence_box": [0.1, 0.4, 0.9, 0.68], "evidence_kind": "table"},
            },
        }
        self.store.save_submission(submission_id="obj", teacher_id="t1", class_id="c205", student_id="s01", run=run)
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        review = self.client.get("/api/review/exceptions").json()
        self.assertEqual(review["exception_counts"], {"obj": 1})
        fields = {item["field_id"]: item for group in review["groups"] for item in group["items"]}
        self.assertFalse(fields["a"]["review_required"])
        self.assertIsNone(fields["a"]["teacher_verdict"])
        self.assertTrue(fields["b"]["review_required"])
        crop = self.client.get(fields["b"]["highlight_url"])
        self.assertEqual(crop.status_code, 200)
        self.assertLess(Image.open(io.BytesIO(crop.content)).height, 400)
        summary = self.client.get("/api/classes/c205/summary?page=8").json()
        self.assertEqual(summary["page_roster_rows"][0]["total_fields"], 2)
        self.assertEqual(summary["page_roster_rows"][0]["incorrect_fields"], 1)
        for fid in ("a", "b"):
            r = self.client.post(f"/api/submissions/obj/fields/{fid}/override", json={"verdict": "correct"})
            self.assertEqual(r.status_code, 200)
        summary = self.client.get("/api/classes/c205/summary?page=8").json()
        self.assertEqual(summary["page_roster_rows"][0]["status"], "partial")
        self.assertEqual(summary["teacher_burden_metrics"]["clean_submissions"], 0)
        self.assertEqual(summary["teacher_burden_metrics"]["review_fields"], 0)

    def test_objective_review_keeps_initial_answer_separate_from_possible_correction(self) -> None:
        sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes(500, 700))
        run = {
            "submission_id": "edits", "page": 8, "workbook_id": "WB-G2A-2025",
            "scope": "objective", "frozen_inputs": {"photo_sha256": sha}, "totals": {},
            "display_questions": [{"question_id": "q", "title": "填空", "fields": [
                {"field_id": "a", "prompt_label": "总数"},
            ]}],
            "records": {"a": {
                "source": "objective", "status": "unclear", "literal": "",
                "verdict": "uncertain", "review_required": True, "reason": "correction",
                "readings": [{"literal": "12", "correction": "18"}, {"literal": "12"}],
            }},
        }
        self.store.save_submission(submission_id="edits", teacher_id="t1", class_id="c205", student_id="s01", run=run)
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        review = self.client.get("/api/review/exceptions").json()
        record = review["groups"][0]["items"][0]
        self.assertEqual(record["alternatives"], ["12"])
        self.assertEqual(record["corrections"], ["18"])
        self.assertTrue(record["review_required"])
        self.assertIsNone(record["teacher_verdict"])

    def test_teacher_review_highlight_override_and_isolation(self) -> None:
        # Seed answer key & submission for teacher1
        ak = {
            "schema": SCHEMA_VERSION,
            "workbook_id": "WB-G2A-2025",
            "page": 46,
            "status": "draft",
            "questions": [
                {
                    "question_id": "q1",
                    "title": "算一算",
                    "layout_hint": "5行3列",
                    "fields": [{"field_id": "q1_f1", "prompt_label": "( )×9=54", "slot_kind": "integer"}],
                }
            ],
            "rules": [
                {
                    "rule_id": "r1",
                    "field_ids": ["q1_f1"],
                    "kind": "integer",
                    "expected": 6,
                    "basis": "6×9=54",
                    "knowledge_ids": ["KP-U01-01"],
                    "competency_ids": ["COMP-04"],
                }
            ],
        }
        self.store.save_answer_key(ak)
        sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes())
        run = {
            "submission_id": "sub-001",
            "page": 46,
            "workbook_id": "WB-G2A-2025",
            "frozen_inputs": {"photo_sha256": sha},
            "totals": {"estimated_cost_cny": 0.012, "latency_ms": 15000},
            "records": {
                "q1_f1": {
                    "field_id": "q1_f1",
                    "status": "written",
                    "literal": "5",
                    "verdict": "incorrect",
                    "reason": "expected_6_got_5",
                    "knowledge_ids": ["KP-U01-01"],
                }
            },
        }
        self.store.save_submission(
            submission_id="sub-001", teacher_id="t1", class_id="c205", student_id="s01", run=run
        )

        # Login as teacher1
        res = self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        self.assertEqual(res.status_code, 200)

        # Materialize question figure from blank page and serve via /api/answer-keys/figures/{sha}.jpg
        from pgj.drafter import materialize_question_figures

        blank_sha, blank_path = self.store.store_photo_bytes(_make_jpeg_bytes(400, 600))
        ak["blank_photo_sha256"] = blank_sha
        ak["questions"][0]["figure_box"] = [100, 100, 500, 300]
        fig_cnt = materialize_question_figures(blank_path, ak, self.store)
        self.assertEqual(fig_cnt, 1)
        self.assertNotIn("figure_box", ak["questions"][0])
        fig_url = ak["questions"][0]["figure_url"]
        self.assertTrue(fig_url.startswith("/api/answer-keys/figures/"))
        fig_resp = self.client.get(fig_url)
        self.assertEqual(fig_resp.status_code, 200)
        self.assertEqual(fig_resp.headers["content-type"], "image/jpeg")

        # Explicitly approve answer key
        appr = self.client.put("/api/answer-keys/46", json={"answer_key": ak, "approve": True})
        self.assertEqual(appr.status_code, 200)
        self.assertEqual(appr.json()["status"], "teacher_approved")

        # Fetch centralized exception groups & highlighted crop image
        exc = self.client.get("/api/review/exceptions")
        self.assertEqual(exc.status_code, 200)
        groups = exc.json()["groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["field_id"], "q1_f1")
        self.assertEqual(groups[0]["items"][0]["prompt_label"], "( )×9=54")

        hl = self.client.get(groups[0]["items"][0]["highlight_url"])
        self.assertEqual(hl.status_code, 200)
        self.assertEqual(hl.headers["content-type"], "image/jpeg")
        self.assertEqual(hl.headers["cache-control"], "no-store")
        self.assertEqual(exc.json()["exception_counts"], {"sub-001": 1})
        with patch("pgj.visual_audit.render_highlighted_question_crop", side_effect=AssertionError):
            self.assertEqual(self.client.get(groups[0]["items"][0]["highlight_url"]).content, hl.content)

        q_hl = self.client.get(groups[0]["items"][0]["question_highlight_url"])
        self.assertEqual(q_hl.status_code, 200)
        with Image.open(io.BytesIO(hl.content)) as focus_img, Image.open(io.BytesIO(q_hl.content)) as q_img:
            self.assertLess(focus_img.width, q_img.width)
            self.assertLess(focus_img.height, q_img.height)

        # A missing target must never highlight or crop around a neighboring answer.
        with patch("pgj.web.ScanBoxCache.get", return_value={
            "question_box": None, "focus_boxes": {"neighbor": [60, 80, 240, 150]},
        }):
            fallback = self.client.get(groups[0]["items"][0]["highlight_url"])
            with Image.open(io.BytesIO(fallback.content)) as full:
                self.assertEqual(full.size, (300, 400))
                self.assertLess(max(full.getpixel((50, 50))) - min(full.getpixel((50, 50))), 15)
        with patch("pgj.web.ScanBoxCache.get", return_value={
            "question_box": [20, 20, 980, 980], "focus_boxes": {"q1_f1": [100, 120, 300, 180]},
        }):
            response = self.client.get(groups[0]["items"][0]["question_highlight_url"])
            with Image.open(io.BytesIO(response.content)) as question:
                self.assertEqual(question.size, (300, 400))
        unsure = self.client.post("/api/submissions/sub-001/fields/q1_f1/override",
                                  json={"verdict": "uncertain", "note": "两处笔迹重叠"})
        self.assertEqual(unsure.status_code, 200)
        reviewed_item = self.client.get("/api/review/exceptions").json()["groups"][0]["items"][0]
        self.assertEqual(reviewed_item["teacher_verdict"], "uncertain")
        self.assertEqual(reviewed_item["effective_verdict"], "uncertain")

        # Batch override same-question items
        bo = self.client.post(
            "/api/review/batch-override",
            json={"items": [{"submission_id": "sub-001", "field_id": "q1_f1"}], "verdict": "incorrect"},
        )
        self.assertEqual(bo.status_code, 200)
        self.assertEqual(bo.json()["updated"], 1)

        # Class summary includes denominator, error rate, typical wrong answers, and page_stats
        summ = self.client.get("/api/classes/c205/summary").json()
        self.assertEqual(len(summ["page_stats"]), 1)
        self.assertEqual(summ["top_error_fields"][0]["denominator"], 1)
        self.assertEqual(summ["top_error_fields"][0]["typical_wrong_answers"], ["5（1人）"])

        # Teacher 1-click override to correct
        ov = self.client.post(
            "/api/submissions/sub-001/fields/q1_f1/override",
            json={"verdict": "correct", "note": "笔迹确认是6"},
        )
        self.assertEqual(ov.status_code, 200)
        self.assertEqual(ov.json()["teacher_verdict"], "correct")

        # Top KPIs on both summary dashboard and review exceptions must immediately reflect override
        summ_after = self.client.get("/api/classes/c205/summary").json()
        self.assertEqual(summ_after["teacher_burden_metrics"]["clean_submissions"], 1)
        self.assertEqual(summ_after["teacher_burden_metrics"]["total_incorrect_fields"], 0)
        exc_after = self.client.get("/api/review/exceptions").json()
        self.assertEqual(exc_after["teacher_burden_metrics"]["clean_submissions"], 1)
        self.assertEqual(exc_after["teacher_burden_metrics"]["total_incorrect_fields"], 0)
        self.assertEqual(exc_after["exception_counts"], {})
        recolored = self.client.get(groups[0]["items"][0]["highlight_url"])
        self.assertNotEqual(recolored.content, hl.content)
        self.assertEqual(len(list((self.store.data_dir / "highlights").glob("scan-*.json"))), 1)

        # Teacher2 must NOT see teacher1's class or submission
        self.client.post("/api/auth/logout")
        self.client.post("/api/auth/login", json={"username": "teacher2", "password": "pw2"})
        self.assertEqual(self.client.get("/api/classes/c205/summary").status_code, 403)
        self.assertEqual(self.client.get("/api/submissions/sub-001/photo").status_code, 404)
        self.assertEqual(self.client.get(groups[0]["items"][0]["highlight_url"]).status_code, 404)

    def test_review_fallback_requires_matching_key_and_print_on_this_photo(self):
        from pgj.service import _sha256_json
        from PIL import ImageDraw
        import random

        def page(seed):
            rng = random.Random(seed)
            image = Image.new("RGB", (650, 900), "white")
            draw = ImageDraw.Draw(image)
            for y in range(50, 880, 48):
                draw.text((60, y), rng.randbytes(22).hex(), fill="black", font_size=18)
            buf = io.BytesIO()
            image.save(buf, "JPEG")
            return self.store.store_photo_bytes(buf.getvalue())[0]

        blank = page(17)
        key = {"workbook_id": "wb", "page": 4, "blank_photo_sha256": blank,
               "questions": [{"question_id": "q", "fields": [{"field_id": "f"}]}]}
        self.store.save_answer_key(key)
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        response = self.client.put("/api/answer-keys/4/slot-anchors?workbook_id=wb",
                                   json={"anchors": {"f": [500, 500]}})
        self.assertTrue(response.json()["saved"])
        for sid, photo, digest in (("fit", blank, _sha256_json(key)), ("mismatch", page(45), _sha256_json(key)),
                                   ("stale", blank, "other")):
            self.store.save_submission(
                submission_id=sid, teacher_id="t1", class_id="c205", student_id="s01",
                run={"submission_id": sid, "page": 4, "workbook_id": "wb",
                     "frozen_inputs": {"photo_sha256": photo, "answer_key_sha256": digest},
                     "records": {"f": {"verdict": "uncertain", "literal": ""}}},
            )
            with patch("pgj.web.ScanBoxCache.get", return_value={}) as lookup:
                res = self.client.get(f"/api/submissions/{sid}/highlight/q?field_id=f")
                self.assertEqual(res.headers["X-Review-Scope"], "nearby" if sid == "fit" else "page")
                if sid == "fit":
                    self.assertLess(Image.open(io.BytesIO(res.content)).height, 300)
                    # An anchor alone, without a matching local band, is context only.
                    with patch("pgj.review_context.scan_slots", return_value={}):
                        context = self.client.get(f"/api/submissions/{sid}/highlight/q?field_id=f")
                        self.assertEqual(context.headers["X-Review-Scope"], "context")
                    self.assertTrue(all(call.kwargs["cache_only"] for call in lookup.call_args_list))

    def test_student_full_page_and_teacher_crops_share_slots(self):
        from pgj.service import _sha256_json
        from pgj.visual_audit import render_highlighted_question_crop, scan_region
        from PIL import ImageDraw
        import numpy as np
        import random

        rng = random.Random(3)
        blank = Image.new("L", (1000, 1500), 255)
        draw = ImageDraw.Draw(blank)
        for y in range(50, 1450, 50):
            draw.text((55, y), rng.randbytes(32).hex(), fill=0, font_size=20)
        for y in (350, 400, 950):
            draw.rectangle((395, y - 8, 505, y + 36), fill=255)
            draw.arc((405, y, 435, y + 29), 110, 250, fill=0, width=3)
            draw.arc((465, y, 495, y + 29), -70, 70, fill=0, width=3)

        def save(image):
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=95)
            return self.store.store_photo_bytes(buf.getvalue())[0]

        blank_sha = save(blank)
        scan = Image.new("L", blank.size, 255)
        scan.paste(blank, (18, 25))
        ImageDraw.Draw(scan).text((452, 373), "7", fill=0, font_size=26)
        photo_sha = save(scan)
        key = {"workbook_id": "wb", "page": 4, "blank_photo_sha256": blank_sha,
               "questions": [{"question_id": "one", "fields": [{"field_id": "a"}, {"field_id": "b"}]},
                             {"question_id": "two", "fields": [{"field_id": "c"}]}]}
        self.store.save_answer_key(key)
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        response = self.client.put("/api/answer-keys/4/slot-anchors?workbook_id=wb",
                                   json={"anchors": {"a": [450, 243], "b": [450, 276], "c": [450, 643]}})
        self.assertTrue(response.json()["saved"])
        self.store.save_submission(
            submission_id="all", teacher_id="t1", class_id="c205", student_id="s01",
            run={"submission_id": "all", "page": 4, "workbook_id": "wb", "scope": "objective",
                 "frozen_inputs": {"photo_sha256": photo_sha, "answer_key_sha256": _sha256_json(key)},
                 "records": {k: {"verdict": "uncertain" if k == "b" else "incorrect",
                                 "review_required": k == "b", "literal": "private"} for k in "abc"}},
        )
        headers = {"Authorization": f"Bearer {self.device_token}"}
        url = "/api/capture-device/scans/all"
        # Legacy context includes both rows and an incorrect answer box on another row.
        legacy = {"question_box": [20, 30, 960, 900], "focus_boxes": {"a": [400, 500, 520, 600]}}
        with patch("pgj.web.ScanBoxCache.get", return_value=legacy) as lookup, patch(
            "pgj.visual_audit.render_highlighted_question_crop", wraps=render_highlighted_question_crop
        ) as render:
            data = self.client.get(url, headers=headers).json()
            self.assertEqual(data["unlocated"], [])
            self.assertNotIn("private", str(data))
            self.assertEqual([m["verdict"] for m in data["marks"]], ["incorrect", "review", "incorrect"])
            for mark, y in zip(data["marks"], (390, 440, 990), strict=True):
                box = mark["region"]
                self.assertEqual(box["scope"], "field")
                self.assertAlmostEqual(box["x"] + box["width"] / 2, .468, delta=.007)
                self.assertAlmostEqual(box["y"] + box["height"] / 2, y / 1500, delta=.006)
                self.assertLess(box["height"], .05)
            self.assertEqual(self.client.get(url + "/photo", headers=headers).content,
                             self.store.photo_path(photo_sha).read_bytes())

            def crop(fid, index, state, mode="focus"):
                params = {"field_id": fid, "mode": mode}
                if fid == "a":
                    params["state"] = "incorrect"
                res = self.client.get("/api/submissions/all/highlight/one", params=params)
                self.assertEqual(res.status_code, 200)
                args = render.call_args.kwargs
                self.assertEqual(args["field_states"], {fid: state})
                self.assertEqual(list(args["focus_boxes"]), [fid])
                self.assertEqual(scan_region(args["focus_boxes"][fid], "field"), data["marks"][index]["region"])
                image = Image.open(io.BytesIO(res.content))
                if mode == "focus":
                    self.assertEqual(res.headers["X-Review-Scope"], "field")
                    self.assertLess(image.height, 400)
                return np.asarray(image, dtype=int).transpose(2, 0, 1)

            red, green, blue = crop("a", 0, "incorrect")
            self.assertGreater(((red > green + 90) & (red > blue + 90)).sum(), 100)
            crop("b", 1, "uncertain")
            self.client.post("/api/submissions/all/fields/a/override", json={"verdict": "correct"})
            self.assertEqual(self.client.get(url, headers=headers).json()["marks"], data["marks"][1:])
            red, green, blue = crop("a", 0, "correct")  # Old URL must reflect the stored override.
            self.assertGreater(((green > red + 70) & (green > blue + 30)).sum(), 100)
            self.assertTrue(all(call.kwargs["cache_only"] for call in lookup.call_args_list))
            crop("a", 0, "correct", "question")
            self.assertEqual(render.call_args.kwargs["question_box"], legacy["question_box"])
            legacy["question_box"] = [200, 430, 900, 800]
            crop("a", 0, "correct", "question")
            self.assertIsNone(render.call_args.kwargs["question_box"])

    def test_review_warmup_and_restart_reuse_geometry_without_billing(self) -> None:
        sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes())
        records = {
            "q1_f1": {"status": "written", "verdict": "incorrect", "literal": "5", "reason": ""},
            "q2_f1": {"status": "blank", "verdict": "incorrect", "literal": "", "reason": ""},
            "q3_f1": {"status": "written", "verdict": "correct", "literal": "2", "reason": ""},
        }
        self.store.save_submission(
            submission_id="warm", teacher_id="t1", class_id="c205", student_id="s01",
            run={"submission_id": "warm", "page": 1, "workbook_id": "wb",
                 "frozen_inputs": {"photo_sha256": sha}, "records": records,
                 "display_questions": [{"question_id": fid[:2], "fields": [{"field_id": fid}]}
                                       for fid in records]},
        )
        directory = self.store.data_dir / "highlights"
        images = directory / "jpeg" / sha
        def wait_for_image():
            for _ in range(200):
                if list(images.glob("*.jpg")):
                    return next(images.glob("*.jpg"))
                time.sleep(0.01)
            self.fail("expected a pre-rendered crop")

        def app(allow):
            return create_app(self.store.data_dir, enable_worker=False, prelocate_reviews=allow,
                              vlm_client_factory=_FakeLocatorVLM)

        with TestClient(app(True)) as client:
            client.app.state.worker.on_graded("warm", "t1")
            cached = wait_for_image()
            expected = cached.read_bytes()
        self.assertEqual(len(list(directory.glob("scan-*.json"))), 1)
        self.assertEqual(len(list(images.glob("*.jpg"))), 1)
        cached.unlink()
        with patch.object(_FakeLocatorVLM, "call_json") as model, TestClient(app(False)) as client:
            client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
            review = client.get("/api/review/exceptions?workbook_id=wb&page=1").json()
            self.assertEqual(wait_for_image().read_bytes(), expected)
            self.assertEqual(client.get(review["groups"][0]["items"][0]["highlight_url"]).content, expected)
            self.assertEqual([g["field_id"] for g in review["groups"]], ["q1_f1"])
            url = "/api/review/exceptions?workbook_id=wb&page=1&include_correct=1"
            expanded = client.get(url).json()
            self.assertEqual([g["field_id"] for g in expanded["groups"]], ["q1_f1", "q3_f1"])
            for key in ("cards", "teacher_burden_metrics", "exception_counts"):
                self.assertEqual(expanded[key], review[key])
            correct = expanded["groups"][1]["items"][0]
            self.assertFalse(correct["review_required"])
            self.assertEqual(correct["machine_verdict"], "correct")
            for mode in ("highlight_url", "question_highlight_url"):
                self.assertEqual(client.get(correct[mode]).headers["X-Review-Scope"], "page")
            model.assert_not_called()
            self.assertFalse(self.store.get_submission("warm", teacher_id="t1")["overrides"])
            client.post("/api/submissions/warm/fields/q3_f1/override", json={"verdict": "incorrect"})
            changed = client.get(url).json()["groups"][1]["items"][0]
            self.assertEqual(changed["machine_verdict"], "correct")
            self.assertEqual(changed["effective_verdict"], "incorrect")
            self.assertEqual(client.get(changed["highlight_url"]).headers["X-Review-Scope"], "page")
            model.assert_not_called()
            client.post("/api/auth/login", json={"username": "teacher2", "password": "pw2"})
            self.assertEqual(client.get(url).json()["groups"], [])

    def test_blank_image_upload_normalization_and_validation(self) -> None:
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})

        # 1. Invalid bytes -> 422
        bad = self.client.post(
            "/api/answer-keys/draft",
            data={"page": "61", "workbook_id": "WB-G2A-2025"},
            files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        )
        self.assertEqual(bad.status_code, 422)

        # 2. EXIF Orientation=6 (rotated 90 deg CW): stored pixels 1200x900 -> upright 900x1200
        exif_img = Image.new("RGB", (1200, 900), (250, 250, 250))
        exif = exif_img.getexif()
        exif[0x0112] = 6  # Orientation: Rotate 90 CW
        buf = io.BytesIO()
        exif_img.save(buf, format="JPEG", exif=exif)
        r_exif = self.client.post(
            "/api/answer-keys/draft",
            data={"page": "62", "workbook_id": "WB-G2A-2025"},
            files={"file": ("phone.jpg", buf.getvalue(), "image/jpeg")},
        )
        self.assertEqual(r_exif.status_code, 200)
        body_exif = r_exif.json()
        self.assertEqual(body_exif["image_meta"]["width"], 900)
        self.assertEqual(body_exif["image_meta"]["height"], 1200)
        self.assertFalse(body_exif["image_meta"]["low_resolution"])
        self.assertNotIn("image_warning", body_exif)

        img_resp = self.client.get("/api/answer-keys/62/blank-image?workbook_id=WB-G2A-2025")
        self.assertEqual(img_resp.status_code, 200)
        with Image.open(io.BytesIO(img_resp.content)) as saved:
            self.assertEqual(saved.format, "JPEG")
            self.assertEqual(saved.size, (900, 1200))

        # 3. Transparent low-res PNG -> white-background JPEG + low_resolution warning
        rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
        png_buf = io.BytesIO()
        rgba.save(png_buf, format="PNG")
        r_png = self.client.post(
            "/api/answer-keys/draft",
            data={"page": "63", "workbook_id": "WB-G2A-2025"},
            files={"file": ("screen.png", png_buf.getvalue(), "image/png")},
        )
        self.assertEqual(r_png.status_code, 200)
        body_png = r_png.json()
        self.assertTrue(body_png["image_meta"]["low_resolution"])
        self.assertIn("image_warning", body_png)

        png_saved_resp = self.client.get("/api/answer-keys/63/blank-image?workbook_id=WB-G2A-2025")
        with Image.open(io.BytesIO(png_saved_resp.content)) as saved_png:
            self.assertEqual(saved_png.format, "JPEG")
            # Transparent pixels composited onto white (near 255,255,255)
            r_px, g_px, b_px = saved_png.getpixel((10, 10))
            self.assertGreaterEqual(min(r_px, g_px, b_px), 250)

    def test_slot_anchors_manual_drag_save_and_reload(self) -> None:
        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})
        blank_sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes(800, 1000))
        ak = {
            "schema": SCHEMA_VERSION,
            "workbook_id": "WB-G2A-2025",
            "page": 55,
            "status": "draft",
            "blank_photo_sha256": blank_sha,
            "questions": [
                {
                    "question_id": "q1",
                    "title": "1. 口算",
                    "fields": [
                        {"field_id": "q1_f1", "prompt_label": "1+1="},
                        {"field_id": "q1_f2", "prompt_label": "2+2="},
                    ],
                }
            ],
            "rules": [
                {"rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 2},
                {"rule_id": "r2", "field_ids": ["q1_f2"], "kind": "integer", "expected": 4},
            ],
        }
        self.store.save_answer_key(ak)

        # Save dragged q1_f1 (plus invalid fid and out-of-bounds values)
        put1 = self.client.put(
            "/api/answer-keys/55/slot-anchors?workbook_id=WB-G2A-2025",
            json={"anchors": {"q1_f1": [321.4, 654.6], "unknown_f": [100, 100]}},
        )
        self.assertEqual(put1.status_code, 200)
        self.assertEqual(put1.json()["anchors"], {"q1_f1": [321, 655]})

        # Save q1_f2 with clamping, ensuring q1_f1 is preserved
        put2 = self.client.put(
            "/api/answer-keys/55/slot-anchors?workbook_id=WB-G2A-2025",
            json={"anchors": {"q1_f2": [-20, 1200]}},
        )
        self.assertEqual(put2.status_code, 200)
        self.assertEqual(put2.json()["anchors"], {"q1_f1": [321, 655], "q1_f2": [5, 995]})

        # GET returns cached manually adjusted coordinates directly
        got = self.client.get("/api/answer-keys/55/slot-anchors?workbook_id=WB-G2A-2025")
        self.assertEqual(got.status_code, 200)
        self.assertTrue(got.json()["cached"])
        self.assertEqual(got.json()["anchors"], {"q1_f1": [321, 655], "q1_f2": [5, 995]})

    def test_review_exceptions_workbook_tags_and_filter(self) -> None:
        self.store.upsert_workbook(
            workbook_id="WB-KTZYB", name="课堂作业本", grade=3, prefix_tag=""
        )
        self.store.upsert_workbook(
            workbook_id="WB-JDLX", name="经典练习", grade=3, prefix_tag="经典"
        )
        sha, _ = self.store.store_photo_bytes(_make_jpeg_bytes())

        for wb_id, sub_id, page, title, expected, literal in [
            ("WB-KTZYB", "sub-kt-50", 50, "课堂口算", 6, "5"),
            ("WB-KTZYB", "sub-kt-51", 51, "课堂应用", 8, "7"),
            ("WB-JDLX", "sub-jd-50", 50, "经典计算", 9, "4"),
        ]:
            self.store.save_answer_key(
                {
                    "schema": SCHEMA_VERSION,
                    "workbook_id": wb_id,
                    "page": page,
                    "status": "teacher_approved",
                    "questions": [
                        {
                            "question_id": "q1",
                            "title": title,
                            "fields": [{"field_id": "q1_f1", "prompt_label": "填空", "slot_kind": "integer"}],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "r1",
                            "field_ids": ["q1_f1"],
                            "kind": "integer",
                            "expected": expected,
                            "basis": str(expected),
                        }
                    ],
                }
            )
            self.store.save_submission(
                submission_id=sub_id,
                teacher_id="t1",
                class_id="c205",
                student_id="s01",
                run={
                    "submission_id": sub_id,
                    "page": page,
                    "workbook_id": wb_id,
                    "frozen_inputs": {"photo_sha256": sha},
                    "totals": {"estimated_cost_cny": 0.001, "latency_ms": 500},
                    "records": {
                        "q1_f1": {
                            "field_id": "q1_f1",
                            "status": "written",
                            "literal": literal,
                            "verdict": "incorrect",
                            "reason": "mismatch",
                        }
                    },
                },
            )

        self.client.post("/api/auth/login", json={"username": "teacher1", "password": "pw1"})

        # Default latest_only=1 picks a single workbook and does not mix same-page items from different workbooks
        r_latest = self.client.get("/api/review/exceptions?latest_only=1")
        self.assertEqual(r_latest.status_code, 200)
        d_latest = r_latest.json()
        wb_ids = [w["id"] for w in d_latest["available_workbooks"]]
        self.assertEqual(set(wb_ids), {"WB-KTZYB", "WB-JDLX"})
        self.assertIn(d_latest["selected_workbook_id"], {"WB-KTZYB", "WB-JDLX"})
        self.assertEqual(len(d_latest["groups"]), 1)
        self.assertEqual(d_latest["groups"][0]["workbook_id"], d_latest["selected_workbook_id"])

        # Filtering by WB-KTZYB isolates its pages (50, 51) and tags each group with workbook info
        r_kt = self.client.get("/api/review/exceptions?workbook_id=WB-KTZYB&page=50")
        self.assertEqual(r_kt.status_code, 200)
        d_kt = r_kt.json()
        self.assertEqual(d_kt["selected_workbook_id"], "WB-KTZYB")
        self.assertEqual(set(d_kt["available_pages"]), {50, 51})
        self.assertEqual(len(d_kt["groups"]), 1)
        self.assertEqual(d_kt["groups"][0]["workbook_id"], "WB-KTZYB")
        self.assertEqual(d_kt["groups"][0]["workbook_name"], "课堂作业本")
        self.assertEqual(d_kt["groups"][0]["question_title"], "课堂口算")

        # Filtering by WB-JDLX isolates its page (50) and includes workbook_tag
        r_jd = self.client.get("/api/review/exceptions?workbook_id=WB-JDLX&page=50")
        self.assertEqual(r_jd.status_code, 200)
        d_jd = r_jd.json()
        self.assertEqual(d_jd["selected_workbook_id"], "WB-JDLX")
        self.assertEqual(d_jd["available_pages"], [50])
        self.assertEqual(len(d_jd["groups"]), 1)
        self.assertEqual(d_jd["groups"][0]["workbook_name"], "经典练习")
        self.assertEqual(d_jd["groups"][0]["workbook_tag"], "经典")

        # Viewing all workbooks on page 50 keeps both workbooks separated as distinct tagged groups
        r_all = self.client.get("/api/review/exceptions?workbook_id=all&page=50")
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.json()
        self.assertIsNone(d_all["selected_workbook_id"])
        self.assertEqual(len(d_all["groups"]), 2)
        self.assertEqual({g["workbook_name"] for g in d_all["groups"]}, {"课堂作业本", "经典练习"})


if __name__ == "__main__":
    unittest.main()

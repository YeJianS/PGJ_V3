"""Unit tests for fixed grading pages (manual_pages) with blank-page layout verification."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from cat_collector.connection import CaptureSource
from cat_collector.runtime import Collector
from pgj.answer_key import SCHEMA_VERSION
from pgj.blank_routing import matches_blank_layout
from pgj.vlm import CallUsage, VLMResponse
from pgj.web import create_app


def _make_printed_page_bytes(seed: int, *, add_handwriting: bool = False) -> bytes:
    """Create a rich, deterministic 800x1200 synthetic printed page with distinct layout per seed."""
    im = Image.new("RGB", (800, 1200), (248, 248, 245))
    draw = ImageDraw.Draw(im)
    # Border & header pattern distinct by seed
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
        # Simulate student pencil answers across several slots
        for row in range(6):
            y = 110 + row * 140
            draw.line([400, y, 470, y + 25], fill=(70, 70, 70), width=4)
            draw.arc([500, y - 10, 560, y + 30], 0, 270, fill=(65, 65, 65), width=4)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _small_jpeg_b64(color: tuple[int, int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (200, 260), color).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _ScriptedVLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def call_json(self, **kwargs: Any) -> VLMResponse:
        self.calls += 1
        payload = self._responses.pop(0)
        return VLMResponse(
            parsed_json=payload,
            raw_text="{}",
            usage=CallUsage(100, 30, 130, 50, 0.0001),
            model="glm-5.3-flash",
            input_sha256="a" * 64,
        )


def _approved_ak(workbook_id: str, page: int, blank_sha: str | None = None) -> dict[str, Any]:
    ak: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "workbook_id": workbook_id,
        "page": page,
        "status": "teacher_approved",
        "questions": [
            {
                "question_id": "q1",
                "title": f"P{page} 算一算",
                "fields": [{"field_id": "q1_f1", "prompt_label": "9×4=", "slot_kind": "integer"}],
            }
        ],
        "rules": [
            {
                "rule_id": "r1",
                "field_ids": ["q1_f1"],
                "kind": "integer",
                "expected": page,
                "basis": f"P{page}",
                "knowledge_ids": ["KP-U04-04"],
                "competency_ids": ["COMP-02"],
            }
        ],
    }
    if blank_sha:
        ak["blank_photo_sha256"] = blank_sha
    return ak


class ManualPagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.vlm = _ScriptedVLM([])
        self.app = create_app(data_dir=Path(self._tmp), vlm_client_factory=lambda: self.vlm, enable_worker=False)
        self.store = self.app.state.store
        self.worker = self.app.state.worker
        self.client = self.enterContext(TestClient(self.app))
        self.store.create_teacher(
            teacher_id="admin1", username="admin", display_name="管理员", password="secret123", is_admin=True
        )
        self.store.create_class(class_id="c205", teacher_id="admin1", name="205", workbook_id="WB-G2A-2025")
        self.store.add_student(student_id="s205-05", class_id="c205", seat_no="05", name="学生五")
        self.client.post("/api/auth/login", json={"username": "admin", "password": "secret123"})
        dev = self.client.post("/api/devices", json={"device_id": "n150-mp", "class_id": "c205"}).json()
        self.headers = {"Authorization": f"Bearer {dev['token']}"}

    def _fixed_page_with_stamp(
        self, event_id, *, target=2, number="50", vote=("05", False, .10),
        second_stamp=False, manual=True, prefix_required=False, sibling_read=None,
    ):
        """Keep both real page files, but pay for grading only the matching layout."""
        directory = self.store.data_dir / "stamp-routing"
        directory.mkdir(exist_ok=True)
        config = dict(classes=["205"], digits=[[[0] * 20] * 30] * 10)
        if prefix_required:
            config["require_prefix"] = {"205": "other"}
        (directory / (hashlib.sha256(b"n150-mp").hexdigest() + ".json")).write_text(json.dumps(config))
        page = 39 + target
        blank_sha, _ = self.store.store_photo_bytes(_make_printed_page_bytes(page))
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", page, blank_sha), approved_by="admin")
        photos = [_make_printed_page_bytes(i, add_handwriting=True) for i in (40, 41)]
        encoded = [base64.b64encode(p).decode("ascii") for p in photos]
        body = dict(event_id=event_id, captured_at="2026-12-21T09:00:00+08:00",
                    original=encoded[0], pages=encoded, manual_pages=[page])
        if manual:
            body["manual_class_id"] = "c205"
        route = "/api/capture-device/events" + ("/manual" if manual else "")
        self.assertEqual(self.client.post(route, headers=self.headers, json=body).status_code, 200)
        self.vlm._responses = [
            dict(page=page, class_label=None, workbook_prefix=None, student_number=number, student_mark="pencil"),
        ]
        if number in (None, "?"):
            self.vlm._responses.extend([{}, dict(student_number=sibling_read)])
        self.vlm._responses.append({"fields": {"q1_f1": {"status": "written", "literal": str(page)}}})
        with (
            patch("pgj.worker.matches_blank_layout", side_effect=lambda b, p: p == photos[target - 1]),
            patch("pgj.stamp_routing.candidate", side_effect=vote) if callable(vote) else
            patch("pgj.stamp_routing.candidate", return_value=vote),
            patch("pgj.stamp_routing.components", return_value=(None, [1, 2] if second_stamp else [])),
        ):
            self.assertTrue(self.worker.process_one())
        self.assertIsNone(self.store.get_capture_page(f"{event_id}-p{3-target}", teacher_id="admin1"))
        return self.store.get_capture_page(f"{event_id}-p{target}", teacher_id="admin1")

    def test_fixed_right_page_uses_front_stamp_despite_reverse_ink_on_right(self):
        cp = self._fixed_page_with_stamp("fixed-right")
        self.assertEqual((cp["status"], cp["student_id"], cp["detected_student_no"]), ("graded", "s205-05", "05"))
        self.assertEqual(self.vlm.calls, 2)

    def test_fixed_right_page_can_use_strong_front_stamp_when_both_header_reads_empty(self):
        cp = self._fixed_page_with_stamp("empty-read", number="?")
        self.assertEqual((cp["status"], cp["student_id"]), ("graded", "s205-05"))
        self.assertEqual(self.vlm.calls, 4)

    def test_failed_precheck_keeps_only_the_confirmed_page_for_manual_review(self):
        for target in (1, 2):
            event_id = f"precheck-{target}"
            with (
                self.subTest(target=target),
                self.assertLogs("pgj.worker", level="WARNING") as logs,
                patch("pgj.worker.inspect_page_header", side_effect=TimeoutError("private")) as read,
            ):
                cp = self._fixed_page_with_stamp(event_id, target=target)
                read.assert_called_once()
                self.assertEqual(cp["status"], "unknown_student")
                self.assertEqual((cp["class_id"], cp["workbook_id"], cp["page"]),
                                 ("c205", "WB-G2A-2025", 39 + target))
                self.assertIsNone(cp["student_id"])
                self.assertIsNone(cp["submission_id"])
                self.assertFalse(cp["force_unmarked"])
                self.assertEqual(cp["error_message"], "PrecheckFailed")
                self.assertEqual(cp["detected_student_no"], "05")
                self.assertNotIn("private", cp["error_message"])
                event = self.store.get_capture_event(event_id, class_id="c205")
                self.assertEqual((event["status"], event["state"]), ("unknown_student", "identity_review"))
                self.assertEqual(event["page_shas"][target - 1], cp["photo_sha256"])
                self.assertTrue(all(self.store.photo_path(d).is_file() for d in event["page_shas"]))
                self.assertNotIn("private", str(logs.output))
        self.assertEqual(self.vlm.calls, 0)
        self.assertFalse(self.worker.process_one())
        self.assertEqual(self.store.list_submissions_for_teacher("admin1"), [])
        items = self.client.get("/api/capture-pages").json()["items"]
        self.assertEqual(len(items), 2)
        self.assertEqual([item["position"] for item in items if item.get("left_header_url")], [2])
        for item in items:
            self.assertTrue(item["needs_unmarked_confirmation"])
            self.assertIn("整页预检失败", item["error_message"])
            self.assertEqual(item["suggested_student_id"], "s205-05")
            self.assertIsNone(item["student_id"])
            self.assertIn("已批改", item["error_message"])
            path = f"/api/capture-pages/{item['id']}/resolve"
            for body in ({}, {"student_id": "s205-05"}, {"force_unmarked": True},
                         {"student_id": "s205-05", "force_unmarked": False},
                         {"student_id": "other", "force_unmarked": True}):
                self.assertEqual(self.client.post(path, json=body).status_code, 422)
                self.assertFalse(self.worker.process_one())
        self.assertEqual(items, self.client.get("/api/capture-pages").json()["items"])

    def test_failed_precheck_only_suggests_a_verified_unique_student(self):
        cases = (("ambiguous", dict(second_stamp=True)), ("unknown", dict(vote=("06", False, .10))),
                 ("prefix", dict(prefix_required=True)), ("weak", dict(vote=("05", False, .03))))
        with patch("pgj.worker.inspect_page_header", side_effect=ValueError), self.assertLogs("pgj.worker"):
            for name, options in cases:
                cp = self._fixed_page_with_stamp("failed-" + name, **options)
                self.assertEqual(cp["error_message"], "PrecheckFailed")
                self.assertIsNone(cp["student_id"])
                self.assertIsNone(cp["detected_student_no"])
            self.store.add_student(student_id="duplicate", class_id="c205", seat_no="005", name="重复号")
            cp = self._fixed_page_with_stamp("failed-duplicate")
            self.assertIsNone(cp["detected_student_no"])
        self.assertFalse(any(it.get("suggested_student_id") for it in self.client.get("/api/capture-pages").json()["items"]))
        self.assertFalse(self.worker.process_one())
        self.assertEqual(self.vlm.calls, 0)

    def test_replaced_sibling_cannot_prove_that_only_one_page_was_assigned(self):
        blank, _ = self.store.store_photo_bytes(_make_printed_page_bytes(41))
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 41, blank), approved_by="admin")
        photos = [_make_printed_page_bytes(i, add_handwriting=True) for i in (40, 41)]
        event = self.store.record_capture_event(
            event_id="replaced", teacher_id="admin1", class_id="c205", device_id="n150-mp",
            captured_at="2026-12-21T09:00:00+08:00", roster_sha256="r",
            original_bytes=photos[0], page_bytes_list=photos, manual_pages=[41], manual_class_id="c205",
        )
        self.store.photo_path(event["page_shas"][0]).write_bytes(_make_printed_page_bytes(42))
        with self.assertLogs("pgj.worker", level="WARNING"):
            self.assertTrue(self.worker.process_one())
        self.assertEqual(self.vlm.calls, 0)
        self.assertEqual(self.store.get_capture_event("replaced", class_id="c205")["state"], "failed")
        self.assertFalse(self.worker.process_one())

    def test_missing_precheck_client_also_preserves_verified_manual_page(self):
        with (
            self.assertLogs("pgj.worker", level="WARNING"),
            patch.object(self.worker, "vlm_factory", side_effect=ValueError("private")) as factory,
        ):
            cp = self._fixed_page_with_stamp("no-client")
        factory.assert_called_once()
        self.assertEqual((cp["status"], cp["error_message"]), ("unknown_student", "PrecheckFailed"))
        self.assertFalse(self.worker.process_one())

    def test_failed_precheck_does_not_guess_a_target_or_class(self):
        for name, manual, pages, layout in (
            ("unlocked", False, [41], [False, True]),
            ("unverified", True, [41], [None, True]),
            ("double-hit", True, [41], [True, True]),
            ("neither", True, [41], [False, False]),
            ("two-pages", True, [40, 41], [True, False, False, True]),
        ):
            with self.subTest(name=name):
                photos = [_make_printed_page_bytes(i) for i in (40, 41)]
                for p in pages:
                    digest, _ = self.store.store_photo_bytes(photos[p - 40])
                    self.store.save_answer_key(_approved_ak("WB-G2A-2025", p, digest), approved_by="admin")
                self.store.record_capture_event(
                    event_id=name, teacher_id="admin1", class_id="c205", device_id="n150-mp",
                    captured_at="2026-12-21T09:00:00+08:00", roster_sha256="r",
                    original_bytes=photos[0], page_bytes_list=photos, manual_pages=pages,
                    manual_class_id="c205" if manual else None,
                )
                with (
                    self.assertLogs("pgj.worker", level="WARNING"),
                    patch("pgj.worker.matches_blank_layout", side_effect=layout),
                    patch("pgj.worker.inspect_page_header", side_effect=TimeoutError) as read,
                ):
                    self.assertTrue(self.worker.process_one())
                    read.assert_called_once()
                event = self.store.get_capture_event(name, class_id="c205")
                self.assertEqual((event["status"], event["state"], event["pages"]), ("failed", "failed", []))
                self.assertFalse(self.worker.process_one())

    def test_recovered_fixed_page_only_settles_after_explicit_success_and_layout_proof(self):
        for case, layout, expected in (
            ("confirmed", [False, True], "graded"),
            ("both", [True, True], "failed"),
            ("unknown", [None, True], "failed"),
            ("wrong", [True, False], "failed"),
            ("unreadable", OSError("private"), "failed"),
        ):
            with self.subTest(case=case):
                with self.assertLogs("pgj.worker", level="WARNING"), patch(
                    "pgj.worker.inspect_page_header", side_effect=TimeoutError
                ):
                    cp = self._fixed_page_with_stamp(case)
                path = f"/api/capture-pages/{cp['id']}/resolve"

                def requeue():
                    body = {"student_id": "s205-05", "force_unmarked": True}
                    self.assertEqual(self.client.post(path, json=body).status_code, 200)
                    self.assertTrue(self.worker.process_one())
                    self.assertFalse(self.worker.process_one())

                with patch("pgj.worker.grade_submission", side_effect=TimeoutError):
                    requeue()
                self.assertEqual(self.store.get_capture_event(case, class_id="c205")["state"], "failed")
                self.vlm._responses = [{"fields": {"q1_f1": {"status": "written", "literal": "41"}}}]
                with patch("pgj.blank_routing.matches_blank_layout", side_effect=layout):
                    requeue()
                event = self.store.get_capture_event(case, class_id="c205")
                self.assertEqual(event["status"], expected)
                self.assertEqual(event["state"], "complete" if expected == "graded" else "failed")
                self.assertEqual(event["pages"][0]["state"], "graded")
                self.assertEqual(event["number"], "05")
                self.assertEqual(self.store.get_submission(cp["id"], teacher_id="admin1")["page"], 41)

    def test_pending_front_preview_is_cropped_scoped_and_retired_on_resolution(self):
        cp = self._fixed_page_with_stamp("preview", vote=None)
        self.assertEqual(cp["status"], "unknown_student")
        item, = self.client.get("/api/capture-pages").json()["items"]
        url = item["left_header_url"]
        self.assertEqual(url, f"/api/capture-pages/{cp['id']}/left-header")
        response = self.client.get(url)
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        raw = _make_printed_page_bytes(40, add_handwriting=True)
        expected = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as im:
            im.crop((0, 0, 360, 240)).save(expected, format="JPEG", quality=92)
        self.assertEqual(response.content, expected.getvalue())
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(self.store.pending_left_headers([cp["id"]], teacher_id="admin1"), {cp["id"]: digest})
        self.store.create_teacher(teacher_id="other", username="other", display_name="教师", password="secret123")
        other = TestClient(self.app)
        self.addCleanup(other.close)
        self.assertEqual(other.get(url).status_code, 401)
        login = other.post("/api/auth/login", json={"username": "other", "password": "secret123"})
        self.assertEqual(login.status_code, 200)
        self.assertEqual(other.get(url).status_code, 404)
        self.assertEqual(other.get("/api/capture-pages").json()["items"], [])
        path = self.store.photo_path(digest)
        path.write_bytes(_make_printed_page_bytes(42))
        self.assertEqual(self.client.get(url).status_code, 404)
        path.unlink()
        self.assertNotIn("left_header_url", self.client.get("/api/capture-pages").json()["items"][0])
        path.write_bytes(raw)
        resolved = self.client.post(f"/api/capture-pages/{cp['id']}/resolve", json={"student_id": "s205-05"})
        self.assertEqual(resolved.status_code, 200)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertTrue(self.worker.process_one())
        self.assertEqual(self.client.get(url).status_code, 404)
        receipt = self.client.get("/api/capture-device/events/preview", headers=self.headers).json()
        self.assertEqual((receipt["state"], receipt["number"]), ("complete", "05"))
        self.assertIsNone(self.store.get_capture_page(cp["id"], teacher_id="admin1")["detected_student_no"])
        hidden = self.store.get_capture_event("preview", class_id="c205", allowed_class_ids=set())
        self.assertEqual((hidden["pages"], hidden["number"]), ([], None))

    def test_no_header_preview_for_unlocked_or_mismatched_pages(self):
        self._fixed_page_with_stamp("automatic", vote=None, manual=False)
        self._fixed_page_with_stamp("left", vote=None, target=1)
        self._fixed_page_with_stamp("mismatch", vote=None)
        with self.store._conn() as conn:
            conn.execute("UPDATE capture_events SET manual_pages_json='[40]' WHERE event_id='mismatch'")
        items = self.client.get("/api/capture-pages").json()["items"]
        self.assertEqual(len(items), 3)
        for item in items:
            self.assertNotIn("left_header_url", item)
            self.assertEqual(self.client.get(f"/api/capture-pages/{item['id']}/left-header").status_code, 404)

    def test_receipt_reports_only_one_visible_graded_identity_after_reassignment(self):
        cp = self._fixed_page_with_stamp("reassigned")
        self.store.add_student(student_id="s205-08", class_id="c205", seat_no="08", name="学生八")
        self.store.create_class(class_id="c206", teacher_id="admin1", name="206")
        self.store.add_student(student_id="s206-08", class_id="c206", seat_no="08", name="学生八")
        left = dict(page_id="reassigned-p1", event_id="reassigned", position=1, teacher_id="admin1",
                    class_id="c205", workbook_id=cp["workbook_id"], page=40, detected_student_no="05",
                    photo_sha256=hashlib.sha256(_make_printed_page_bytes(40, add_handwriting=True)).hexdigest())

        def receipt(*classes):
            return self.store.get_capture_event("reassigned", class_id="c205", allowed_class_ids=set(classes))

        self.store.upsert_capture_page(**left, student_id="s205-05", status="archived_marked")
        self.store.reassign_submission_student(cp["submission_id"], new_student_id="s205-08")
        self.assertEqual(receipt("c205")["number"], "08")
        self.store.upsert_capture_page(**left, student_id="s205-05", status="discarded")
        self.assertEqual(receipt("c205")["number"], "08")
        self.store.upsert_capture_page(**left, student_id="s205-05", status="graded")
        self.assertIsNone(receipt("c205")["number"])
        left["class_id"] = "c206"
        self.store.upsert_capture_page(**left, student_id="s206-08", status="graded")
        self.assertIsNone(receipt("c205", "c206")["number"])
        self.assertEqual(receipt("c205")["number"], "08")
        self.assertEqual(len(receipt("c205")["pages"]), 1)
        self.assertIsNone(receipt()["number"])

    def test_fixed_stamp_cannot_choose_between_duplicate_active_numbers(self):
        self.store.add_student(student_id="duplicate", class_id="c205", seat_no="005", name="重复号")
        cp = self._fixed_page_with_stamp("duplicate-seat")
        self.assertEqual((cp["status"], cp["student_id"]), ("unknown_student", None))
        self.assertEqual(self.vlm.calls, 1)

    def test_fixed_left_page_still_checks_skipped_right_for_second_stamp(self):
        cp = self._fixed_page_with_stamp("fixed-left", target=1, number="05")
        self.assertEqual((cp["status"], cp["student_id"]), ("graded", "s205-05"))
        self.assertEqual(self.vlm.calls, 2)
        cp = self._fixed_page_with_stamp("second-stamp", target=1, number="05", second_stamp=True)
        self.assertEqual((cp["status"], cp["student_id"]), ("unknown_student", None))
        self.assertEqual(self.vlm.calls, 3)

    def test_two_stamp_candidates_are_only_a_teacher_hint(self):
        def conflict(band, templates, threshold, **kwargs):
            return ("05" if threshold < 23 else "06", False, .10)

        cp = self._fixed_page_with_stamp("two-readings", vote=conflict)
        self.assertEqual(cp["status"], "unknown_student")
        self.assertIn("05、06", cp["error_message"])
        for field in ("detected_student_no", "student_id", "submission_id"):
            self.assertIsNone(cp[field])

    def test_skipped_sibling_cannot_bypass_identity_checks(self):
        for event_id, options in (
            ("unread", dict(vote=None, number="05")),
            ("weak", dict(vote=("05", False, .05), number="05")),
            ("two-stamps", dict(second_stamp=True)),
            ("prefix", dict(prefix_required=True)),
            ("not-on-roster", dict(vote=("06", False, .1))),
            ("left-conflict", dict(number=None, sibling_read="06")),
            ("not-selected", dict(manual=False)),
        ):
            with self.subTest(event_id=event_id):
                cp = self._fixed_page_with_stamp(event_id, **options)
                self.assertIn(cp["status"], ("unknown_student", "unknown_class"))
                self.assertIsNone(cp["student_id"])
                self.assertIsNone(cp["submission_id"])
                reason = {"unread": "未提取", "weak": "把握不足", "two-stamps": "另一页",
                          "prefix": "前缀", "not-on-roster": "在用名单", "left-conflict": "不一致"}.get(event_id)
                if reason:
                    self.assertIn(reason, cp["error_message"])

    def test_matches_blank_layout_distinguishes_same_vs_different_pages(self) -> None:
        blank_40 = _make_printed_page_bytes(40)
        filled_40 = _make_printed_page_bytes(40, add_handwriting=True)
        blank_41 = _make_printed_page_bytes(41)
        res_same = matches_blank_layout(blank_40, filled_40)
        res_diff = matches_blank_layout(blank_40, blank_41)
        if res_same is not None:
            self.assertTrue(res_same)
            self.assertFalse(res_diff)

    def test_single_manual_page_locks_page_and_skips_other_side_without_vlm(self) -> None:
        blank_40 = _make_printed_page_bytes(40)
        filled_40 = _make_printed_page_bytes(40, add_handwriting=True)
        blank_41 = _make_printed_page_bytes(41)
        sha_b40, _ = self.store.store_photo_bytes(blank_40)
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 40, blank_sha=sha_b40), approved_by="admin")

        # Roster exposes approved_pages for collector UI
        roster = self.client.get("/api/capture-device/roster", headers=self.headers).json()
        self.assertEqual(roster[0]["approved_pages"], [40])

        # Even if precheck VLM misreads the page number as student seat '45', layout lock forces P40!
        # And right page (blank_41) is skipped in Pass 0 with 0 VLM calls!
        self.vlm._responses = [
            {
                "page": 45,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "05",
                "student_mark": "q1: 40",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {"fields": {"q1_f1": {"status": "written", "literal": "40"}}},
        ]
        p1 = base64.b64encode(filled_40).decode("ascii")
        p2 = base64.b64encode(blank_41).decode("ascii")
        up = self.client.post(
            "/api/capture-device/events",
            headers=self.headers,
            json={
                "event_id": "evt-mp-single",
                "captured_at": "2026-12-21T09:00:00+08:00",
                "original": p1,
                "pages": [p1, p2],
                "manual_pages": [40],
            },
        )
        self.assertEqual(up.status_code, 200)
        with patch("pgj.worker.matches_blank_layout", side_effect=lambda b, p: p == filled_40):
            with self.assertLogs("pgj.worker", level="INFO") as cm:
                self.assertTrue(self.worker.process_one())
        # Only 2 VLM calls total (1 precheck + 1 grading for left page; 0 calls for skipped right page)
        self.assertEqual(self.vlm.calls, 2)
        self.assertTrue(any("skipped_out_of_scope" in line for line in cm.output), cm.output)
        sub_l = self.store.get_submission("evt-mp-single-p1", teacher_id="admin1")
        self.assertIsNotNone(sub_l)
        self.assertEqual(sub_l["page"], 40)
        self.assertEqual(sub_l["run"]["records"]["q1_f1"]["verdict"], "correct")
        self.assertIsNone(self.store.get_capture_page("evt-mp-single-p2", teacher_id="admin1", is_admin=True))

    def test_single_manual_right_page_inherits_student_number_from_skipped_left_page(self) -> None:
        """When fixed to right page P41 and student number is stamped on skipped left page P40,
        only read the left page header band to share the student number, without grading P40."""
        blank_41 = _make_printed_page_bytes(41)
        left_40 = _make_printed_page_bytes(40, add_handwriting=True)
        right_41 = _make_printed_page_bytes(41, add_handwriting=True)
        sha_b41, _ = self.store.store_photo_bytes(blank_41)
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 41, blank_sha=sha_b41), approved_by="admin")

        # 1. Whole-page precheck on right page P41 returns student_number=None
        # 2. Header-band fallback on right page P41 also returns student_number=None (inside inspect_page_header)
        # 3. Header-band fallback on skipped left page P40 returns student_number="05"
        # 4. Grading call for right page P41
        self.vlm._responses = [
            {
                "page": 41,
                "workbook_prefix": None,
                "class_label": None,
                "student_number": None,
                "student_mark": "q1: 41",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {"student_number": None, "class_label": None},
            {"student_number": "05", "class_label": "205"},
            {"fields": {"q1_f1": {"status": "written", "literal": "41"}}},
        ]
        p1 = base64.b64encode(left_40).decode("ascii")
        p2 = base64.b64encode(right_41).decode("ascii")
        up = self.client.post(
            "/api/capture-device/events",
            headers=self.headers,
            json={
                "event_id": "evt-mp-right-p41",
                "captured_at": "2026-12-21T10:30:00+08:00",
                "original": p1,
                "pages": [p1, p2],
                "manual_pages": [41],
            },
        )
        self.assertEqual(up.status_code, 200)
        with patch("pgj.worker.matches_blank_layout", side_effect=lambda b, p: p == right_41):
            self.assertTrue(self.worker.process_one())
        # Left page P40 stays skipped (never graded or added to capture_pages)
        self.assertIsNone(self.store.get_capture_page("evt-mp-right-p41-p1", teacher_id="admin1", is_admin=True))
        # Right page P41 inherits seat "05" from left page P40 and grades cleanly!
        sub_r = self.store.get_submission("evt-mp-right-p41-p2", teacher_id="admin1")
        self.assertIsNotNone(sub_r)
        self.assertEqual(sub_r["page"], 41)
        self.assertEqual(sub_r["student_id"], "s205-05")
        self.assertEqual(sub_r["run"]["records"]["q1_f1"]["verdict"], "correct")

    def test_dual_manual_pages_grades_both_left_and_right(self) -> None:
        b38 = _make_printed_page_bytes(38)
        b39 = _make_printed_page_bytes(39)
        f38 = _make_printed_page_bytes(38, add_handwriting=True)
        f39 = _make_printed_page_bytes(39, add_handwriting=True)
        sha_b38, _ = self.store.store_photo_bytes(b38)
        sha_b39, _ = self.store.store_photo_bytes(b39)
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 38, blank_sha=sha_b38), approved_by="admin")
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 39, blank_sha=sha_b39), approved_by="admin")

        self.vlm._responses = [
            {
                "page": None,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "05",
                "student_mark": "q1: 38",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {
                "page": 39,
                "workbook_prefix": None,
                "class_label": None,
                "student_number": "05",
                "student_mark": "q1: 39",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {"fields": {"q1_f1": {"status": "written", "literal": "38"}}},
            {"fields": {"q1_f1": {"status": "written", "literal": "39"}}},
        ]
        p1 = base64.b64encode(f38).decode("ascii")
        p2 = base64.b64encode(f39).decode("ascii")
        up = self.client.post(
            "/api/capture-device/events",
            headers=self.headers,
            json={
                "event_id": "evt-mp-dual",
                "captured_at": "2026-12-21T09:05:00+08:00",
                "original": p1,
                "pages": [p1, p2],
                "manual_pages": [39, 38],
            },
        )
        self.assertEqual(up.status_code, 200)
        with patch(
            "pgj.worker.matches_blank_layout",
            side_effect=lambda b, p: (b == b38 and p == f38) or (b == b39 and p == f39),
        ):
            self.assertTrue(self.worker.process_one())
        s1 = self.store.get_submission("evt-mp-dual-p1", teacher_id="admin1")
        s2 = self.store.get_submission("evt-mp-dual-p2", teacher_id="admin1")
        self.assertEqual((s1["page"], s2["page"]), (38, 39))
        self.assertEqual(s1["run"]["records"]["q1_f1"]["verdict"], "correct")
        self.assertEqual(s2["run"]["records"]["q1_f1"]["verdict"], "correct")

    def test_mismatched_old_page_is_never_forced_to_manual_page(self) -> None:
        b40 = _make_printed_page_bytes(40)
        old_26 = _make_printed_page_bytes(26, add_handwriting=True)
        sha_b40, _ = self.store.store_photo_bytes(b40)
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 40, blank_sha=sha_b40), approved_by="admin")

        self.vlm._responses = [
            {
                "page": 26,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "05",
                "student_mark": "q1: 26",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
        ]
        p1 = base64.b64encode(old_26).decode("ascii")
        up = self.client.post(
            "/api/capture-device/events",
            headers=self.headers,
            json={
                "event_id": "evt-mp-old",
                "captured_at": "2026-12-21T09:10:00+08:00",
                "original": p1,
                "pages": [p1],
                "manual_pages": [40],
            },
        )
        self.assertEqual(up.status_code, 200)
        with patch("pgj.worker.matches_blank_layout", return_value=False):
            self.assertTrue(self.worker.process_one())
        cp = self.store.get_capture_page("evt-mp-old-p1", teacher_id="admin1", is_admin=True)
        self.assertEqual(cp["status"], "unknown_page")
        self.assertIn("版面不符", cp["error_message"])
        self.assertIsNone(self.store.get_submission("evt-mp-old-p1", teacher_id="admin1"))

    def test_fallback_without_blank_photo_filters_by_detected_page(self) -> None:
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 40, blank_sha=None), approved_by="admin")
        self.vlm._responses = [
            {
                "page": 40,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "05",
                "student_mark": "q1: 40",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {
                "page": 41,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "05",
                "student_mark": None,
                "is_blank_unwritten": True,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            {"fields": {"q1_f1": {"status": "written", "literal": "40"}}},
        ]
        p1 = _small_jpeg_b64((230, 230, 230))
        p2 = _small_jpeg_b64((240, 240, 240))
        up = self.client.post(
            "/api/capture-device/events",
            headers=self.headers,
            json={
                "event_id": "evt-mp-fallback",
                "captured_at": "2026-12-21T09:12:00+08:00",
                "original": p1,
                "pages": [p1, p2],
                "manual_pages": [40],
            },
        )
        self.assertEqual(up.status_code, 200)
        self.assertTrue(self.worker.process_one())
        self.assertIsNotNone(self.store.get_submission("evt-mp-fallback-p1", teacher_id="admin1"))
        self.assertIsNone(self.store.get_capture_page("evt-mp-fallback-p2", teacher_id="admin1", is_admin=True))

    def test_collector_manual_pages_validation_day_rollover_and_upload_payload(self) -> None:
        with tempfile.TemporaryDirectory() as ctmp:
            rt = Collector(Path(ctmp))
            self.assertIsNone(rt._active_manual_pages())
            self.assertEqual(rt.set_capture_pages([39, 38, 38]), [38, 39])
            self.assertEqual(rt._active_manual_pages(), [38, 39])
            with self.assertRaises(ValueError):
                rt.set_capture_pages([38, 39, 40])
            with self.assertRaises(ValueError):
                rt.set_capture_pages([0])
            # Calendar day rollover resets fixed pages back to automatic
            rt.manual_pages_day = "2026-01-01"
            self.assertIsNone(rt._active_manual_pages())
            self.assertIsNone(rt.manual_pages)

            # Connection upload forwards manual_pages cleanly
            captured: dict[str, Any] = {}
            src = CaptureSource("http://127.0.0.1:8766", "a" * 32)
            src.request = lambda path, body=None, **kw: captured.update(path=path, body=body) or {"accepted": True}
            src.upload(
                {
                    "id": "e1",
                    "captured_at": "2026-12-21T09:00:00+08:00",
                    "roster_sha256": "abc",
                    "manual_pages": [40],
                },
                [b"orig", b"p1"],
            )
            self.assertEqual(captured["path"], "/api/capture-device/events")
            self.assertEqual(captured["body"]["manual_pages"], [40])


if __name__ == "__main__":
    unittest.main()

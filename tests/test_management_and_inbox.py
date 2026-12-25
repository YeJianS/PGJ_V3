"""Unit tests for capture exception inbox (silent D39/blue-star/blank, multi-class, prefix routing) and management APIs."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from pgj.answer_key import SCHEMA_VERSION
from pgj.vlm import CallUsage, VLMResponse
from pgj.web import create_app
from pgj.worker import inspect_blank_source_page


def _jpeg_bytes(color: tuple[int, int, int] = (245, 245, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 260), color).save(buf, format="JPEG")
    return buf.getvalue()


class _ScriptedVLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)

    def call_json(self, **kwargs: Any) -> VLMResponse:
        payload = self._responses.pop(0)
        return VLMResponse(
            parsed_json=payload,
            raw_text="{}",
            usage=CallUsage(100, 30, 130, 50, 0.0001),
            model="glm-5.3-flash",
            input_sha256="a" * 64,
        )


def _approved_ak(workbook_id: str, page: int) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "workbook_id": workbook_id,
        "page": page,
        "status": "teacher_approved",
        "questions": [
            {
                "question_id": "q1",
                "title": "1. 算一算",
                "fields": [{"field_id": "q1_f1", "prompt_label": "9×4=", "slot_kind": "integer"}],
            }
        ],
        "rules": [
            {
                "rule_id": "r1",
                "field_ids": ["q1_f1"],
                "kind": "integer",
                "expected": 36,
                "basis": "9×4=36",
                "knowledge_ids": ["KP-U05-02"],
                "competency_ids": ["COMP-04"],
            }
        ],
    }


class ManagementAndInboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.vlm = _ScriptedVLM([])
        self.app = create_app(
            data_dir=Path(self._tmp),
            vlm_client_factory=lambda: self.vlm,
            enable_worker=False,
        )
        self.store = self.app.state.store
        self.worker = self.app.state.worker
        self.store.create_teacher(
            teacher_id="admin1", username="admin", display_name="管理员", password="pw-admin", is_admin=True
        )
        self.store.create_class(class_id="c205", teacher_id="admin1", name="205班")
        self.store.create_class(class_id="c206", teacher_id="admin1", name="206班")
        self.store.add_student(student_id="s205-01", class_id="c205", seat_no="01", name="张一")
        self.store.add_student(student_id="s206-05", class_id="c206", seat_no="05", name="李五")
        self.client = self.enterContext(TestClient(self.app))
        self.client.post("/api/auth/login", json={"username": "admin", "password": "pw-admin"})

    def test_correct_graded_page_archives_old_review_and_regrades_only_this_photo(self):
        wb = "WB-G2A-2025"
        sha, _ = self.store.store_photo_bytes(_jpeg_bytes())
        self.store.save_answer_key(_approved_ak(wb, 36), approved_by="admin")
        owner = dict(teacher_id="admin1", class_id="c205", student_id="s205-01")
        for pos, page in enumerate((28, 37), 1):
            sid = f"scan-p{pos}"
            self.store.upsert_capture_page(
                page_id=sid, event_id="scan", position=pos, workbook_id=wb, page=page,
                photo_sha256=sha, status="graded", submission_id=sid, **owner,
            )
            self.store.save_submission(submission_id=sid, run={
                "submission_id": sid, "page": page, "workbook_id": wb,
                "frozen_inputs": {"photo_sha256": sha},
                "records": {"q1_f1": {"verdict": "incorrect", "literal": "2"}},
            }, **owner)
        self.store.save_field_override(submission_id="scan-p1", field_id="q1_f1", teacher_verdict="correct",
                                       teacher_note="旧审核", reviewed_by="admin")
        url = "/api/submissions/scan-p1/correct-page"
        self.assertIsNone(self.store.correct_submission_page(
            "scan-p1", teacher_id="someone-else", is_admin=False, page=36))
        self.assertEqual(self.client.post(url, json={"page": 0}).status_code, 422)
        self.assertEqual(self.client.post(url, json={"page": 28}).status_code, 409)
        self.assertEqual(self.client.post("/api/capture-pages/scan-p1/resolve", json={"page": 36}).status_code, 404)
        self.assertEqual(self.client.post(url, json={"page": 36}).json()["status"], "requeued")
        self.assertEqual(self.client.post(url, json={"page": 36}).status_code, 404)
        with self.store._conn() as db:
            archive = db.execute("SELECT * FROM page_corrections").fetchone()
            self.assertEqual(json.loads(archive["overrides_json"])[0]["teacher_note"], "旧审核")
            self.assertEqual(json.loads(archive["submission_json"])["page"], 28)
        self.vlm._responses = [{"fields": {"q1_f1": {"status": "written", "literal": "36"}}}]
        self.assertTrue(self.worker.process_one())
        self.assertFalse(self.worker.process_one())
        cp = self.store.get_capture_page("scan-p1", teacher_id="admin1")
        self.assertEqual(cp["submission_id"], archive["replacement_id"])
        new = self.store.get_submission(cp["submission_id"], teacher_id="admin1")
        self.assertEqual((new["page"], new["photo_sha256"], new["overrides"]), (36, sha, {}))
        self.assertEqual(new["run"]["records"]["q1_f1"]["verdict"], "correct")
        self.assertIsNone(self.store.get_submission("scan-p1", teacher_id="admin1"))
        self.assertEqual(self.store.get_submission("scan-p2", teacher_id="admin1")["page"], 37)
        waiting = self.client.post(f"/api/submissions/{cp['submission_id']}/correct-page", json={"page": 99})
        self.assertEqual(waiting.json()["status"], "awaiting_answer_key")
        self.assertFalse(self.worker.process_one())

    def test_silent_d39_blue_star_and_blank_plus_sibling_inheritance_and_prefix(self) -> None:
        # Add second workbook 《经典练习》 with prefix_tag='经典' and bind both to 206班
        r_wb = self.client.post(
            "/api/workbooks",
            json={
                "id": "WB-G2A-JD",
                "name": "经典练习二上",
                "grade": 2,
                "curriculum_file": "curriculum-g2a.json",
                "prefix_tag": "经典",
            },
        )
        self.assertEqual(r_wb.status_code, 200)
        self.client.put(
            "/api/classes/c206/workbooks",
            json={"workbook_ids": ["WB-G2A-2025", "WB-G2A-JD"], "default_workbook_id": "WB-G2A-2025"},
        )
        self.store.save_answer_key(_approved_ak("WB-G2A-JD", 50), approved_by="admin")

        # Issue multi-class device token authorized for both 205 and 206
        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-multi", "class_id": "c205", "allowed_class_ids": ["c206"]},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}

        # Spread 1: Left page = D39 already marked with blue star (writes class=206, seat=05),
        #           Right page = new homework with handwritten prefix '经典' on P50 (no class/seat written -> inherits!)
        self.vlm._responses = [
            {
                "page": 49,
                "workbook_prefix": None,
                "class_label": "206",
                "student_number": "05",
                "is_blank_unwritten": False,
                "already_teacher_marked": True,
                "has_blue_star": True,
            },
            {
                "page": 50,
                "workbook_prefix": "经典",
                "class_label": None,
                "student_number": None,
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            # Whole-page transcription for right page
            {"fields": {"q1_f1": {"status": "written", "literal": "36"}}},
        ]
        p1 = base64.b64encode(_jpeg_bytes((240, 240, 240))).decode("ascii")
        p2 = base64.b64encode(_jpeg_bytes((250, 250, 245))).decode("ascii")
        up = self.client.post(
            "/api/capture-device/events",
            headers=headers,
            json={"event_id": "evt-spread-1", "captured_at": "2026-12-04T09:00:00Z", "original": p1, "pages": [p1, p2]},
        )
        self.assertEqual(up.status_code, 200)
        self.assertTrue(self.worker.process_one())

        # Left page archived silently with blue_star=True; right page graded under WB-G2A-JD for s206-05!
        inbox = self.client.get("/api/capture-pages?status=actionable").json()
        self.assertEqual(inbox["actionable_count"], 0)
        archived = self.client.get("/api/capture-pages?status=archived_marked").json()
        self.assertEqual(len(archived["items"]), 1)
        self.assertTrue(archived["items"][0]["has_blue_star"])
        self.assertEqual(archived["items"][0]["student_id"], "s206-05")

        sub = self.store.get_submission("evt-spread-1-p2", teacher_id="admin1")
        self.assertIsNotNone(sub)
        self.assertEqual(sub["class_id"], "c206")
        self.assertEqual(sub["student_id"], "s206-05")
        self.assertEqual(sub["workbook_id"], "WB-G2A-JD")
        self.assertEqual(sub["run"]["records"]["q1_f1"]["verdict"], "correct")

        # Spread 2: Blank unwritten page -> discarded directly without saving capture_page or photo file
        p_blank = base64.b64encode(_jpeg_bytes((244, 244, 240))).decode("ascii")
        self.vlm._responses = [
            {
                "page": 51,
                "workbook_prefix": None,
                "class_label": "206",
                "student_number": "05",
                "is_blank_unwritten": True,
                "already_teacher_marked": False,
                "has_blue_star": False,
            }
        ]
        ev_blank = self.client.post(
            "/api/capture-device/events",
            headers=headers,
            json={"event_id": "evt-blank-1", "captured_at": "2026-12-04T09:01:00Z", "original": p_blank, "pages": [p_blank]},
        ).json()
        blank_sha = ev_blank["original_sha256"]
        self.assertTrue(self.store.photo_path(blank_sha).is_file())
        self.assertTrue(self.worker.process_one())
        inbox2 = self.client.get("/api/capture-pages?status=actionable").json()
        self.assertEqual(inbox2["actionable_count"], 0)
        self.assertEqual(inbox2["counts"].get("skipped_blank", 0), 0)
        self.assertFalse(self.store.photo_path(blank_sha).exists())

        # Legacy skipped_blank rows and their unreferenced photos can be purged safely
        legacy_sha, legacy_path = self.store.store_photo_bytes(_jpeg_bytes((240, 240, 236)))
        self.assertTrue(legacy_path.is_file())
        self.store.upsert_capture_page(
            page_id="evt-legacy-blank-p0",
            event_id="evt-legacy-blank",
            position=0,
            teacher_id="admin1",
            class_id="c206",
            workbook_id="WB-G2A-2025",
            page=52,
            student_id="s206-05",
            photo_sha256=legacy_sha,
            status="skipped_blank",
        )
        purged = self.store.purge_skipped_blank_pages()
        self.assertEqual(purged["deleted_pages"], 1)
        self.assertEqual(purged["deleted_photos"], 1)
        self.assertFalse(legacy_path.exists())

    def test_bound_roster_and_unlabeled_class_route_four_classes_and_two_books(self) -> None:
        default_book, classic = "WB-G2A-2025", "WB-G3-JD"
        self.store.upsert_workbook(workbook_id=classic, name="三上经典", grade=3,
                                   curriculum_file="curriculum-g3.json", prefix_tag="经典")
        for name in ("301", "302"):
            self.store.create_class(class_id="c" + name, teacher_id="admin1", name=name)
        classes = ["c205", "c206", "c301", "c302"]
        for cid in classes:
            self.store.add_student(student_id=cid + "-07", class_id=cid, seat_no="07", name="模拟学生")
            self.store.set_class_workbooks(cid, [default_book, classic], default_workbook_id=default_book)
        for wid in (default_book, classic):
            self.store.save_answer_key(_approved_ak(wid, 54), approved_by="fixture")
        original = self.client.post("/api/devices", json={"device_id": "shared", "class_id": "c206"}).json()
        headers = {"Authorization": f"Bearer {original['token']}"}
        settings = {"class_id": "c206", "allowed_class_ids": classes, "unlabeled_class_id": "c205"}
        self.assertEqual(self.client.patch("/api/devices/shared/classes", json=settings).status_code, 200)
        self.assertEqual([r["id"] for r in self.client.get("/api/capture-device/roster", headers=headers).json()], ["c206"])
        img = base64.b64encode(_jpeg_bytes()).decode()
        cases = [(None if cid == "c205" else "班级：" + cid[1:], prefix, cid, wid, "graded")
                 for cid in classes for prefix, wid in ((None, default_book), ("经典", classic))]
        cases += [("?", None, None, None, "unknown_class"), ("303", None, None, None, "unknown_class"),
                  ("20?5", None, None, None, "unknown_class"), ("三（1）班", "经", "c301", None, "unknown_workbook")]
        for index, (label, prefix, cid, wid, status) in enumerate(cases):
            with self.subTest(label=label, prefix=prefix):
                event = f"matrix-{index}"
                self.vlm._responses = [{"page": 54, "class_label": label, "student_number": "07", "workbook_prefix": prefix}]
                if status == "graded":
                    self.vlm._responses.append({"fields": {"q1_f1": {"status": "written", "literal": "36"}}})
                response = self.client.post("/api/capture-device/events", headers=headers, json={
                    "event_id": event, "captured_at": "2026-12-06T09:00:00+08:00", "original": img, "pages": [img]})
                self.assertTrue(response.json()["accepted"])
                self.assertTrue(self.worker.process_one())
                record = self.store.get_capture_page(event + "-p1", teacher_id="admin1")
                self.assertEqual((record["status"], record["class_id"], record["workbook_id"]), (status, cid, wid))
                self.assertEqual(record["student_id"], cid + "-07" if cid else None)
                self.assertEqual(self.vlm._responses, [])

        self.assertEqual(self.client.patch("/api/devices/shared/classes", json={**settings, "unlabeled_class_id":"c404"}).status_code, 422)
        self.client.patch("/api/devices/shared/classes", json={"class_id":"c206", "allowed_class_ids":classes})
        device = self.client.get("/api/devices").json()["devices"][0]
        self.assertEqual(device["unlabeled_class_id"], "c205")
        self.client.patch("/api/devices/shared/classes", json={"class_id":"c206", "allowed_class_ids":["c301"]})
        self.assertIsNone(self.client.get("/api/devices").json()["devices"][0]["unlabeled_class_id"])

    def test_manual_capture_is_authorized_immutable_and_independent_of_the_board(self):
        token = self.store.issue_device_token(
            device_id="shared", teacher_id="admin1", class_id="c206",
            allowed_class_ids=["c205"], unlabeled_class_id="c206",
        )
        headers = {"Authorization": f"Bearer {token}"}
        url = "/api/capture-device/events/manual"
        img = base64.b64encode(_jpeg_bytes()).decode()
        payload = dict(event_id="fixed", captured_at="2026-12-17T09:00:00+08:00",
                       original=img, pages=[img, img])

        def send(**extra):
            return self.client.post(url, headers=headers, json={**payload, **extra})

        self.assertEqual(send().status_code, 422)
        self.assertEqual(send(manual_class_id="c301").status_code, 403)
        self.assertFalse(send(manual_class_id="c205").json()["duplicate"])
        self.assertTrue(send(manual_class_id="c205").json()["duplicate"])
        self.assertEqual(send(manual_class_id="c206").status_code, 409)
        self.assertEqual(self.client.post("/api/capture-device/events", headers=headers,
                                          json=payload).status_code, 409)
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 54), approved_by="fixture")
        self.vlm._responses = [
            dict(page=54, class_label="206", student_number="01", workbook_prefix=None),
            dict(page=55, class_label="?", already_teacher_marked=True, workbook_prefix=None),
            {"fields": {"q1_f1": {"status": "written", "literal": "36"}}},
        ]
        self.assertTrue(self.worker.process_one())
        for pos, status in enumerate(("graded", "archived_marked"), 1):
            page = self.store.get_capture_page(f"fixed-p{pos}", teacher_id="admin1")
            self.assertEqual((page["class_id"], page["student_id"], page["status"]),
                             ("c205", "s205-01", status))
        self.assertEqual(self.client.get("/api/capture-device/events/fixed", headers=headers).json()["state"],
                         "complete")
        self.assertEqual(self.client.get("/api/capture-device/roster", headers=headers).json()[0]["id"], "c206")

        self.assertTrue(send(event_id="revoked", manual_class_id="c205").json()["accepted"])
        self.store.update_device_classes("shared", teacher_id="admin1", class_id="c206", allowed_class_ids=[])
        self.assertTrue(self.worker.process_one())
        page = self.store.get_capture_page("revoked-p1", teacher_id="admin1")
        self.assertEqual((page["status"], page["class_id"], page["student_id"]), ("unknown_class", None, None))

    def test_manual_class_cannot_be_replaced_by_another_classes_workbook_prefix(self):
        self.store.upsert_workbook(workbook_id="other", name="经典", grade=3,
                                   curriculum_file="curriculum-g3.json", prefix_tag="经典")
        self.store.set_class_workbooks("c206", ["other"], default_workbook_id="other")
        token = self.store.issue_device_token(device_id="shared", teacher_id="admin1", class_id="c206",
                                              allowed_class_ids=["c205"], unlabeled_class_id="c205")
        self.vlm._responses = [dict(page=54, class_label=None, student_number="01", workbook_prefix="经典")]
        response = self.client.post("/api/capture-device/events/manual",
            headers={"Authorization": f"Bearer {token}"}, json=dict(event_id="prefix", manual_class_id="c205",
            captured_at="2026-12-17T09:00:00+08:00", original=base64.b64encode(_jpeg_bytes()).decode()))
        self.assertTrue(response.json()["accepted"])
        self.assertTrue(self.worker.process_one())
        page = self.store.get_capture_page("prefix-p1", teacher_id="admin1")
        self.assertEqual((page["status"], page["class_id"], page["workbook_id"]), ("unknown_workbook", "c205", None))

    def test_blank_source_inspection_cannot_choose_workbook(self) -> None:
        _, photo = self.store.store_photo_bytes(_jpeg_bytes())
        for page, expected in ((" 57 ", 57), (0, None), ("?", None), (True, None)):
            with self.subTest(page=page):
                self.vlm._responses = [{"page": page, "workbook_id": "g3", "workbook_prefix": "经典"}]
                info = inspect_blank_source_page(self.vlm, photo)
                self.assertEqual(info, {"page": expected, "is_empty_non_question_page": False})

    def test_source_batch_requires_authorized_immutable_workbook_and_rechecks_upload(self):
        wb = "WB-G2A-2025"
        for wid in ("g3", "unbound"):
            self.store.upsert_workbook(workbook_id=wid, name=wid, grade=3,
                                       curriculum_file="curriculum-g3.json", prefix_tag=wid)
        self.store.set_class_workbooks("c206", [wb, "g3"])
        token = self.store.issue_device_token(device_id="shared", teacher_id="admin1", class_id="c205",
                                              allowed_class_ids=["c206"])
        headers = {"Authorization": f"Bearer {token}"}
        books = "/api/capture-device/source-workbooks"
        url = "/api/capture-device/source-batches"
        self.assertEqual(self.client.get(books).status_code, 401)
        data = self.client.get(books, headers=headers).json()["workbooks"]
        self.assertEqual([d["id"] for d in data], [wb, "g3"])
        self.assertTrue(all(set(d) == {"id", "grade", "name"} for d in data))

        def open_batch(**extra):
            return self.client.post(url, headers=headers, json={"batch_id": "batch", **extra})

        self.assertEqual(open_batch().status_code, 409)
        self.assertEqual(open_batch(workbook_id="unbound").status_code, 403)
        self.assertEqual(open_batch(workbook_id="g3").json()["workbook_id"], "g3")
        self.assertEqual(open_batch(workbook_id="g3").json()["workbook_id"], "g3")
        self.assertEqual(open_batch(workbook_id=wb).status_code, 409)
        self.assertEqual(open_batch().status_code, 409)
        self.store.update_device_classes("shared", teacher_id="admin1", class_id="c205", allowed_class_ids=[])
        self.assertEqual(open_batch(workbook_id="g3").status_code, 403)
        body = {"position": 1, "captured_at": "2026-12-25T08:00:00+08:00",
                "pages": [base64.b64encode(_jpeg_bytes()).decode()]}
        self.assertEqual(self.client.post(url + "/batch/spreads", headers=headers, json=body).status_code, 403)
        with self.store._conn() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM source_spreads").fetchone()[0], 0)

    def test_existing_source_batch_migration_only_allows_replay_and_finish(self):
        from pgj.storage import PGJStore
        token = self.store.issue_device_token(device_id="shared", teacher_id="admin1", class_id="c205")
        headers = {"Authorization": f"Bearer {token}"}
        url = "/api/capture-device/source-batches"
        sha, _ = self.store.store_photo_bytes(_jpeg_bytes())
        with self.store._conn() as conn:
            conn.execute("ALTER TABLE source_batches DROP COLUMN workbook_id")
            conn.execute("INSERT INTO source_batches VALUES ('legacy','shared','admin1','c205','open','now',NULL)")
            conn.execute("INSERT INTO source_spreads VALUES ('legacy',1,'now',?,'now')", (json.dumps([sha]),))
        PGJStore(self.store.data_dir)
        response = self.client.post(url, headers=headers, json={"batch_id": "legacy"})
        self.assertIsNone(response.json()["workbook_id"])
        body = {"position": 1, "captured_at": "2026-12-25T08:00:00+08:00",
                "pages": [base64.b64encode(_jpeg_bytes()).decode()]}
        self.assertEqual(self.client.post(url + "/legacy/spreads", headers=headers, json=body).status_code, 200)
        body["position"] = 2
        self.assertEqual(self.client.post(url + "/legacy/spreads", headers=headers, json=body).status_code, 409)
        self.assertEqual(self.client.post(url + "/legacy/finish", headers=headers, json={}).status_code, 200)
        self.assertEqual(self.store.list_answer_keys(), [])

    def test_inbox_manual_resolve_and_management_apis(self) -> None:
        # Multi-class device uploads page without class_label -> must NOT guess across classes -> unknown_class
        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-m2", "class_id": "c205", "allowed_class_ids": ["c206"]},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 46), approved_by="admin")

        self.vlm._responses = [
            {
                "page": 46,
                "workbook_prefix": None,
                "class_label": None,
                "student_number": "01",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
            # After teacher resolves class + student, worker grades directly
            {"fields": {"q1_f1": {"status": "written", "literal": "36"}}},
        ]
        p1 = base64.b64encode(_jpeg_bytes()).decode("ascii")
        self.client.post(
            "/api/capture-device/events",
            headers=headers,
            json={"event_id": "evt-unk-1", "captured_at": "2026-12-04T09:05:00Z", "original": p1, "pages": [p1]},
        )
        self.assertTrue(self.worker.process_one())

        inbox = self.client.get("/api/capture-pages?status=actionable").json()
        self.assertEqual(inbox["actionable_count"], 1)
        self.assertEqual(inbox["items"][0]["status"], "unknown_class")
        pid = inbox["items"][0]["id"]

        # Teacher resolves in 1 click -> requeued -> worker grades
        res = self.client.post(
            f"/api/capture-pages/{pid}/resolve",
            json={"class_id": "c205", "student_id": "s205-01", "workbook_id": "WB-G2A-2025", "page": 46},
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(self.worker.process_one())
        inbox_after = self.client.get("/api/capture-pages?status=actionable").json()
        self.assertEqual(inbox_after["actionable_count"], 0)
        self.assertIsNotNone(self.store.get_submission(pid, teacher_id="admin1"))

        # Roster bulk import, edit, archive & restore
        imp = self.client.post(
            "/api/classes/c205/students/import",
            json={"text": "学号\t姓名\n02\t王二\n03\t赵三\n"},
        )
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.json()["added"], 2)

        # Conflict on duplicate seat with different name must return 409
        bad_imp = self.client.post("/api/classes/c205/students/import", json={"text": "02\t重名冲突\n"})
        self.assertEqual(bad_imp.status_code, 409)

        # Admin create teacher, toggle disable, reset password, and device revoke
        t_res = self.client.post(
            "/api/admin/teachers",
            json={"username": "t_new", "display_name": "新教师", "password": "secret123", "is_admin": False},
        )
        self.assertEqual(t_res.status_code, 200)
        tid = t_res.json()["teacher"]["id"]
        tog = self.client.post(f"/api/admin/teachers/{tid}/toggle")
        self.assertFalse(tog.json()["enabled"])
        self.assertIsNone(self.store.authenticate_teacher("t_new", "secret123"))

        rev = self.client.post("/api/devices/n150-m2/revoke")
        self.assertEqual(rev.status_code, 200)
        self.assertEqual(self.client.get("/api/capture-device/roster", headers=headers).status_code, 401)

        # Delete answer key page by workbook_id & page
        del_res = self.client.delete("/api/answer-keys/46?workbook_id=WB-G2A-2025")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/api/answer-keys/46?workbook_id=WB-G2A-2025").status_code, 404)

        # Create a non-default workbook with a page, delete workbook -> page becomes unassigned standalone, then reassign!
        wb_add = self.client.post(
            "/api/workbooks",
            json={"id": "WB-TMP", "name": "临时练习", "grade": 3, "curriculum_file": "curriculum-g3.json", "prefix_tag": "临"},
        )
        self.assertEqual(wb_add.status_code, 200)
        self.store.save_answer_key(_approved_ak("WB-TMP", 12), approved_by="admin")
        wb_del = self.client.delete("/api/workbooks/WB-TMP")
        self.assertEqual(wb_del.status_code, 200)
        self.assertEqual(wb_del.json()["detached_pages"], 1)

        # Detached page must still exist under __UNASSIGNED__ and can be reassigned to WB-G2A-2025
        unassigned_list = self.client.get("/api/answer-keys?workbook_id=__UNASSIGNED__").json()
        self.assertEqual(unassigned_list["unassigned_count"], 1)
        self.assertEqual(unassigned_list["answer_keys"][0]["page"], 12)

        re_res = self.client.post(
            "/api/answer-keys/12/reassign",
            json={"workbook_id": "__UNASSIGNED__", "target_workbook_id": "WB-G2A-2025", "target_page": 12},
        )
        self.assertEqual(re_res.status_code, 200)
        self.assertEqual(re_res.json()["answer_key"]["workbook_id"], "WB-G2A-2025")
        self.assertEqual(self.client.get("/api/answer-keys?workbook_id=__UNASSIGNED__").json()["unassigned_count"], 0)

        # Default workbook in use by class must be protected from deletion
        self.assertEqual(self.client.delete("/api/workbooks/WB-G2A-2025").status_code, 409)

        # Change own password: wrong old password -> 400, valid old password -> 200 and new login works
        bad_pw = self.client.post(
            "/api/auth/change-password",
            json={"old_password": "wrong-password", "new_password": "newpass123"},
        )
        self.assertEqual(bad_pw.status_code, 400)
        ok_pw = self.client.post(
            "/api/auth/change-password",
            json={"old_password": "pw-admin", "new_password": "newpass123"},
        )
        self.assertEqual(ok_pw.status_code, 200)
        self.assertIsNone(self.store.authenticate_teacher("admin", "pw-admin"))
        self.assertIsNotNone(self.store.authenticate_teacher("admin", "newpass123"))

    def test_admin_can_view_and_review_other_teachers_classes_while_teachers_stay_isolated(self) -> None:
        self.store.create_teacher(
            teacher_id="t-chen", username="chen", display_name="陈老师", password="pw-chen", is_admin=False
        )
        self.store.create_teacher(
            teacher_id="t-zheng", username="zheng", display_name="郑老师", password="pw-zheng", is_admin=False
        )
        self.store.create_class(class_id="c301", teacher_id="t-chen", name="301班")
        self.store.add_student(student_id="s301-08", class_id="c301", seat_no="08", name="王八")
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 50), approved_by="admin")

        sha, _ = self.store.store_photo_bytes(_jpeg_bytes((240, 240, 235)))
        self.store.save_submission(
            submission_id="sub-c301-1",
            teacher_id="t-chen",
            class_id="c301",
            student_id="s301-08",
            run={
                "workbook_id": "WB-G2A-2025",
                "page": 50,
                "submission_id": "sub-c301-1",
                "student_id": "s301-08",
                "created_at": "2026-12-06T09:00:00+08:00",
                "frozen_inputs": {"photo_sha256": sha},
                "records": {
                    "q1_f1": {
                        "field_id": "q1_f1",
                        "question_id": "q1",
                        "status": "written",
                        "literal": "32",
                        "verdict": "incorrect",
                        "reason": "数值不匹配",
                    }
                },
            },
        )
        self.store.upsert_capture_page(
            page_id="cp-c301-1",
            event_id="evt-c301",
            position=0,
            teacher_id="t-chen",
            class_id="c301",
            workbook_id="WB-G2A-2025",
            page=50,
            student_id=None,
            photo_sha256=sha,
            status="unknown_student",
            error_message="学号缺失",
        )

        # Admin (does not own c301) can view exceptions, summary, photo, override, and capture inbox
        exc = self.client.get("/api/review/exceptions").json()
        self.assertEqual(len(exc["cards"]), 1)
        self.assertEqual(exc["cards"][0]["submission_id"], "sub-c301-1")
        self.assertIn("王八", exc["cards"][0]["student_label"])

        summary_res = self.client.get("/api/classes/c301/summary")
        self.assertEqual(summary_res.status_code, 200)
        self.assertEqual(summary_res.json()["teacher_burden_metrics"]["total_submissions"], 1)

        photo_res = self.client.get("/api/submissions/sub-c301-1/photo")
        self.assertEqual(photo_res.status_code, 200)

        ov_res = self.client.post(
            "/api/submissions/sub-c301-1/fields/q1_f1/override",
            json={"verdict": "correct", "note": "管理员复核通过"},
        )
        self.assertEqual(ov_res.status_code, 200)
        self.assertEqual(ov_res.json()["reviewed_by"], "admin")

        batch_res = self.client.post(
            "/api/review/batch-override",
            json={"items": [{"submission_id": "sub-c301-1", "field_id": "q1_f1"}], "verdict": "incorrect", "note": "批量改判"},
        )
        self.assertEqual(batch_res.status_code, 200)
        self.assertEqual(batch_res.json()["updated"], 1)

        inbox = self.client.get("/api/capture-pages").json()
        self.assertEqual(inbox["actionable_count"], 1)
        self.assertEqual(inbox["items"][0]["id"], "cp-c301-1")
        self.assertEqual(self.client.get("/api/capture-pages/cp-c301-1/photo").status_code, 200)

        resolve_res = self.client.post(
            "/api/capture-pages/cp-c301-1/resolve",
            json={"class_id": "c301", "student_id": "s301-08", "workbook_id": "WB-G2A-2025", "page": 50},
        )
        self.assertEqual(resolve_res.status_code, 200)
        self.assertEqual(resolve_res.json()["item"]["teacher_id"], "t-chen")
        self.assertEqual(resolve_res.json()["item"]["status"], "requeued")

        # Non-admin teacher t-zheng remains strictly isolated from t-chen's class
        other_client = TestClient(self.app)
        other_client.post("/api/auth/login", json={"username": "zheng", "password": "pw-zheng"})
        self.assertEqual(len(other_client.get("/api/review/exceptions").json()["cards"]), 0)
        self.assertEqual(other_client.get("/api/classes/c301/summary").status_code, 403)
        self.assertEqual(other_client.get("/api/submissions/sub-c301-1/photo").status_code, 404)
        self.assertEqual(other_client.get("/api/capture-pages").json()["actionable_count"], 0)

    def test_collector_source_batches_auto_draft_and_g3_competencies(self) -> None:
        import time
        from pgj.answer_key import CurriculumCatalog

        g3 = CurriculumCatalog.load("curriculum-g3.json")
        self.assertEqual(len(g3.competencies), 11)
        self.assertIn("COMP-05", g3.competencies)

        # P54 is already teacher_approved -> must never be overwritten by collector source upload
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 54), approved_by="admin")
        self.store.upsert_workbook(workbook_id="g3", name="三上经典", grade=3,
                                   curriculum_file="curriculum-g3.json", prefix_tag="经典")
        self.store.set_class_workbooks("c206", ["g3"])

        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-src", "class_id": "c205", "allowed_class_ids": ["c206"]},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}

        # Responses: 1) inspect left P54, 2) inspect right P55, 3) drafter step1 for P55, 4) drafter tagging for P55
        self.vlm._responses = [
            {"page": 54, "workbook_id": "WB-G2A-2025", "is_empty_non_question_page": False},
            {"page": 55, "workbook_id": "g3", "workbook_prefix": "经典", "is_empty_non_question_page": False},
            {
                "questions": [
                    {
                        "question_id": "q1",
                        "title": "1. 口算",
                        "fields": [{"field_id": "q1_f1", "prompt_label": "7×8=", "slot_kind": "integer"}],
                    }
                ],
                "rules": [
                    {"rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 56, "basis": "7×8=56"}
                ],
            },
            {"tags": {"r1": {"knowledge_ids": ["KP-U05-02"], "competency_ids": ["COMP-04"]}}},
        ]

        r_open = self.client.post(
            "/api/capture-device/source-batches",
            json={"batch_id": "batch-p54-55", "workbook_id": "WB-G2A-2025"},
            headers=headers,
        )
        self.assertEqual(r_open.status_code, 200)
        self.assertTrue(r_open.json()["accepted"])

        orig_b64 = base64.b64encode(_jpeg_bytes((250, 250, 245))).decode()
        left_b64 = base64.b64encode(_jpeg_bytes((245, 245, 240))).decode()
        right_b64 = base64.b64encode(_jpeg_bytes((240, 245, 245))).decode()

        r_spread = self.client.post(
            "/api/capture-device/source-batches/batch-p54-55/spreads",
            json={
                "position": 0,
                "captured_at": "2026-12-06T09:50:00+08:00",
                "original": orig_b64,
                "pages": [left_b64, right_b64],
            },
            headers=headers,
        )
        self.assertEqual(r_spread.status_code, 200)
        self.assertTrue(r_spread.json()["accepted"])

        # Idempotent retry of same spread
        r_dup = self.client.post(
            "/api/capture-device/source-batches/batch-p54-55/spreads",
            json={
                "position": 0,
                "captured_at": "2026-12-06T09:50:00+08:00",
                "original": orig_b64,
                "pages": [left_b64, right_b64],
            },
            headers=headers,
        )
        self.assertEqual(r_dup.status_code, 200)

        r_fin = self.client.post(
            "/api/capture-device/source-batches/batch-p54-55/finish",
            json={},
            headers=headers,
        )
        self.assertEqual(r_fin.status_code, 200)
        self.assertTrue(r_fin.json()["closed"])

        # Wait briefly for background source inspection & drafting thread
        for _ in range(40):
            ak55 = self.store.get_answer_key("WB-G2A-2025", 55)
            if ak55 and ak55.get("questions"):
                break
            time.sleep(0.05)

        ak54 = self.store.get_answer_key("WB-G2A-2025", 54)
        self.assertEqual(ak54["status"], "teacher_approved")  # Protected!
        unassigned = self.store.list_answer_keys(workbook_id="__UNASSIGNED__")
        self.assertEqual(len(unassigned), 1)

        ak55 = self.store.get_answer_key("WB-G2A-2025", 55)
        self.assertIsNotNone(ak55)
        self.assertIsNone(self.store.get_answer_key("g3", 55))
        self.assertEqual(ak55["status"], "draft")
        self.assertEqual(ak55["rules"][0]["expected"], 56)

        # Verify blank-page display slot-anchors endpoint caches coordinates cleanly without mutating answer_key
        self.vlm._responses = [{"anchors": {"q1_f1": [320, 185]}}]
        anc1 = self.client.get("/api/answer-keys/55/slot-anchors?workbook_id=WB-G2A-2025").json()
        self.assertEqual(anc1["anchors"]["q1_f1"], [320, 185])
        self.assertFalse(anc1.get("cached"))
        anc2 = self.client.get("/api/answer-keys/55/slot-anchors?workbook_id=WB-G2A-2025").json()
        self.assertEqual(anc2["anchors"]["q1_f1"], [320, 185])
        self.assertTrue(anc2.get("cached"))
        self.assertNotIn("box", self.store.get_answer_key("WB-G2A-2025", 55)["questions"][0]["fields"][0])

    def test_source_unknown_page_is_held_and_empty_page_skipped(self):
        token = self.store.issue_device_token(device_id="camera", teacher_id="admin1", class_id="c205")
        headers = {"Authorization": f"Bearer {token}"}
        url = "/api/capture-device/source-batches"
        response = self.client.post(url, headers=headers, json={"batch_id": "b", "workbook_id": "WB-G2A-2025"})
        self.assertEqual(response.status_code, 200)
        self.vlm._responses = [{"page": None}, {"page": 42, "is_empty_non_question_page": True}]
        left = _jpeg_bytes()
        pages = [base64.b64encode(img).decode() for img in (left, _jpeg_bytes((255, 255, 255)))]
        body = {"position": 1, "captured_at": "2026-12-25T08:00:00+08:00", "pages": pages}
        self.assertEqual(self.client.post(url + "/b/spreads", headers=headers, json=body).status_code, 200)
        self.assertEqual(self.store.list_answer_keys("WB-G2A-2025"), [])
        (held,) = self.store.list_answer_keys("__UNASSIGNED__")
        draft = self.store.get_answer_key("__UNASSIGNED__", held["page"])
        self.assertEqual(self.store.photo_path(draft["blank_photo_sha256"]).read_bytes(), left)
        self.assertEqual(self.client.post(url + "/b/finish", headers=headers, json={}).status_code, 200)
        self.assertEqual(self.client.post(url + "/b/spreads", headers=headers, json=body).status_code, 200)
        body["position"] = 2
        self.assertEqual(self.client.post(url + "/b/spreads", headers=headers, json=body).status_code, 409)

    def test_blank_candidate_is_recoverable_and_does_not_count_as_a_grade(self):
        sha, _ = self.store.store_photo_bytes(_jpeg_bytes())
        context = dict(event_id="event", teacher_id="admin1", class_id="c205", workbook_id="WB-G2A-2025",
                       page=50, student_id="s205-01", photo_sha256=sha, status="blank_candidate")
        for pos in (1, 2):
            self.store.upsert_capture_page(page_id=f"candidate{pos}", position=pos, **context,
                                           blank_run={"private_readings": True} if pos == 1 else None)
        self.assertEqual(self.store.build_device_feedback("c205")["assignments"], [])
        self.assertEqual(self.store.list_capture_pages("other", status_filter="blank_candidate")["items"], [])
        self.assertEqual(self.client.get("/api/capture-pages").json()["actionable_count"], 0)
        queue = self.client.get("/api/queue/status").json()["grading_queue"]
        self.assertEqual(queue["blank_candidate"], 2)
        url = "/api/capture-pages?status=blank_candidate"
        inbox = self.client.get(url).json()
        self.assertNotIn("private_readings", str(inbox))
        self.assertEqual(self.client.get(url + "&offset=1").json()["items"], inbox["items"][1:])
        self.assertEqual(self.client.get(url + "&offset=-1").status_code, 422)
        self.assertEqual(self.client.get("/api/capture-pages/candidate1/photo").content, _jpeg_bytes())
        for body in ({"class_id": "c206"}, {"class_id": "c206", "student_id": "s205-01"}):
            self.assertEqual(self.client.post("/api/capture-pages/candidate1/resolve", json=body).status_code, 422)
        self.assertEqual(len(self.client.get(url).json()["items"]), 2)
        response = self.client.post("/api/capture-pages/candidate1/resolve", json={"force_unmarked": False})
        self.assertEqual(response.json()["item"]["status"], "requeued")
        self.assertTrue(self.store.claim_next_requeued_capture_page()["force_unmarked"])
        self.assertEqual(self.client.post("/api/capture-pages/candidate2/discard").status_code, 200)
        self.assertEqual(self.client.get(url).json()["items"], [])
        with self.store._conn() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM blank_candidate_runs").fetchone()[0], 1)

    def test_device_shows_omitted_questions_on_both_roster_and_scan(self):
        token = self.client.post("/api/devices", json={"device_id":"board","class_id":"c205"}).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        sha, _ = self.store.store_photo_bytes(_jpeg_bytes())
        self.store.save_submission(
            submission_id="partial", teacher_id="admin1", class_id="c205", student_id="s205-01",
            run={"workbook_id":"WB-G2A-2025", "page":12, "scope":"objective",
                 "frozen_inputs":{"photo_sha256":sha}, "records":{"a":{"verdict":"correct"}},
                 "excluded_fields":["b","c"], "display_questions":[
                     {"question_id":"one","title":"5. 计算","fields":[{"field_id":"a"}]},
                     {"question_id":"two","title":"6. 作图","fields":[{"field_id":"b"},{"field_id":"c"}]},
                 ]},
        )
        board = self.client.get("/api/capture-device/feedback", headers=headers).json()
        first = board["assignments"][0]["results"][0]["first_scan"]
        self.assertEqual(first["grade"], "已批全对")
        self.assertEqual(first["omission"], {"short": "未批1题", "note": "第6题未批"})
        detail = self.client.get("/api/capture-device/scans/partial", headers=headers).json()
        self.assertEqual(detail["omission"], first["omission"])

    def test_collector_realtime_feedback_and_student_scan_marks(self) -> None:
        self.store.save_answer_key(_approved_ak("WB-G2A-2025", 50), approved_by="admin")
        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-fb", "class_id": "c205", "allowed_class_ids": ["c206"]},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}

        # The installed N150 insists on exactly one bound class during pairing and reconnect.
        rosters = self.client.get("/api/capture-device/roster", headers=headers).json()
        self.assertEqual([r["id"] for r in rosters], ["c205"])
        rosters = self.client.get("/api/capture-device/roster?all_classes=true", headers=headers).json()
        self.assertEqual([r["id"] for r in rosters], ["c205", "c206"])

        sha, _ = self.store.store_photo_bytes(_jpeg_bytes((242, 242, 238)))
        self.store.save_submission(
            submission_id="sub-fb-1",
            teacher_id="admin1",
            class_id="c205",
            student_id="s205-01",
            run={
                "workbook_id": "WB-G2A-2025",
                "page": 50,
                "submission_id": "sub-fb-1",
                "student_id": "s205-01",
                "created_at": "2026-12-06T10:30:00+08:00",
                "frozen_inputs": {"photo_sha256": sha},
                "records": {
                    "q1_f1": {
                        "field_id": "q1_f1",
                        "question_id": "q1",
                        "status": "written",
                        "literal": "32",
                        "verdict": "incorrect",
                        "reason": "数值不匹配",
                    }
                },
            },
        )
        # Also record a teacher-marked archive page for the same student/page (post-correction)
        self.store.upsert_capture_page(
            page_id="arch50",
            event_id="evt-arch",
            position=0,
            teacher_id="admin1",
            class_id="c205",
            workbook_id="WB-G2A-2025",
            page=50,
            student_id="s205-01",
            photo_sha256=sha,
            status="archived_marked",
            has_blue_star=True,
        )

        upd = self.client.get("/api/capture-device/updates?after=0", headers=headers).json()
        self.assertGreaterEqual(upd["revision"], 1)

        fb = self.client.get("/api/capture-device/feedback", headers=headers).json()
        self.assertEqual(fb["class_id"], "c205")
        self.assertEqual(len(fb["assignments"]), 1)
        a0 = fb["assignments"][0]
        self.assertEqual(a0["page"], 50)
        r0 = a0["results"][0]
        self.assertEqual(r0["student_id"], "s205-01")
        self.assertEqual(r0["state"], "graded")
        self.assertIsInstance(r0["captured_at"], float)
        self.assertGreater(r0["captured_at"], 1_700_000_000.0)
        self.assertEqual(r0["first_scan"], {"submission_id": "sub-fb-1", "page": 50, "grade": "错1题", "candidate": False})
        self.assertEqual(r0["archive_scan"], {"submission_id": "cp_arch50", "archived": True, "page": 50})
        self.assertIn("第1题", r0["summary"])
        self.assertEqual(set(r0), {"student_id", "submission_id", "first_scan", "archive_scan", "created",
                                   "captured_at", "updated_at", "state", "summary", "incorrect_questions", "review_questions"})
        self.assertEqual(r0["summary"], "有错：第1题")

        # Student clicks to view scan marks -> 0..1 SVG region returned without answer leakage
        self.vlm._responses = [
            {"question_box": [80, 120, 900, 320], "focus_boxes": {"q1_f1": [200, 160, 340, 230]}},
            {"accepted": ["Q", "F1"]},
            {"literal": "32"},
        ]
        scan_path = "/api/capture-device/scans/sub-fb-1"
        scan_data = self.client.get(scan_path, headers=headers).json()
        deadline = time.monotonic() + 3
        while not scan_data["marks"] and time.monotonic() < deadline:
            time.sleep(0.02)
            scan_data = self.client.get(scan_path, headers=headers).json()
        self.assertEqual(scan_data["incorrect_questions"], ["1"])
        self.assertEqual(len(scan_data["marks"]), 1)
        self.assertEqual(scan_data["marks"][0]["verdict"], "incorrect")
        self.assertLessEqual(scan_data["marks"][0]["region"]["width"], 1.0)
        self.assertEqual(set(scan_data), {"submission_id", "page", "photo_sha256", "summary", "source",
                                         "marks", "unlocated", "incorrect_questions", "review_questions"})
        region = scan_data["marks"][0]["region"]
        self.assertEqual(region["scope"], "field")
        for key, expected in {"x": .182, "y": .147, "width": .176, "height": .096}.items():
            self.assertAlmostEqual(region[key], expected, delta=.005)
        self.assertEqual(scan_data["photo_sha256"], sha)
        self.assertEqual(self.client.get("/api/capture-device/scans/sub-fb-1/photo", headers=headers).status_code, 200)

        # Archive scan viewer also works
        arch_scan = self.client.get("/api/capture-device/scans/cp_arch50", headers=headers)
        self.assertEqual(arch_scan.status_code, 200)
        self.assertEqual(arch_scan.json()["source"], "teacher_marked_archive")
        self.assertEqual(self.client.get("/api/capture-device/scans/cp_arch50/photo", headers=headers).status_code, 200)

        # Teacher overrides q1_f1 to correct -> collector feedback immediately updates to 全对
        self.client.post(
            "/api/submissions/sub-fb-1/fields/q1_f1/override",
            json={"verdict": "correct", "note": "学生已写对"},
        )
        fb2 = self.client.get("/api/capture-device/feedback", headers=headers).json()
        self.assertEqual(fb2["assignments"][0]["results"][0]["first_scan"]["grade"], "全对")
        scan_after = self.client.get("/api/capture-device/scans/sub-fb-1", headers=headers).json()
        self.assertEqual(len(scan_after["marks"]), 0)
        self.assertEqual(scan_after["summary"], "本页作答全部判对")
        self.assertEqual(scan_after["source"], "teacher_review")
        first_edit = self.client.get("/api/capture-device/updates", headers=headers).json()["revision"]
        self.assertGreater(first_edit, upd["revision"])
        self.client.post("/api/submissions/sub-fb-1/fields/q1_f1/override", json={"verdict": "incorrect", "note": ""})
        second_edit = self.client.get(f"/api/capture-device/updates?after={first_edit}", headers=headers).json()
        self.assertGreater(second_edit["revision"], first_edit)
        self.assertEqual(self.client.get(scan_path, headers=headers).json()["marks"], scan_data["marks"])

        # Scan and photo paths require an active student in a device-authorized class.
        token = self.store.issue_device_token(device_id="only-206", teacher_id="admin1", class_id="c206")
        other = {"Authorization": f"Bearer {token}"}
        for path in (scan_path, "/api/capture-device/scans/cp_arch50"):
            for suffix in ("", "/photo"):
                self.assertEqual(self.client.get(path + suffix, headers=other).status_code, 404)
                self.assertEqual(self.client.get(path + suffix).status_code, 401)
        self.assertEqual(self.client.get("/api/capture-device/feedback?class_id=c205", headers=other).status_code, 403)

    def test_device_management_is_admin_only_and_hides_revoked_tokens(self) -> None:
        # Admin creates two devices and revokes one
        d1 = self.client.post("/api/devices", json={"device_id": "n150-live", "class_id": "c205"})
        d2 = self.client.post("/api/devices", json={"device_id": "n150-old", "class_id": "c206"})
        self.assertEqual(d1.status_code, 200)
        self.assertEqual(d2.status_code, 200)
        rev = self.client.post("/api/devices/n150-old/revoke")
        self.assertEqual(rev.status_code, 200)

        # Active list omits revoked device while DB retains history when requested explicitly
        listed = self.client.get("/api/devices")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual([d["device_id"] for d in listed.json()["devices"]], ["n150-live"])
        all_rows = self.store.list_devices_for_teacher("admin1", is_admin=True, include_revoked=True)
        self.assertEqual({d["device_id"] for d in all_rows}, {"n150-live", "n150-old"})
        self.assertEqual(
            self.client.get("/api/capture-device/roster", headers={"Authorization": f"Bearer {d2.json()['token']}"}).status_code,
            401,
        )

        # Non-admin teacher cannot view, issue, edit, or revoke devices
        self.store.create_teacher(
            teacher_id="t-normal", username="normal", display_name="普通教师", password="pw-normal", is_admin=False
        )
        self.store.create_class(class_id="c207", teacher_id="t-normal", name="207班")
        teacher_client = TestClient(self.app)
        self.assertEqual(
            teacher_client.post("/api/auth/login", json={"username": "normal", "password": "pw-normal"}).status_code,
            200,
        )
        self.assertEqual(teacher_client.get("/api/devices").status_code, 403)
        self.assertEqual(
            teacher_client.post("/api/devices", json={"device_id": "n150-t", "class_id": "c207"}).status_code,
            403,
        )
        self.assertEqual(
            teacher_client.patch(
                "/api/devices/n150-live/classes", json={"class_id": "c207", "allowed_class_ids": []}
            ).status_code,
            403,
        )
        self.assertEqual(teacher_client.post("/api/devices/n150-live/revoke").status_code, 403)

    def test_review_exceptions_latest_only_defaults_to_users_most_recent_page(self) -> None:
        self.store.create_teacher(
            teacher_id="t-a", username="ta", display_name="A老师", password="pw-a123", is_admin=False
        )
        self.store.create_teacher(
            teacher_id="t-b", username="tb", display_name="B老师", password="pw-b123", is_admin=False
        )
        self.store.create_class(class_id="c-a", teacher_id="t-a", name="201班")
        self.store.create_class(class_id="c-b", teacher_id="t-b", name="301班")
        self.store.add_student(student_id="sa-1", class_id="c-a", seat_no="01", name="甲")
        self.store.add_student(student_id="sb-1", class_id="c-b", seat_no="01", name="乙")
        sha, _ = self.store.store_photo_bytes(_jpeg_bytes())

        for pg in (40, 41, 52):
            self.store.save_answer_key(_approved_ak("WB-G2A-2025", pg), approved_by="admin")

        def _make_run(sub_id: str, pg: int, wrong: bool = True) -> dict[str, Any]:
            return {
                "submission_id": sub_id,
                "workbook_id": "WB-G2A-2025",
                "page": pg,
                "frozen_inputs": {"photo_sha256": sha},
                "records": {
                    "q1_f1": {
                        "field_id": "q1_f1",
                        "status": "written",
                        "literal": "35" if wrong else "36",
                        "verdict": "incorrect" if wrong else "correct",
                        "reason": "wrong" if wrong else "ok",
                    }
                },
            }

        # Teacher A submits page 41 first, then page 40 later -> A's latest page is 40 (by submission time)
        self.store.save_submission(
            submission_id="sub-a-41", teacher_id="t-a", class_id="c-a", student_id="sa-1", run=_make_run("sub-a-41", 41)
        )
        time.sleep(0.02)
        self.store.save_submission(
            submission_id="sub-a-40", teacher_id="t-a", class_id="c-a", student_id="sa-1", run=_make_run("sub-a-40", 40)
        )
        time.sleep(0.02)
        # Teacher B submits page 52 even later -> Admin's latest page is 52, A's latest stays 40
        self.store.save_submission(
            submission_id="sub-b-52", teacher_id="t-b", class_id="c-b", student_id="sb-1", run=_make_run("sub-b-52", 52)
        )

        # Teacher A with latest_only=1 sees only page 40, while available_pages is [40, 41]
        ta_client = TestClient(self.app)
        self.assertEqual(ta_client.post("/api/auth/login", json={"username": "ta", "password": "pw-a123"}).status_code, 200)
        ta_latest = ta_client.get("/api/review/exceptions?latest_only=1").json()
        self.assertEqual(ta_latest["available_pages"], [40, 41])
        self.assertEqual(ta_latest["latest_page"], 40)
        self.assertEqual(ta_latest["selected_page"], 40)
        self.assertEqual([g["page"] for g in ta_latest["groups"]], [40])
        self.assertEqual(ta_latest["teacher_burden_metrics"]["total_submissions"], 1)

        # Teacher A can still request all pages explicitly
        self.assertEqual(ta_latest["available_classes"], [{"id": "c-a", "name": "201班"}])
        only_a = self.client.get("/api/review/exceptions?class_id=c-a").json()
        self.assertEqual(only_a["teacher_burden_metrics"]["total_submissions"], 2)
        self.assertEqual(only_a["available_pages"], [40, 41])
        self.assertEqual({x["submission_id"] for g in only_a["groups"] for x in g["items"]},
                         {"sub-a-40", "sub-a-41"})
        self.assertEqual(ta_client.get("/api/review/exceptions?class_id=c-b").json()["groups"], [])
        ta_all = ta_client.get("/api/review/exceptions").json()
        self.assertEqual(ta_all["selected_page"], None)
        self.assertEqual(sorted(g["page"] for g in ta_all["groups"]), [40, 41])

        # Admin with latest_only=1 sees page 52 (most recent across visible classes)
        adm_latest = self.client.get("/api/review/exceptions?latest_only=1").json()
        self.assertEqual(adm_latest["available_pages"], [52, 40, 41])
        self.assertEqual(adm_latest["selected_page"], 52)
        self.assertEqual([g["page"] for g in adm_latest["groups"]], [52])

    def test_approve_answer_key_auto_requeues_and_precheck_logs(self) -> None:
        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-requeue", "class_id": "c205"},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}
        b64 = base64.b64encode(_jpeg_bytes((200, 200, 200))).decode("ascii")
        self.vlm._responses = [
            {
                "page": 61,
                "workbook_prefix": None,
                "class_label": "205",
                "student_number": "01",
                "student_mark": "q1: 61",
                "is_blank_unwritten": False,
                "already_teacher_marked": False,
                "has_blue_star": False,
            },
        ]
        ev = self.client.post(
            "/api/capture-device/events",
            headers=headers,
            json={"event_id": "evt-wait-61", "captured_at": "2026-12-21T09:00:00+08:00", "original": b64, "pages": [b64]},
        )
        self.assertEqual(ev.status_code, 200)
        with self.assertLogs("pgj.worker", level="INFO") as cm:
            self.assertTrue(self.worker.process_one())
        self.assertTrue(
            any("precheck_route" in line and "evt-wait-61" in line and "status=awaiting_answer_key" in line for line in cm.output),
            cm.output,
        )
        cp = self.store.get_capture_page("evt-wait-61-p1", teacher_id="admin1", is_admin=True)
        self.assertEqual(cp["status"], "awaiting_answer_key")

        # Saving as draft must not requeue waiting pages
        ak = _approved_ak("WB-G2A-2025", 61)
        ak["status"] = "draft"
        r_draft = self.client.put(
            "/api/answer-keys/61?workbook_id=WB-G2A-2025",
            json={"answer_key": ak, "approve": False},
        )
        self.assertEqual(r_draft.status_code, 200)
        self.assertEqual(r_draft.json()["requeued"], 0)
        self.assertEqual(
            self.store.get_capture_page("evt-wait-61-p1", teacher_id="admin1", is_admin=True)["status"],
            "awaiting_answer_key",
        )

        # Approving automatically requeues waiting pages for grading
        r_approve = self.client.put(
            "/api/answer-keys/61?workbook_id=WB-G2A-2025",
            json={"answer_key": ak, "approve": True},
        )
        self.assertEqual(r_approve.status_code, 200)
        self.assertEqual(r_approve.json()["requeued"], 1)
        self.assertEqual(
            self.store.get_capture_page("evt-wait-61-p1", teacher_id="admin1", is_admin=True)["status"],
            "requeued",
        )
        self.vlm._responses = [{"fields": {"q1_f1": {"status": "written", "literal": "61"}}}]
        self.assertTrue(self.worker.process_one())
        cp_done = self.store.get_capture_page("evt-wait-61-p1", teacher_id="admin1", is_admin=True)
        self.assertEqual(cp_done["status"], "graded")

    def test_queue_status_counts_received_capture_events_and_unified_ui(self) -> None:
        dev = self.client.post(
            "/api/devices",
            json={"device_id": "n150-qstat", "class_id": "c205"},
        ).json()
        headers = {"Authorization": f"Bearer {dev['token']}"}
        b64 = base64.b64encode(_jpeg_bytes((210, 210, 210))).decode("ascii")
        ev = self.client.post(
            "/api/capture-device/events",
            headers=headers,
            json={"event_id": "evt-qstat-1", "captured_at": "2026-12-21T11:30:00+08:00", "original": b64, "pages": [b64]},
        )
        self.assertEqual(ev.status_code, 200)
        qs = self.client.get("/api/queue/status").json()["grading_queue"]
        self.assertEqual(qs["received_events"], 1)
        self.assertEqual(qs["waiting"], 1)
        self.assertEqual(qs["in_flight"], 1)

        html = self.client.get("/").text
        self.assertIn("处理中心", html)
        self.assertIn("inbox-queue-body", html)
        self.assertNotIn('id="queue-modal"', html)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for GradingWorker (D39, unapproved key guard, grading) and legacy SQLite read-only import."""

from __future__ import annotations

import hashlib
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

from pgj.answer_key import SCHEMA_VERSION
from pgj.storage import PGJStore
from pgj.vlm import CallUsage, VLMResponse
from pgj.worker import GradingWorker, has_teacher_red_ink

# Allow importing scripts/import_legacy_data.py in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from import_legacy_data import import_legacy_sqlite  # noqa: E402


def _jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(buf, format="JPEG")
    return buf.getvalue()


class _SequenceVLM:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    def call_json(self, **kwargs: Any) -> VLMResponse:
        self.calls.append(kwargs)
        p = self._payloads.pop(0)
        return VLMResponse(
            parsed_json=p,
            raw_text="{}",
            usage=CallUsage(100, 50, 150, 100, 0.001),
            model="qwen3-vl-plus",
            input_sha256="f" * 64,
        )


class WorkerAndMigrationTests(unittest.TestCase):
    def test_worker_d39_unapproved_and_approved_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t1", username="t1", display_name="张", password="pw")
            store.create_class(class_id="c1", teacher_id="t1", name="205班")
            store.add_student(student_id="stu05", class_id="c1", seat_no="05", name="小华")

            ak = {
                "schema": SCHEMA_VERSION,
                "workbook_id": "WB-G2A-2025",
                "page": 45,
                "status": "draft",
                "questions": [
                    {
                        "question_id": "q1",
                        "title": "口算",
                        "fields": [{"field_id": "q1_f1", "prompt_label": "9×2=", "slot_kind": "integer"}],
                    }
                ],
                "rules": [
                    {"rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 18, "basis": "9×2=18"}
                ],
            }
            store.save_answer_key(ak)

            img = _jpeg_bytes()
            # Event 1: teacher-marked (D39 -> archived_marked, NOT graded)
            store.record_capture_event(
                event_id="evt-marked",
                teacher_id="t1",
                class_id="c1",
                device_id="d1",
                captured_at="2026-12-03T09:00:00Z",
                roster_sha256="r",
                original_bytes=img,
                page_bytes_list=[img],
            )
            # Event 2: unmarked but answer key is still 'draft' -> awaiting_answer_key
            store.record_capture_event(
                event_id="evt-draft",
                teacher_id="t1",
                class_id="c1",
                device_id="d1",
                captured_at="2026-12-03T09:01:00Z",
                roster_sha256="r",
                original_bytes=img,
                page_bytes_list=[img],
            )
            # Event 3: unmarked + approved answer key -> graded & matched to stu05
            store.record_capture_event(
                event_id="evt-ok",
                teacher_id="t1",
                class_id="c1",
                device_id="d1",
                captured_at="2026-12-03T09:02:00Z",
                roster_sha256="r",
                original_bytes=img,
                page_bytes_list=[img],
            )

            vlm = _SequenceVLM(
                [
                    {"page": 45, "student_number": "05", "already_teacher_marked": True},
                    {"page": 45, "student_number": "05", "already_teacher_marked": False},
                    {"page": 45, "student_number": "05", "already_teacher_marked": False},
                    {"fields": {"q1_f1": {"status": "written", "literal": "18"}}},
                ]
            )
            warmed = []
            worker = GradingWorker(store, lambda: vlm, on_graded=lambda sid, tid: warmed.append((sid, tid)))

            self.assertTrue(worker.process_one())
            self.assertEqual(store.get_capture_event("evt-marked", class_id="c1")["status"], "archived_marked")
            self.assertEqual(len(store.list_submissions_for_teacher("t1")), 0)

            self.assertTrue(worker.process_one())
            self.assertEqual(store.get_capture_event("evt-draft", class_id="c1")["status"], "awaiting_answer_key")
            self.assertEqual(len(store.list_submissions_for_teacher("t1")), 0)

            # Now teacher approves the answer key
            ak["status"] = "teacher_approved"
            store.save_answer_key(ak, approved_by="t1")

            self.assertTrue(worker.process_one())
            self.assertEqual(store.get_capture_event("evt-ok", class_id="c1")["status"], "graded")
            subs = store.list_submissions_for_teacher("t1")
            self.assertEqual(len(subs), 1)
            self.assertEqual(subs[0]["student_id"], "stu05")
            self.assertEqual(warmed, [(subs[0]["id"], "t1")])
            self.assertEqual(subs[0]["run"]["records"]["q1_f1"]["verdict"], "correct")

    def test_legacy_sqlite_readonly_import_and_password_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            legacy_db = Path(tmp) / "legacy.sqlite3"
            target_dir = Path(tmp) / "v3_data"

            # Create a mock legacy CAT_pgj_v2 database with pbkdf2-sha256$600000 hash
            salt_hex = "01" * 16
            dk_hex = hashlib.pbkdf2_hmac("sha256", b"oldpass", bytes.fromhex(salt_hex), 600_000).hex()
            legacy_pw = f"pbkdf2-sha256$600000${salt_hex}${dk_hex}"
            dev_token = "classroom-token-205"
            dev_hash = hashlib.sha256(dev_token.encode()).hexdigest()

            conn = sqlite3.connect(legacy_db)
            conn.executescript(
                """
                CREATE TABLE users(id TEXT PRIMARY KEY, username TEXT UNIQUE, display_name TEXT, password_hash TEXT, system_admin INTEGER, enabled INTEGER);
                CREATE TABLE teacher_classes(id TEXT PRIMARY KEY, owner_id TEXT, name TEXT);
                CREATE TABLE teacher_students(id TEXT PRIMARY KEY, class_id TEXT, number TEXT, name TEXT);
                CREATE TABLE capture_devices(id TEXT PRIMARY KEY, owner_id TEXT, class_id TEXT, label TEXT, token_hash TEXT, revoked INTEGER);
                """
            )
            conn.execute("INSERT INTO users VALUES('u1','ye','叶老师',?,1,1)", (legacy_pw,))
            conn.execute("INSERT INTO teacher_classes VALUES('c205','u1','205班')")
            conn.execute("INSERT INTO teacher_students VALUES('s1','c205','01','小明')")
            conn.execute("INSERT INTO capture_devices VALUES('d1','u1','c205','205教室',?,0)", (dev_hash,))
            conn.commit()
            conn.close()

            counts = import_legacy_sqlite(legacy_db, target_dir)
            self.assertEqual(counts, {"teachers": 1, "classes": 1, "students": 1, "devices": 1})

            store = PGJStore(target_dir)
            # Legacy password must work directly in V3!
            auth = store.authenticate_teacher("ye", "oldpass")
            self.assertIsNotNone(auth)
            self.assertEqual(auth["display_name"], "叶老师")
            # Legacy N150 device token must verify directly in V3!
            grant = store.verify_device_token(dev_token)
            self.assertIsNotNone(grant)
            self.assertEqual(grant["class_id"], "c205")

    def test_worker_shares_workbook_prefix_across_spread_and_passes_known_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t1", username="t1", display_name="张", password="pw")
            store.upsert_workbook(
                workbook_id="2S-SX-KTZYB", name="二上课堂作业本", grade=2, curriculum_file="curriculum-g2a.json", prefix_tag=""
            )
            store.upsert_workbook(
                workbook_id="2S-SX-JDLX", name="二上精典练习", grade=2, curriculum_file="curriculum-g2a.json", prefix_tag="练习"
            )
            store.create_class(class_id="c205", teacher_id="t1", name="205", workbook_id="2S-SX-KTZYB")
            store.set_class_workbooks("c205", ["2S-SX-KTZYB", "2S-SX-JDLX"], default_workbook_id="2S-SX-KTZYB")
            store.add_student(student_id="stu28", class_id="c205", seat_no="28", name="小陈")
            for pno in (13, 14):
                store.save_answer_key(
                    {
                        "schema": SCHEMA_VERSION,
                        "workbook_id": "2S-SX-JDLX",
                        "page": pno,
                        "status": "teacher_approved",
                        "questions": [
                            {"question_id": "q1", "title": "填空", "fields": [{"field_id": "q1_f1", "prompt_label": "1", "slot_kind": "integer"}]}
                        ],
                        "rules": [{"rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 10, "basis": "10"}],
                    },
                    approved_by="t1",
                )

            img = _jpeg_bytes()
            store.record_capture_event(
                event_id="evt-prefix-share",
                teacher_id="t1",
                class_id="c205",
                device_id="d1",
                captured_at="2026-12-07T11:50:00+08:00",
                roster_sha256="r",
                original_bytes=img,
                page_bytes_list=[img, img],
            )
            vlm = _SequenceVLM(
                [
                    {"page": 13, "workbook_prefix": None, "class_label": "205", "student_number": "28", "already_teacher_marked": False},
                    {"page": 14, "workbook_prefix": "练习", "class_label": None, "student_number": None, "already_teacher_marked": False},
                    {"fields": {"q1_f1": {"status": "written", "literal": "10"}}},
                    {"fields": {"q1_f1": {"status": "written", "literal": "10"}}},
                ]
            )
            worker = GradingWorker(store, lambda: vlm)
            self.assertTrue(worker.process_one())

            # Known prefix hint was passed to precheck prompt
            self.assertIn("练习", vlm.calls[0]["user_text"])
            self.assertIn("练习", vlm.calls[1]["user_text"])
            # Both left (p13) and right (p14) pages inherited '练习' -> 2S-SX-JDLX and graded!
            self.assertEqual(store.get_capture_event("evt-prefix-share", class_id="c205")["status"], "graded")
            pages = store.list_capture_pages(teacher_id="t1", status_filter="all")["items"]
            by_id = {p["id"]: p for p in pages}
            self.assertEqual(by_id["evt-prefix-share-p1"]["workbook_id"], "2S-SX-JDLX")
            self.assertEqual(by_id["evt-prefix-share-p1"]["detected_prefix"], "练习")
            self.assertEqual(by_id["evt-prefix-share-p2"]["workbook_id"], "2S-SX-JDLX")
            self.assertEqual(by_id["evt-prefix-share-p2"]["student_id"], "stu28")

    def test_has_teacher_red_ink_blocks_pencil_false_archive(self) -> None:
        from PIL import ImageDraw

        with tempfile.TemporaryDirectory() as tmp:
            pencil_path = Path(tmp) / "pencil.jpg"
            im_pencil = Image.new("RGB", (800, 1000), (240, 240, 238))
            draw = ImageDraw.Draw(im_pencil)
            draw.line([(100, 100), (300, 300)], fill=(70, 70, 70), width=6)
            im_pencil.save(pencil_path, format="JPEG")
            self.assertFalse(has_teacher_red_ink(pencil_path))

            red_path = Path(tmp) / "red.jpg"
            im_red = Image.new("RGB", (800, 1000), (240, 240, 238))
            draw_r = ImageDraw.Draw(im_red)
            for y in range(100, 800, 100):
                draw_r.line([(120, y), (220, y + 30)], fill=(215, 35, 35), width=8)
            im_red.save(red_path, format="JPEG")
            self.assertTrue(has_teacher_red_ink(red_path))

    def test_shared_device_unknown_class_inbox_and_prefix_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t_cy", username="cy", display_name="陈", password="pw")
            store.create_teacher(teacher_id="t_zyj", username="zyj", display_name="郑", password="pw")
            store.upsert_workbook(
                workbook_id="2S-SX-KTZYB", name="二上课堂作业本", grade=2, curriculum_file="curriculum-g2a.json", prefix_tag=""
            )
            store.upsert_workbook(
                workbook_id="3S-SX-JDLX", name="三上精典练习", grade=3, curriculum_file="curriculum-g2a.json", prefix_tag="精典"
            )
            store.create_class(class_id="c205", teacher_id="t_cy", name="205", workbook_id="2S-SX-KTZYB")
            store.create_class(class_id="c301", teacher_id="t_zyj", name="301", workbook_id="3S-SX-JDLX")
            store.create_class(class_id="c302", teacher_id="t_zyj", name="302", workbook_id="3S-SX-JDLX")
            store.set_class_workbooks("c205", ["2S-SX-KTZYB"], default_workbook_id="2S-SX-KTZYB")
            store.set_class_workbooks("c301", ["3S-SX-JDLX"], default_workbook_id="3S-SX-JDLX")
            store.set_class_workbooks("c302", ["3S-SX-JDLX"], default_workbook_id="3S-SX-JDLX")
            store.add_student(student_id="stu301_11", class_id="c301", seat_no="11", name="十一")
            raw_tok = store.issue_device_token(
                device_id="dev-shared",
                teacher_id="t_cy",
                class_id="c205",
                allowed_class_ids=["c205", "c301", "c302"],
                unlabeled_class_id="c205",
            )
            tok_info = store.verify_device_token(raw_tok)
            assert tok_info is not None
            import hashlib
            tok_hash = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()

            img = _jpeg_bytes()
            store.record_capture_event(
                event_id="evt-prefix-nocls",
                teacher_id="t_cy",
                class_id="c205",
                device_id="dev-shared",
                device_token_hash=tok_hash,
                captured_at="2026-12-08T13:44:00+08:00",
                roster_sha256="r",
                original_bytes=img,
                page_bytes_list=[img],
            )
            vlm = _SequenceVLM(
                [
                    {"page": 46, "workbook_prefix": "精典", "class_label": None, "student_number": "11", "already_teacher_marked": False},
                ]
            )
            worker = GradingWorker(store, lambda: vlm)
            self.assertTrue(worker.process_one())

            # Because c205 does not own '精典' and both c301 & c302 own '精典', it becomes unknown_class (not c205 unknown_workbook)
            inbox_zyj = store.list_capture_pages("t_zyj", status_filter="actionable", is_admin=False)
            self.assertEqual(inbox_zyj["actionable_count"], 1)
            cp = inbox_zyj["items"][0]
            self.assertEqual(cp["status"], "unknown_class")
            self.assertIsNone(cp["class_id"])

            # Teacher t_zyj can view and resolve it into c301, transferring ownership to t_zyj
            resolved = store.resolve_capture_page(
                cp["id"],
                teacher_id="t_zyj",
                is_admin=False,
                class_id="c301",
                student_id="stu301_11",
                workbook_id="3S-SX-JDLX",
                page=46,
            )
            assert resolved is not None
            self.assertEqual(resolved["teacher_id"], "t_zyj")
            self.assertEqual(resolved["class_id"], "c301")
            self.assertEqual(resolved["status"], "requeued")

    def test_reassign_submission_student_syncs_sibling_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t_zyj", username="zyj", display_name="郑", password="pw")
            store.create_class(class_id="c301", teacher_id="t_zyj", name="301", workbook_id="3S-SX-JDLX")
            store.add_student(student_id="stu06", class_id="c301", seat_no="06", name="六号")
            store.add_student(student_id="stu46", class_id="c301", seat_no="46", name="四十六号")
            img = _jpeg_bytes()
            sha1, _ = store.store_photo_bytes(img)
            sha2, _ = store.store_photo_bytes(img)
            for idx, (pg, sha) in enumerate([(46, sha1), (47, sha2)], start=1):
                sid = f"evt-dup-p{idx}"
                store.save_submission(
                    submission_id=sid,
                    teacher_id="t_zyj",
                    class_id="c301",
                    student_id="stu06",
                    run={
                        "workbook_id": "3S-SX-JDLX",
                        "page": pg,
                        "frozen_inputs": {"photo_sha256": sha},
                        "records": {},
                    },
                )
                store.upsert_capture_page(
                    page_id=sid,
                    event_id="evt-dup",
                    position=idx,
                    teacher_id="t_zyj",
                    class_id="c301",
                    workbook_id="3S-SX-JDLX",
                    page=pg,
                    student_id="stu06",
                    photo_sha256=sha,
                    status="graded",
                    submission_id=sid,
                )

            res = store.reassign_submission_student(
                "evt-dup-p1",
                new_student_id="stu46",
                include_sibling_pages=True,
            )
            assert res is not None
            self.assertEqual(sorted(res["updated_submission_ids"]), ["evt-dup-p1", "evt-dup-p2"])
            self.assertEqual(store.get_submission("evt-dup-p1", teacher_id="t_zyj")["student_id"], "stu46")
            self.assertEqual(store.get_submission("evt-dup-p2", teacher_id="t_zyj")["student_id"], "stu46")

    def test_inspect_page_header_fallback_reads_header_crop_on_missing_student_no(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        from pgj.worker import inspect_page_header

        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "real_size.jpg"
            Image.new("RGB", (800, 1000), (245, 245, 245)).save(photo, format="JPEG")
            fake = Mock()
            fake.call_json.side_effect = [
                # Whole-page precheck misses the blue stamped student number
                SimpleNamespace(parsed_json={
                    "page": 34,
                    "workbook_prefix": None,
                    "class_label": None,
                    "student_number": None,
                    "is_blank_unwritten": False,
                    "already_teacher_marked": False,
                    "has_blue_star": False,
                }),
                # Header-band crop fallback recovers the stamped student number
                SimpleNamespace(parsed_json={
                    "student_number": "39",
                    "class_label": None,
                }),
            ]
            res = inspect_page_header(fake, photo)
            self.assertEqual(res["page"], 34)
            self.assertEqual(res["student_number"], "39")
            self.assertEqual(fake.call_json.call_count, 2)


if __name__ == "__main__":
    unittest.main()

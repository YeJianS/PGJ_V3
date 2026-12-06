"""Unit tests verifying Beijing Time (+08:00) across time helpers, storage, and services."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from pgj.storage import PGJStore
from pgj.time_utils import BEIJING_TZ, beijing_now, beijing_now_iso, beijing_today_iso, to_beijing_iso


class BeijingTimeTests(unittest.TestCase):
    def test_beijing_now_and_today_helpers(self) -> None:
        now = beijing_now()
        self.assertEqual(now.utcoffset(), BEIJING_TZ.utcoffset(None))
        iso = beijing_now_iso()
        self.assertTrue(iso.endswith("+08:00"), f"Expected +08:00 offset, got: {iso}")
        parsed = datetime.fromisoformat(iso)
        self.assertEqual(parsed.utcoffset(), BEIJING_TZ.utcoffset(None))
        today = beijing_today_iso()
        self.assertEqual(len(today), 10)
        self.assertEqual(today, now.date().isoformat())

    def test_to_beijing_iso_conversions(self) -> None:
        # UTC Z -> +08:00 (+8h)
        self.assertEqual(to_beijing_iso("2026-12-03T10:00:00Z"), "2026-12-03T18:00:00+08:00")
        # UTC crossing midnight into next day in Beijing
        self.assertEqual(to_beijing_iso("2026-12-03T20:30:00+00:00"), "2026-12-04T04:30:00+08:00")
        # Already Beijing Time
        self.assertEqual(to_beijing_iso("2026-12-06T08:55:13+08:00"), "2026-12-06T08:55:13+08:00")
        # Other offset (-05:00 -> +08:00, +13h)
        self.assertEqual(to_beijing_iso("2026-12-03T10:00:00-05:00"), "2026-12-03T23:00:00+08:00")
        # Naive datetime treated as Beijing Time
        self.assertEqual(to_beijing_iso("2026-12-06T09:00:00"), "2026-12-06T09:00:00+08:00")
        # Date-only, empty, None, unparseable stay safe
        self.assertEqual(to_beijing_iso("2026-12-06"), "2026-12-06")
        self.assertEqual(to_beijing_iso(""), "")
        self.assertEqual(to_beijing_iso(None), "")
        self.assertEqual(to_beijing_iso("not-a-timestamp"), "not-a-timestamp")

    def test_storage_timestamps_use_beijing_time_and_normalize_legacy_utc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(
                teacher_id="t1",
                username="teacher1",
                display_name="老师一",
                password="pw1",
                is_admin=True,
            )
            store.create_class(class_id="c1", teacher_id="t1", name="205班")
            tok = store.issue_device_token(device_id="dev1", teacher_id="t1", class_id="c1")
            self.assertIsNotNone(store.verify_device_token(tok))

            teachers = store.list_teachers()
            self.assertTrue(teachers[0]["created_at"].endswith("+08:00"))

            classes = store.list_classes_for_teacher("t1")
            self.assertTrue(classes[0]["created_at"].endswith("+08:00"))

            devices = store.list_devices_for_teacher("t1")
            self.assertTrue(devices[0]["created_at"].endswith("+08:00"))
            self.assertTrue(devices[0]["last_seen_at"].endswith("+08:00"))

            workbooks = store.list_workbooks()
            self.assertTrue(workbooks[0]["created_at"].endswith("+08:00"))

            # Answer key approved_at / updated_at
            ak = {
                "workbook_id": "WB-G2A-2025",
                "page": 45,
                "status": "teacher_approved",
                "questions": [],
                "rules": [],
                "draft_meta": {"created_at": "2026-12-03T01:00:00+00:00"},
            }
            store.save_answer_key(ak, approved_by="t1")
            ak_list = store.list_answer_keys("WB-G2A-2025")
            self.assertTrue(ak_list[0]["approved_at"].endswith("+08:00"))
            self.assertTrue(ak_list[0]["updated_at"].endswith("+08:00"))
            loaded_ak = store.get_answer_key("WB-G2A-2025", 45)
            self.assertEqual(loaded_ak["draft_meta"]["created_at"], "2026-12-03T09:00:00+08:00")

            # Capture event with UTC captured_at is normalized to Beijing Time
            store.record_capture_event(
                event_id="evt-tz-1",
                teacher_id="t1",
                class_id="c1",
                device_id="dev1",
                captured_at="2026-12-03T10:00:00Z",
                roster_sha256="r",
                original_bytes=b"fake-jpg",
                page_bytes_list=[b"fake-jpg"],
            )
            evt = store.get_capture_event("evt-tz-1", class_id="c1")
            self.assertEqual(evt["captured_at"], "2026-12-03T18:00:00+08:00")
            updates = store.list_capture_updates(class_id="c1", after=0)
            self.assertEqual(updates["events"][0]["captured_at"], "2026-12-03T18:00:00+08:00")

            # Capture page & submission & field override timestamps
            cp = store.upsert_capture_page(
                page_id="evt-tz-1-p1",
                event_id="evt-tz-1",
                position=1,
                teacher_id="t1",
                class_id="c1",
                workbook_id="WB-G2A-2025",
                page=None,
                student_id=None,
                photo_sha256="abc",
                status="unknown_page",
            )
            self.assertTrue(cp["updated_at"].endswith("+08:00"))

            store.save_submission(
                submission_id="sub-tz-1",
                teacher_id="t1",
                class_id="c1",
                student_id=None,
                run={
                    "page": 45,
                    "workbook_id": "WB-G2A-2025",
                    "created_at": "2026-12-03T02:00:00+00:00",
                    "frozen_inputs": {"photo_sha256": "abc"},
                    "records": {},
                },
            )
            ov = store.save_field_override(
                submission_id="sub-tz-1",
                field_id="q1_f1",
                teacher_verdict="correct",
                teacher_note="",
                reviewed_by="t1",
            )
            self.assertTrue(ov["reviewed_at"].endswith("+08:00"))

            sub = store.get_submission("sub-tz-1", teacher_id="t1")
            self.assertEqual(sub["run"]["created_at"], "2026-12-03T10:00:00+08:00")
            self.assertTrue(sub["overrides"]["q1_f1"]["reviewed_at"].endswith("+08:00"))

            # Simulate legacy UTC timestamp already stored directly in SQLite -> read path normalizes to +08:00
            with store._conn() as conn:
                conn.execute(
                    "UPDATE device_tokens SET last_seen_at = ? WHERE device_id = 'dev1'",
                    ("2026-12-05T01:23:45+00:00",),
                )
            devices_after = store.list_devices_for_teacher("t1")
            self.assertEqual(devices_after[0]["last_seen_at"], "2026-12-05T09:23:45+08:00")


if __name__ == "__main__":
    unittest.main()

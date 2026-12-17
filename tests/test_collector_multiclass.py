from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi.testclient import TestClient
from PIL import Image

from cat_collector import paging
from cat_collector.app import create_app
from cat_collector.connection import CaptureSource
from cat_collector.identity import roster_digest
from cat_collector.runtime import CaptureClassUnavailable, Collector
from cat_poc.capture import CaptureBundle


class FakeMultiClassSource:
    def __init__(self) -> None:
        self.fail_class_ids: set[str] = set()
        self.revoke = False
        self.rosters = [
            {
                "id": "cls-206",
                "name": "206",
                "roster_sha256": "sha-206",
                "students": [{"id": "s206-1", "number": "01", "name": "王一"}],
            },
            {
                "id": "cls-205",
                "name": "205",
                "roster_sha256": "sha-205",
                "students": [{"id": "s205-1", "number": "02", "name": "李二"}],
            },
            {
                "id": "cls-301",
                "name": "301",
                "roster_sha256": "sha-301",
                "students": [{"id": "s301-1", "number": "03", "name": "张三"}],
            },
        ]
        self.feedback_by_class = {
            "cls-206": {
                "class_id": "cls-206",
                "assignments": [{"id": "wb-p54", "title": "P54", "page": 54, "results": [{"student_id": "s206-1", "state": "graded", "summary": "全对"}]}],
            },
            "cls-205": {
                "class_id": "cls-205",
                "assignments": [{"id": "wb-p54", "title": "P54", "page": 54, "results": [{"student_id": "s205-1", "state": "graded", "summary": "第2题错"}]}],
            },
            "cls-301": {
                "class_id": "cls-301",
                "assignments": [{"id": "jd-p53", "title": "经典 P53", "page": 53, "results": [{"student_id": "s301-1", "state": "graded", "summary": "全对"}]}],
            },
        }

    def classes(self, all_classes: bool = False):
        if self.revoke:
            raise HTTPError("http://example/roster", 401, "Unauthorized", {}, None)
        return list(self.rosters) if all_classes else [self.rosters[0]]

    def feedback(self, class_id: str | None = None):
        if self.revoke:
            raise HTTPError("http://example/feedback", 401, "Unauthorized", {}, None)
        cid = class_id or "cls-206"
        if cid in self.fail_class_ids:
            raise RuntimeError("transient error")
        return self.feedback_by_class[cid]


class CollectorMultiClassTest(unittest.TestCase):
    def configured_app(self, tmp):
        source = FakeMultiClassSource()
        app = create_app(root=tmp, source=source, background_sync=False)
        app.state.collector.bind(source.rosters[0])
        app.state.sync_feedback()
        return app, source

    def test_capture_class_requires_authorized_roster_and_explicit_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = self.configured_app(tmp)
            with TestClient(app) as client:
                path = "/api/capture-class"
                before = client.get("/api/state").json()
                self.assertIsNone(before["manual_class_id"])
                select = {"manual_class_id": "cls-205"}
                self.assertEqual(client.post(path, json=select).status_code, 403)
                client.headers["x-cat-csrf"] = client.get("/api/session").json()["csrf"]
                self.assertEqual(client.post(path, json=select).json(), select)
                for bad in ({}, {"manual_class_id": " "}, {**select, "student_id": "bad"}):
                    self.assertEqual(client.post(path, json=bad).status_code, 422)
                self.assertEqual(client.post(path, json={"manual_class_id": "other"}).status_code, 409)
                selected = client.get("/api/state").json()
                self.assertEqual(selected["manual_class_id"], "cls-205")
                self.assertEqual(selected["config"], before["config"])
                self.assertEqual(selected["default_class_id"], "cls-206")
                self.assertEqual(selected["students"], before["students"])
                self.assertEqual(client.post(path, json={"manual_class_id": None}).status_code, 200)
                self.assertIsNone(client.get("/api/state").json()["manual_class_id"])

    def test_reload_rejects_revoked_credentials_even_with_cached_boards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.configured_app(tmp)
            (Path(tmp) / "capture-connection.json").write_text(
                '{"url":"http://127.0.0.1","class_id":"cls-206"}', encoding="utf-8")
            app = create_app(root=tmp, background_sync=False)
            runtime = app.state.collector
            runtime.set_capture_class("cls-205")
            with patch.object(CaptureSource, "classes", side_effect=HTTPError("", 401, "", {}, None)):
                app.state.sync_feedback()
            self.assertEqual(runtime.cached_boards(), [])
            self.assertTrue(runtime.snapshot()["manual_class_unavailable"])
            with self.assertRaises(ValueError):
                runtime.set_capture_class("cls-205")

    def test_transient_outage_keeps_selection_but_explicit_revocation_pauses_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, source = self.configured_app(tmp)
            runtime = app.state.collector
            runtime.set_capture_class("cls-205")
            with patch.object(source, "classes", side_effect=[[source.rosters[0]], TimeoutError()]):
                app.state.sync_feedback()
            self.assertFalse(runtime.snapshot()["manual_class_unavailable"])
            runtime.fail_capture(runtime.begin_maintenance_capture())

            source.rosters.pop(1)
            app.state.sync_feedback()
            self.assertTrue(runtime.snapshot()["manual_class_unavailable"])
            with self.assertRaises(CaptureClassUnavailable):
                runtime.begin_maintenance_capture()
            with self.assertRaises(ValueError):
                runtime.set_capture_class("cls-205")
            runtime.set_capture_class("cls-301")
            self.assertFalse(runtime.snapshot()["manual_class_unavailable"])
            runtime.fail_capture(runtime.begin_maintenance_capture())
            source.revoke = True
            app.state.sync_feedback()
            self.assertTrue(runtime.snapshot()["manual_class_unavailable"])
            with self.assertRaises(CaptureClassUnavailable):
                runtime.begin_maintenance_capture()
            runtime.set_capture_class(None)
            self.assertFalse(runtime.snapshot()["manual_class_unavailable"])
            with self.assertRaises(ValueError):
                runtime.set_capture_class("cls-206")

    def test_capture_time_class_survives_async_paging_restart_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, source = self.configured_app(tmp)
            runtime = app.state.collector
            runtime.set_capture_class("cls-205")
            identifier = runtime.begin_maintenance_capture()
            runtime.set_capture_class("cls-301")
            out = runtime.root / "captures" / identifier
            (out / "runtime").mkdir(parents=True)
            original = out / "original.jpg"
            Image.new("RGB", (24, 12), "white").save(original)
            (out / "runtime/frame.jpg").write_bytes(original.read_bytes())
            at = "2026-12-17T10:00:00+08:00"
            digest = {"sha256": hashlib.sha256(original.read_bytes()).hexdigest()}
            runtime.save_raw_photo(identifier, original, at)
            runtime.enqueue_paging(identifier, dict(
                source="runtime/frame.jpg", captured_at=at, mode="flat",
                relation={"source": digest, "stored": digest},
            ))
            runtime = Collector(tmp)
            self.assertIsNone(runtime.snapshot()["manual_class_id"])
            bundle = CaptureBundle("test", identifier, at, original, (original, original))
            with patch.object(paging, "split_capture", return_value=bundle):
                self.assertTrue(paging.process_one(runtime))
            self.assertEqual(runtime.upload_count(), 1)

            transport = CaptureSource("http://127.0.0.1")
            with patch.object(transport, "request", side_effect=HTTPError("", 405, "", {}, None)) as old:
                with self.assertRaises(HTTPError):
                    runtime.upload_one(transport)
                old.assert_called_once()
                path, body = old.call_args.args
                self.assertEqual(path, "/api/capture-device/events/manual")
                self.assertEqual(body["manual_class_id"], "cls-205")
                self.assertEqual(body["roster_sha256"], roster_digest(source.rosters[1]["students"]))
                self.assertEqual(len(body["pages"]), 2)
            runtime = Collector(tmp)
            runtime.set_capture_class("cls-206")
            with runtime.db() as db:
                db.execute("UPDATE paper_uploads SET due=0")
            receipt = {"accepted": True, "event_id": identifier, "id": identifier}
            with patch.object(transport, "request", return_value=receipt) as retry:
                self.assertTrue(runtime.upload_one(transport))
                retry.assert_called_once_with(path, body)
            self.assertEqual(runtime.upload_count(), 0)

    def test_upload_denial_invalidates_only_the_rejected_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = self.configured_app(tmp)
            runtime = app.state.collector
            runtime.set_capture_class("cls-205")
            photo = Path(tmp) / "test.jpg"
            Image.new("RGB", (24, 12), "white").save(photo)
            identifier = runtime.begin_maintenance_capture()
            runtime.stage_paper_capture(CaptureBundle(
                "test", identifier, "2026-12-17T10:00:00+08:00", photo, (photo,)
            ))
            transport = CaptureSource("http://127.0.0.1")
            with patch.object(transport, "request", side_effect=HTTPError("", 403, "", {}, None)):
                with self.assertRaises(HTTPError):
                    runtime.upload_one(transport)
            snap = runtime.snapshot()
            self.assertTrue(snap["manual_class_unavailable"])
            self.assertEqual(snap["paper_captures"][0]["state"], "upload_review")
            self.assertEqual([b["class_id"] for b in snap["boards"]], ["cls-206", "cls-301"])
            with self.assertRaises(ValueError):
                runtime.set_capture_class("cls-205")
            runtime.set_capture_class("cls-301")
            self.assertFalse(runtime.snapshot()["manual_class_unavailable"])

    def test_auto_and_manual_default_use_distinct_protocols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = self.configured_app(tmp)
            runtime = app.state.collector
            transport = CaptureSource("http://127.0.0.1")
            photo = Path(tmp) / "original.jpg"
            Image.new("RGB", (24, 12), "white").save(photo)
            for selected in (None, "cls-206"):
                runtime.set_capture_class(selected)
                identifier = runtime.begin_maintenance_capture()
                runtime.set_capture_class("cls-205")
                runtime.stage_paper_capture(CaptureBundle(
                    "test", identifier, "2026-12-17T10:00:00+08:00", photo, (photo,)
                ))
                receipt = {"accepted": True, "event_id": identifier, "id": identifier}
                with patch.object(transport, "request", return_value=receipt) as post:
                    self.assertTrue(runtime.upload_one(transport))
                    path, body = post.call_args.args
                    if selected:
                        self.assertEqual(path, "/api/capture-device/events/manual")
                        self.assertEqual(body["manual_class_id"], selected)
                    else:
                        self.assertEqual(path, "/api/capture-device/events")
                        self.assertNotIn("manual_class_id", body)

    def test_sync_caches_all_authorized_class_boards_with_default_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = FakeMultiClassSource()
            app = create_app(root=tmp, source=source, background_sync=False)
            runtime = app.state.collector
            runtime.bind(source.rosters[0])

            app.state.sync_feedback()
            snap = runtime.snapshot()

            self.assertTrue(snap["sync"]["connected"])
            self.assertEqual(snap["default_class_id"], "cls-206")
            boards = snap["boards"]
            self.assertEqual([b["class_id"] for b in boards], ["cls-206", "cls-205", "cls-301"])
            self.assertTrue(boards[0]["default"])
            self.assertFalse(boards[1]["default"])
            self.assertEqual(boards[1]["students"][0]["name"], "李二")
            self.assertEqual(boards[2]["assignments"][0]["title"], "经典 P53")

            # Transient error on one non-default class keeps its cached assignments and stays connected.
            source.fail_class_ids.add("cls-301")
            app.state.sync_feedback()
            snap2 = runtime.snapshot()
            self.assertTrue(snap2["sync"]["connected"])
            b301 = next(b for b in snap2["boards"] if b["class_id"] == "cls-301")
            self.assertEqual(b301["assignments"][0]["title"], "经典 P53")

            # Explicit revocation clears cached boards.
            source.revoke = True
            app.state.sync_feedback()
            snap3 = runtime.snapshot()
            self.assertFalse(snap3["sync"]["connected"])
            self.assertEqual(runtime.cached_boards(), [])

    def test_index_html_has_class_tabs_and_default_selection_logic(self) -> None:
        html = Path("src/cat_collector/static/index.html").read_text(encoding="utf-8")
        self.assertIn('id="classTabs"', html)
        self.assertIn("userSelectedClass", html)
        self.assertIn("default_class_id", html)
        self.assertIn("activeBoard()", html)


if __name__ == "__main__":
    unittest.main()

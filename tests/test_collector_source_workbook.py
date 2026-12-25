import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi.testclient import TestClient
from PIL import Image

from cat_collector.app import create_app
from cat_collector.connection import CaptureSource
from cat_collector.runtime import Collector
from cat_poc.capture import CaptureBundle


class SourceWorkbookTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = CaptureSource("http://127.0.0.1:8766")
        self.app = create_app(self.root, self.source, background_sync=False)
        self.runtime = self.app.state.collector
        self.runtime.bind({"id": "c", "name": "test", "students": []})

    def test_teacher_must_select_currently_authorized_book_before_async_start(self):
        auto = self.app.state.automatic
        path = "/api/maintenance/source/"
        with TestClient(self.app) as client, patch.object(self.source, "request") as request:
            request.return_value = {"workbooks": [{"id": "b2", "name": "二上"}]}
            self.assertEqual(client.get(path + "workbooks").status_code, 403)
            client.headers["x-cat-csrf"] = client.get("/api/session").json()["csrf"]
            client.headers["x-cat-maintenance"] = self.runtime.maintenance_key
            self.assertEqual(client.get(path + "workbooks").json(), request.return_value)
            request.assert_called_with("/api/capture-device/source-workbooks", timeout=6)
            for body in ({}, {"workbook_id": " "}, {"workbook_id": "b2", "name": "fake"}):
                self.assertEqual(client.post(path + "start", json=body).status_code, 422)
            self.assertEqual(client.post(path + "start", json={"workbook_id": "b3"}).status_code, 409)
            request.side_effect = TimeoutError
            self.assertEqual(client.post(path + "start", json={"workbook_id": "b2"}).status_code, 503)
            self.assertFalse(self.runtime.source_id)
            request.side_effect = None
            with patch.object(auto, "run"), patch("cat_collector.dependencies.check_capture_dependencies"):
                self.assertEqual(client.post(path + "start", json={"workbook_id": "b2"}).status_code, 202)
                for _ in range(200):
                    if auto.source_control_snapshot()["state"] != "pending":
                        break
                    time.sleep(.01)
                self.assertEqual(auto.source_control_snapshot()["state"], "done")
                self.assertEqual(client.get("/api/state").json()["source"]["workbook_name"], "二上")
                with self.assertRaises(ValueError):
                    auto.request_source("start", workbook_id="b3", workbook_name="三上")

    def test_remote_entry_opens_selection_without_starting_camera(self):
        entry = self.app.state.source_entry
        entry.receive(self.source, {"id": "a" * 32, "class_id": "c", "expires": time.time() + 30})
        with TestClient(self.app) as client, patch.object(self.source, "request") as request:
            client.headers["x-cat-csrf"] = client.get("/api/session").json()["csrf"]
            self.assertEqual(client.post("/api/teacher/source-entry").status_code, 200)
            self.assertIn('id="sourceWorkbook"', client.get("/maintenance").text)
            self.assertEqual(self.app.state.automatic.source_control_snapshot()["state"], "idle")
            request.return_value = {"workbooks": []}
            self.assertEqual(client.get("/api/maintenance/source/workbooks").status_code, 200)
            self.assertFalse(self.runtime.source_id)

    def test_restart_and_retry_bind_spread_to_original_book_even_after_switch(self):
        batch = self.runtime.begin_source("b2", "二上")
        img = self.root / "fixture.jpg"
        Image.new("RGB", (300, 400), "white").save(img)
        self.runtime.save_source_spread(CaptureBundle("file", "1", "2026-12-25T08:00:00+08:00", img, (img, img)))
        runtime = Collector(self.root)
        self.assertEqual(runtime.snapshot()["source"]["workbook_id"], "b2")
        with self.assertRaises(ValueError):
            runtime.begin_source("b3", "三上")
        self.assertEqual(runtime.begin_source("b2", "二上"), batch)
        runtime.finish_source()
        self.assertIsNone(runtime.snapshot()["source"]["workbook_id"])
        runtime.begin_source("b3", "三上")
        with patch.object(self.source, "request") as request:
            request.side_effect = [TimeoutError, {"accepted": True}, {"workbook_id": "b3"},
                                   {"workbook_id": "b2"}, {"accepted": True},
                                   {"workbook_id": "b2"}, {"closed": True}]
            for error in (TimeoutError, ValueError, ValueError):
                with self.assertRaises(error):
                    runtime.upload_source(self.source)
            self.assertTrue(runtime.upload_source(self.source))
            self.assertTrue(runtime.upload_source(self.source))
            self.assertFalse(runtime.upload_source(self.source))
            calls = [c.args[1] for c in request.call_args_list if c.args[0].endswith("/source-batches")]
            self.assertEqual(calls, [{"batch_id": batch, "workbook_id": "b2"}] * 5)
            self.assertEqual(sum(c.args[0].endswith("/spreads") for c in request.call_args_list), 1)

    def test_legacy_open_batch_cannot_be_relabelled(self):
        with self.runtime.db() as db:
            db.execute("DROP TABLE source_batches")
            db.execute("CREATE TABLE source_batches(id TEXT PRIMARY KEY, state TEXT, created REAL)")
            db.execute("INSERT INTO source_batches VALUES ('old', 'open', 1)")
        runtime = Collector(self.root)
        self.assertIsNone(runtime.source_workbook_id)
        with self.assertRaises(ValueError):
            runtime.begin_source("b2", "二上")
        runtime.finish_source()
        self.assertFalse(runtime.upload_source(self.source))
        self.assertNotEqual(runtime.begin_source("b2", "二上"), "old")

    def test_rejected_legacy_spread_does_not_block_next_batch(self):
        img = self.root / "fixture.jpg"
        Image.new("RGB", (300, 400), "white").save(img)
        bundle = CaptureBundle("file", "1", "2026-12-25T08:00:00+08:00", img, (img, img))
        old = self.runtime.begin_source("b2", "二上")
        self.runtime.save_source_spread(bundle)
        self.runtime.finish_source()
        with self.runtime.db() as db:
            db.execute("DELETE FROM source_batch_books WHERE batch_id=?", (old,))
        new = self.runtime.begin_source("b3", "三上")
        self.runtime.save_source_spread(bundle)
        with patch.object(self.source, "request") as request:
            request.side_effect = [HTTPError("local", 409, "legacy", {}, None),
                                   {"workbook_id": "b3"}, {"accepted": True}]
            self.assertFalse(self.runtime.upload_source(self.source))
            self.assertEqual(self.runtime.snapshot()["source"]["blocked_batches"], 1)
            self.assertTrue(self.runtime.upload_source(self.source))
            self.assertEqual(request.call_args_list[1].args[1], {"batch_id": new, "workbook_id": "b3"})
        with self.runtime.db() as db:
            states = dict(db.execute("SELECT batch_id,upload_state FROM source_spreads"))
        self.assertEqual(states, {old: "pending", new: "uploaded"})

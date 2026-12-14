"""Isolated checks for the classroom launch path."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from cat_collector.app import create_app
from cat_collector.deployment import install_connection, load_classroom


class CollectorStartupTests(unittest.TestCase):
    def test_private_pairing_stays_with_selected_data_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(install_connection(root))
            payload = dict(url="https://example.invalid", class_id="test", token="test-only")
            (root / "classroom.json").write_text(json.dumps(payload), encoding="utf8")
            self.assertEqual(load_classroom(root), payload)
            path = install_connection(root)
            self.assertEqual(path, root / "capture-connection.json")
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), payload)
            self.assertIsNone(load_classroom(root / "other"))

    def test_health_reports_boot_revision(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, PGJ_COLLECTOR_REVISION="ab12345"):
                app = create_app(root, background_sync=False)
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/health").json()["version"], "ab12345")
                self.assertEqual(client.get("/").status_code, 200)

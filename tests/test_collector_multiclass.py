from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from cat_collector.app import create_app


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

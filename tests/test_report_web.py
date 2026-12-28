"""Report integration fixture. All exercises and people are synthetic."""
import io
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from pgj.collector_feedback import display_questions
from pgj.service import _sha256_json
from pgj.web import create_app


BOOK = "WB-G2A-2025"
PATH = "/api/classes/a/learning-report"


def report_app(directory, size=5, pages=3, width=4):
    def no_model():
        raise AssertionError("Reports must never initiate model calls")

    app = create_app(data_dir=Path(directory), enable_worker=False, vlm_client_factory=no_model)
    store = app.state.store
    image = io.BytesIO()
    Image.new("RGB", (80, 60), "#efefef").save(image, format="JPEG")
    sha, _ = store.store_photo_bytes(image.getvalue())
    for user in ["teacher", "other"]:
        store.create_teacher(teacher_id=user, username=user, display_name="演示教师", password="fixture")
    for cid, name in [("a", "演示一班"), ("b", "演示二班"), ("c", "空班")]:
        store.create_class(class_id=cid, teacher_id="teacher", name=name)
        if cid == "c":
            continue
        for i in range(1, size+1):
            store.add_student(student_id=f"{cid}{i}", class_id=cid, seat_no=str(i), name=f"示例{i}")
    for page in range(1, pages+2):
        fids = [f"q1_f{j}" for j in range(1, width+1)]
        key = {
            "page": page, "workbook_id": BOOK, "status": "teacher_approved",
            "draft_meta": {"created_at": "2026-12-01T00:00:00Z"},
            "questions": [{"question_id": "q1", "title": "口算", "fields": [
                {"field_id": fid, "prompt_label": f"{page}+{j}=（ ）",
                 "display_template": f"{page}+{j}={{{{slot}}}}"} for j, fid in enumerate(fids, 1)]}],
            "rules": [{"rule_id": f"r{j}", "field_ids": [fid], "kind": "integer", "expected": page+j,
                       "knowledge_ids": ["demo-加法"], "competency_ids": ["COMP-01"]}
                      for j, fid in enumerate(fids, 1)],
        }
        store.save_answer_key(key, approved_by="teacher")
        if page > pages:
            # Approved answer keys do not mean homework has been assigned.
            break
        key = store.get_answer_key(BOOK, page)
        for cid in ["a", "b"]:
            for i in range(1, size):
                records = {}
                for j, fid in enumerate(fids, 1):
                    wrong = i % (3+j) == 1 and cid == "a" and j < 4
                    verdict = "uncertain" if i % 7 == 2 and j == 2 else "incorrect" if wrong else "correct"
                    records[fid] = {"verdict": verdict, "status": "readable", "reason": "演示",
                                    "literal": "<示例>" if wrong else str(page+j)}
                store.save_submission(
                    submission_id=f"{cid}-{i}-{page}", teacher_id="teacher", class_id=cid, student_id=f"{cid}{i}",
                    run={"workbook_id": BOOK, "page": page, "submission_id": f"{cid}-{i}-{page}",
                         "created_at": f"{date(2026, 12, 11)+timedelta(days=page)}T10:00:00+08:00",
                         "frozen_inputs": {"photo_sha256": sha, "answer_key_sha256": _sha256_json(key)},
                         "display_questions": display_questions(key), "records": records},
                )
    return app


def add_duplicate(store, sid="second"):
    run = store.get_submission("a-1-3", teacher_id="teacher")["run"]
    run.update(submission_id=sid, created_at="2026-12-15T12:00:00+08:00")
    store.save_submission(submission_id=sid, teacher_id="teacher", class_id="a", student_id="a1", run=run)


class DuplicateSubmissionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.app = report_app(directory.name, size=3)
        self.store = self.app.state.store
        add_duplicate(self.store)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.scope = dict(class_id="a", student_id="a1", workbook_id=BOOK, page=3)

    def login(self, user="teacher"):
        self.client.post("/api/auth/login", json={"username": user, "password": "fixture"})

    def discard(self, sid, **changes):
        return self.client.post(f"/api/submissions/{sid}/discard-duplicate", json={**self.scope, **changes})

    def test_historical_duplicate_permissions_stale_and_last_copy(self):
        self.assertEqual(self.discard("second").status_code, 401)
        self.login("other")
        self.assertEqual(self.discard("second").status_code, 404)
        self.login()
        self.assertEqual(self.discard("second", student_id="a2").status_code, 409)
        self.assertEqual(self.discard("second", page=2).status_code, 409)
        self.assertEqual(self.discard("second").status_code, 200)
        self.assertEqual(self.discard("second").status_code, 404)
        self.assertEqual(self.discard("a-1-3").status_code, 409)
        self.assertIsNone(self.store.get_device_scan_record("second", allowed_class_ids={"a"}))
        self.assertEqual(self.client.get("/api/submissions/second/photo").status_code, 404)
        self.assertEqual(self.client.get("/api/submissions/a-1-3/photo").status_code, 200)
        report = self.client.get(PATH).json()
        row = report["pages"][-1]["results"][0]
        self.assertEqual([s["id"] for s in row["submissions"]], ["a-1-3"])
        review = self.client.get("/api/review/exceptions?class_id=a&page=3&include_correct=1").json()
        self.assertEqual(review["teacher_burden_metrics"]["total_submissions"], 2)
        self.assertEqual(review["available_workbooks"][0]["submission_count"], 6)
        self.assertFalse(any(i["submission_id"] == "second" for g in review["groups"] for i in g["items"]))

    def test_multiple_captures_of_one_submission_are_not_deletable_copies(self):
        self.login()
        for position in (1, 2):
            self.store.upsert_capture_page(page_id=f"link-{position}", event_id="spread", position=position,
                teacher_id="teacher", photo_sha256=f"linked-photo-{position}", status="graded",
                submission_id="a-1-2", **{**self.scope, "page": 2})
        row = self.client.get(PATH).json()["pages"][1]["results"][0]
        self.assertEqual([s["id"] for s in row["submissions"]], ["a-1-2"])
        self.assertEqual(self.discard("a-1-2", page=2).status_code, 409)

    def test_legacy_id_only_link_cannot_requeue_deleted_submission(self):
        self.login()
        sha = self.store.get_submission("second", teacher_id="teacher")["photo_sha256"]
        self.store.upsert_capture_page(page_id="second", event_id="old", position=1, teacher_id="teacher",
                                       photo_sha256=sha, status="graded", **self.scope)
        self.assertEqual(self.discard("second").status_code, 200)
        self.assertIsNone(self.store.resolve_capture_page("second", teacher_id="teacher"))

    def test_removing_first_promotes_next_and_preserves_sibling_and_audit(self):
        self.login()
        for position, page in enumerate((2, 3), 1):
            sid = f"a-1-{page}"
            sha = self.store.get_submission(sid, teacher_id="teacher")["photo_sha256"]
            self.store.upsert_capture_page(page_id=f"scan-{page}", event_id="spread", position=position,
                teacher_id="teacher", class_id="a", student_id="a1", workbook_id=BOOK, page=page,
                photo_sha256=sha, status="graded", submission_id=sid)
        self.store.save_field_override(submission_id="a-1-3", field_id="q1_f1", teacher_verdict="correct",
                                       teacher_note="fixture", reviewed_by="teacher")
        rev = self.store.get_feedback_revision("a")
        self.assertEqual(self.discard("a-1-3").status_code, 200)
        self.assertGreater(self.store.get_feedback_revision("a"), rev)
        self.assertEqual(self.store.get_capture_page("scan-3", teacher_id="teacher")["status"], "discarded")
        self.assertEqual(self.store.get_capture_page("scan-2", teacher_id="teacher")["status"], "graded")
        self.assertEqual(self.client.get(PATH).json()["pages"][-1]["results"][0]["submission_id"], "second")
        feedback = {a["page"]: a["results"][0]["submission_id"]
                    for a in self.store.build_device_feedback("a")["assignments"]}
        self.assertEqual((feedback[2], feedback[3]), ("a-1-2", "second"))
        self.assertTrue(self.store.photo_path(sha).exists())
        with self.store._conn() as conn:
            row = conn.execute("SELECT teacher_note FROM field_overrides WHERE submission_id='a-1-3'").fetchone()
            self.assertEqual(row[0], "fixture")


class ReportWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.app = report_app(directory.name)

    def client(self, user="teacher"):
        c = TestClient(self.app)
        self.addCleanup(c.close)
        if user:
            response = c.post("/api/auth/login", json={"username": user, "password": "fixture"})
            self.assertEqual(response.status_code, 200)
        return c

    def test_permissions_and_book_scope(self):
        for name, status in [(None, 401), ("other", 403)]:
            client = self.client(name)
            for compare in (True, False):
                self.assertEqual(client.get(PATH, params={"comparison": compare}).status_code, status)
        client = self.client()
        self.assertEqual(client.get(PATH + "?workbook_id=unrelated").status_code, 400)
        self.assertEqual(client.get("/api/classes/c/learning-report").json()["pages"], [])

    def test_projection_and_comparison(self):
        c = self.client()
        full = c.get(PATH, headers={"Accept-Encoding": "gzip"})
        self.assertEqual(full.headers["content-encoding"], "gzip")
        self.assertIn("no-store", full.headers["cache-control"])
        plain = c.get(PATH, headers={"Accept-Encoding": "gzip;q=0, identity"})
        self.assertNotIn("content-encoding", plain.headers)
        self.assertEqual(full.json(), plain.json())
        report = full.json()
        self.assertEqual(len(report["students"]), 5)
        self.assertEqual(len(report["bank"]), 16)
        self.assertEqual(sum(q["printable"] for q in report["bank"]), 16)
        self.assertEqual([p["page"] for p in report["pages"]], [1, 2, 3])
        comparison = c.get(PATH+"?comparison=true")
        self.assertIn("no-store", comparison.headers["cache-control"])
        self.assertEqual(set(comparison.json()), {"cells"})
        cells = comparison.json()["cells"]
        self.assertEqual(len(cells), 12)
        for cell in cells:
            self.assertFalse(set(cell)-{"page", "sha", "field_id", "correct", "incorrect", "uncertain"})
        self.assertEqual(sum(x.get("incorrect", 0) for x in cells), 9)
        self.assertEqual(sum(x.get("uncertain", 0) for x in cells), 3)

    def test_assets_allow_list(self):
        c = self.client(None)
        html = c.get("/").text
        for asset in ("report.js", "report_metrics.js", "report_paper.js", "report_scan.js", "report.css"):
            path = "/report-assets/"+asset
            self.assertIn(path, html)
            self.assertEqual(c.get(path).status_code, 200)
        self.assertEqual(c.get("/report-assets/web.py").status_code, 404)

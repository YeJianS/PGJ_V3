"""Teacher report page overlays, using synthetic submissions and no locator."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from pgj.service import _sha256_json
from pgj.web import SESSION_COOKIE, create_app

BOOK = "WB-G2A-2025"
URL = "/api/submissions/sample/scan"
PHOTO = "/api/submissions/sample/photo"
CAPTURE = "/api/capture-pages/archive"


class ReportScanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.locator = Mock(side_effect=AssertionError("a teacher scan must not request a locator"))
        app = create_app(Path(temp.name), vlm_client_factory=self.locator, enable_worker=False)
        self.store = app.state.store
        self.client = self.enterContext(TestClient(app))
        for teacher in ("owner", "other", "admin"):
            self.store.create_teacher(teacher_id=teacher, username=teacher, display_name=teacher,
                                      password="test-only", is_admin=teacher == "admin")
        for cid, teacher in (("c", "owner"), ("elsewhere", "other")):
            self.store.create_class(class_id=cid, teacher_id=teacher, name=cid)
            self.store.add_student(student_id=cid + "-student", class_id=cid, seat_no="01", name="private-name")
        self.token = self.store.issue_device_token(device_id="sim", teacher_id="owner", class_id="c",
                                                   raw_token="synthetic-classroom")
        buf = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(buf, "JPEG")
        self.sha, self.photo = self.store.store_photo_bytes(buf.getvalue())
        self.questions = [
            {"question_id": "one", "title": "4. private-question",
             "fields": [{"field_id": fid, "prompt_label": "private-field"} for fid in ("a", "b", "c")]},
            {"question_id": "two", "title": "5. private-question", "fields": [{"field_id": "d"}]},
        ]
        self.records = {
            "a": {"verdict": "incorrect", "literal": "private-literal", "evidence_kind": "digits",
                  "evidence_box": [.1, .2, .3, .4]},
            "b": {"verdict": "uncertain", "literal": "private-reading", "evidence_kind": "digits",
                  "evidence_box": [.5, .6, .7, .8]},
            "c": {"verdict": "correct", "literal": "private-correct", "evidence_kind": "digits",
                  "evidence_box": [.1, .7, .2, .9]},
        }
        self.save()
        self.login("owner")

    def login(self, teacher):
        self.client.cookies.set(SESSION_COOKIE, self.store.create_session(teacher))

    def capture(self, **changes):
        values = {"page_id": "archive", "event_id": "synthetic", "position": 1, "teacher_id": "owner",
                  "class_id": "c", "student_id": "c-student", "workbook_id": BOOK, "page": 12,
                  "photo_sha256": self.sha, "status": "archived_marked", "has_blue_star": True}
        self.store.upsert_capture_page(**{**values, **changes})

    def revision(self, url=URL):
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertNotIn(self.sha, response.text)
        token = response.json()["photo_revision"]
        self.assertRegex(token, r"^[0-9a-f]{64}$")
        return {"X-Report-Revision": token}

    def save(self, sid="sample", *, teacher="owner", cid="c", frozen=None, excluded=("d",), display=True):
        run = {"submission_id": sid, "page": 12, "workbook_id": BOOK, "scope": "objective",
               "records": self.records,
               "frozen_inputs": {"photo_sha256": self.sha, "answer_key_sha256": frozen},
               "calls": {"private-model": "private-response"}}
        if display:
            run["display_questions"] = self.questions
        if excluded is not None:
            run["excluded_fields"] = list(excluded)
        self.store.save_submission(submission_id=sid, teacher_id=teacher, class_id=cid,
                                   student_id=cid + "-student", run=run)

    def test_teacher_and_device_see_same_marks_including_two_states_on_one_question(self):
        response = self.client.get(URL, params={"state": "correct", "field_id": "a", "verdict": "correct"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertNotIn("private-", response.text)
        data = response.json()
        self.assertEqual(data["submission_id"], "sample")
        self.assertEqual((data["class_id"], data["student_id"], data["workbook_id"], data["page"]),
                         ("c", "c-student", BOOK, 12))
        self.assertNotIn("photo_sha256", data)
        self.assertNotIn(self.sha, response.text)
        self.assertEqual(data["incorrect_questions"], ["4"])
        self.assertEqual(data["review_questions"], ["4"])
        self.assertEqual(data["omission"]["note"], "第5题未批")
        self.assertEqual(data["unlocated"], [])
        self.assertEqual([mark["verdict"] for mark in data["marks"]], ["incorrect", "review"])
        self.assertAlmostEqual(data["marks"][0]["region"]["x"], .094)
        self.assertEqual(data["marks"][0]["region"]["scope"], "field")
        self.client.cookies.clear()
        headers = {"Authorization": "Bearer " + self.token}
        device = self.client.get("/api/capture-device/scans/sample", headers=headers)
        self.assertEqual(device.status_code, 200)
        expected = {k: v for k, v in data.items() if k not in {"class_id", "student_id", "workbook_id", "photo_revision"}}
        self.assertEqual(device.json(), {**expected, "photo_sha256": self.sha})
        self.locator.assert_not_called()

    def test_latest_teacher_decision_wins_without_exposing_notes(self):
        for field, verdict in (("a", "correct"), ("b", "incorrect"), ("c", "uncertain")):
            self.store.save_field_override(submission_id="sample", field_id=field, teacher_verdict=verdict,
                                           teacher_note="private-note", reviewed_by="private-user")
        response = self.client.get(URL, params={"state": "incorrect", "field_id": "a"})
        self.assertNotIn("private-", response.text)
        data = response.json()
        self.assertEqual(data["source"], "teacher_review")
        self.assertEqual([m["verdict"] for m in data["marks"]], ["incorrect", "review"])
        self.assertAlmostEqual(data["marks"][0]["region"]["x"], .494)
        self.assertAlmostEqual(data["marks"][1]["region"]["y"], .694)
        self.locator.assert_not_called()

    def test_missing_or_invalid_positions_are_listed_without_starting_locator(self):
        for rec in self.records.values():
            rec.pop("evidence_box")
        self.save()
        for boxes in ({}, {"focus_boxes": {"a": [20, 40, 10, 50], "b": [100, 300, 400]}}):
            with patch("pgj.web.ScanBoxCache.get", return_value=boxes) as get:
                data = self.client.get(URL).json()
                self.assertEqual(data["marks"], [])
                self.assertEqual(data["unlocated"], [{"verdict": v, "label": "第4题"} for v in ("incorrect", "review")])
                self.assertTrue(get.called)
                self.assertTrue(all(c.kwargs == {"wait": False, "cache_only": True} for c in get.call_args_list))
        with patch("pgj.web.ScanBoxCache.get", return_value={"focus_boxes": {"a": [100, 200, 300, 400]}}):
            data = self.client.get(URL).json()
            self.assertEqual([m["verdict"] for m in data["marks"]], ["incorrect"])
            self.assertEqual(data["unlocated"], [{"verdict": "review", "label": "第4题"}])
        self.locator.assert_not_called()

    def test_matching_blank_only_and_nearby_box_is_explicit(self):
        try:
            from pgj import review_context
        except ImportError:
            self.skipTest("optional local image alignment is unavailable")
        for rec in self.records.values():
            rec.pop("evidence_box")
        key = {"workbook_id": BOOK, "page": 12, "blank_photo_sha256": self.sha,
               "status": "teacher_approved", "questions": self.questions, "rules": []}
        self.store.save_answer_key(key)
        saved = self.client.put("/api/answer-keys/12/slot-anchors", params={"workbook_id": BOOK},
                                json={"anchors": {"a": [150, 250], "b": [350, 450]}})
        self.assertTrue(saved.json()["saved"])
        self.save(frozen=_sha256_json(self.store.get_answer_key(BOOK, 12)))
        with patch.object(review_context, "scan_slots", return_value={"a": ("nearby", [100, 200, 200, 300])}) as match:
            data = self.client.get(URL).json()
            self.assertTrue(data["marks"][0]["related"])
            self.assertEqual(data["marks"][0]["region"]["scope"], "nearby")
            self.assertEqual(data["unlocated"], [{"verdict": "review", "label": "第4题"}])
            self.save(frozen="unrelated")
            self.assertEqual(self.client.get(URL).json()["marks"], [])
            match.assert_called_once()
        self.locator.assert_not_called()

    def test_rotated_photo_preserves_oriented_evidence_and_ignores_legacy_boxes(self):
        buf, orientation = io.BytesIO(), Image.Exif()
        orientation[274] = 6
        Image.new("RGB", (300, 200), "white").save(buf, "JPEG", exif=orientation)
        self.sha, self.photo = self.store.store_photo_bytes(buf.getvalue())
        self.records["b"].pop("evidence_box")
        self.save()
        legacy = {"question_box": [100, 50, 800, 600], "focus_boxes": {"b": [200, 350, 400, 450]}}
        with patch("pgj.web.ScanBoxCache.get", return_value=legacy) as get:
            data = self.client.get(URL).json()
            self.assertEqual([m["verdict"] for m in data["marks"]], ["incorrect"])
            self.assertAlmostEqual(data["marks"][0]["region"]["x"], .094)
            self.assertEqual(data["unlocated"], [{"verdict": "review", "label": "第4题"}])
            get.return_value = {**legacy, "exif_transposed": True}
            current = self.client.get(URL).json()
            self.assertEqual([m["verdict"] for m in current["marks"]], ["incorrect", "review"])
            self.assertTrue(all(c.kwargs.get("cache_only") for c in get.call_args_list))
        self.locator.assert_not_called()

    def test_requires_teacher_ownership_and_class_access(self):
        self.client.cookies.clear()
        self.assertEqual(self.client.get(URL).status_code, 401)
        self.assertEqual(self.client.get(URL, headers={"Authorization": "Bearer " + self.token}).status_code, 401)
        self.login("other")
        self.assertEqual(self.client.get(URL).status_code, 404)
        self.save("wrong-class", teacher="other", cid="c")
        self.assertEqual(self.client.get("/api/submissions/wrong-class/scan").status_code, 404)
        self.login("owner")
        self.assertEqual(self.client.get("/api/submissions/wrong-class/scan").status_code, 404)
        self.login("admin")
        self.assertEqual(self.client.get(URL).status_code, 200)
        self.assertEqual(self.client.get("/api/submissions/nonexistent/scan").status_code, 404)

    def test_inactive_student_withdrawn_page_or_archive_cannot_supply_marks(self):
        self.store.set_student_active("c-student", teacher_id="owner", active=False)
        self.assertEqual(self.client.get(URL).status_code, 404)
        self.store.set_student_active("c-student", teacher_id="owner", active=True)
        self.assertEqual(self.client.get(URL).status_code, 200)
        for status in ("archived_marked", "discarded"):
            self.store.upsert_capture_page(page_id="sample", event_id="synthetic", position=1,
                                           teacher_id="owner", class_id="c", student_id="c-student",
                                           workbook_id=BOOK, page=12, photo_sha256=self.sha, status=status)
            self.assertEqual(self.client.get(URL).status_code, 404)
            self.assertEqual(self.client.get("/api/submissions/cp_sample/scan").status_code, 404)
        self.locator.assert_not_called()

    def test_missing_or_replaced_bytes_are_not_returned(self):
        headers = self.revision()
        self.photo.write_bytes(b"unrelated")
        response = self.client.get(PHOTO, headers=headers)
        self.assertEqual(response.status_code, 412)
        self.assertNotIn(b"unrelated", response.content)
        self.photo.unlink()
        self.assertEqual(self.client.get(URL).status_code, 404)
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 404)

    def test_report_photo_rechecks_current_submission_identity_and_decisions(self):
        headers = self.revision()
        self.assertEqual(headers, self.revision())
        photo = self.client.get(PHOTO, headers=headers)
        self.assertEqual(photo.content, self.photo.read_bytes())
        self.assertEqual(photo.headers["cache-control"], "private, no-store")
        self.assertEqual(self.client.get(PHOTO, headers={"X-Report-Revision": ""}).status_code, 412)
        self.store.save_field_override(submission_id="sample", field_id="a", teacher_verdict="correct",
                                       teacher_note="", reviewed_by="owner")
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 412)
        headers = self.revision()
        self.store.add_student(student_id="new", class_id="c", seat_no="02", name="private-new")
        self.store.reassign_submission_student("sample", new_student_id="new")
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 412)
        self.assertEqual(self.client.get(URL).json()["student_id"], "new")
        headers = self.revision()
        self.store.reassign_submission_student("sample", new_student_id="elsewhere-student", new_class_id="elsewhere")
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 404)
        self.login("other")
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 412)
        self.assertEqual(self.client.get(PHOTO, headers=self.revision()).status_code, 200)

    def test_archive_and_ungraded_states_are_authorized_and_revision_bound(self):
        previous = None
        for status, state in (("archived_marked", "archived"), ("awaiting_answer_key", "ungraded"),
                              ("requeued", "grading"), ("processing", "grading"), ("failed", "error")):
            self.capture(status=status)
            headers = self.revision(CAPTURE + "/scan")
            self.assertEqual(self.client.get(CAPTURE + "/scan").json(), {
                "class_id": "c", "student_id": "c-student", "page": 12, "workbook_id": BOOK,
                "state": state, "photo_revision": headers["X-Report-Revision"]})
            current = self.client.get(CAPTURE + "/photo", headers=headers)
            self.assertEqual(current.content, self.photo.read_bytes())
            self.assertEqual(current.headers["cache-control"], "private, no-store")
            if previous:
                self.assertEqual(self.client.get(CAPTURE + "/photo", headers=previous).status_code, 412)
            previous = headers
        for status in ("discarded", "unknown_class", "blank_candidate", "graded"):
            self.capture(status=status)
            self.assertEqual(self.client.get(CAPTURE + "/scan").status_code, 404)
            self.assertEqual(self.client.get(CAPTURE + "/photo", headers=previous).status_code, 404)
        self.locator.assert_not_called()

    def test_capture_revision_binds_roster_page_book_and_actual_photo(self):
        self.capture()
        headers = self.revision(CAPTURE + "/scan")
        self.assertEqual(self.client.get(PHOTO, headers=headers).status_code, 412)
        self.store.add_student(student_id="new", class_id="c", seat_no="02", name="private-new")
        other_photo = self.store.store_photo_bytes(b"synthetic-change")[0]
        for change in ({"student_id": "new"}, {"page": 13}, {"workbook_id": "other-book"}):
            self.capture(**change)
            self.assertEqual(self.client.get(CAPTURE + "/photo", headers=headers).status_code, 412)
        # Normal capture updates preserve the original photo. Recreate the
        # synthetic row to simulate an ID reused with a different file.
        self.store.delete_capture_page("archive")
        self.capture(photo_sha256=other_photo)
        self.assertEqual(self.client.get(CAPTURE + "/photo", headers=headers).status_code, 412)
        self.store.delete_capture_page("archive")
        for change in ({"student_id": None}, {"student_id": "elsewhere-student"}, {"page": None},
                       {"workbook_id": None}, {"class_id": "elsewhere", "student_id": "elsewhere-student"}):
            self.capture(**change)
            self.assertEqual(self.client.get(CAPTURE + "/scan").status_code, 404)
            self.assertEqual(self.client.get(CAPTURE + "/photo", headers=headers).status_code, 404)
        self.capture()
        self.store.set_student_active("c-student", teacher_id="owner", active=False)
        self.assertEqual(self.client.get(CAPTURE + "/photo", headers=headers).status_code, 404)
        self.assertEqual(self.client.get(CAPTURE + "/scan").status_code, 404)

    def test_revision_never_grants_access_and_legacy_photo_routes_are_unchanged(self):
        self.capture()
        for scan, image in ((URL, PHOTO), (CAPTURE + "/scan", CAPTURE + "/photo")):
            self.login("owner")
            headers = self.revision(scan)
            legacy = self.client.get(image)
            self.assertEqual(legacy.content, self.photo.read_bytes())
            self.assertEqual(legacy.headers["cache-control"], "private, max-age=3600")
            self.client.cookies.clear()
            self.assertEqual(self.client.get(image, headers=headers).status_code, 401)
            self.assertEqual(self.client.get(scan, headers={"Authorization": "Bearer " + self.token}).status_code, 401)
            self.login("other")
            self.assertEqual(self.client.get(image, headers=headers).status_code, 404)
            self.assertEqual(self.client.get(scan).status_code, 404)
            self.login("admin")
            self.assertEqual(self.client.get(image, headers=headers).status_code, 200)

    def test_legacy_blank_is_omitted_but_objective_blank_still_needs_review(self):
        self.questions = self.questions[:1]
        self.questions[0]["fields"] = self.questions[0]["fields"][1:]
        del self.records["a"]
        self.records["b"].update(status="blank", source="legacy", literal="")
        self.save(excluded=None)
        data = self.client.get(URL).json()
        self.assertIn("已批部分均判对", data["summary"])
        self.assertEqual(data["omission"]["short"], "未批1处")
        self.assertEqual((data["marks"], data["review_questions"], data["unlocated"]), ([], [], []))
        self.records["b"]["source"] = "objective"
        self.save(excluded=[])
        data = self.client.get(URL).json()
        self.assertEqual(data["review_questions"], ["4"])
        self.assertEqual([m["verdict"] for m in data["marks"]], ["review"])
        self.assertNotIn("omission", data)
        self.save(excluded=["b"])
        data = self.client.get(URL).json()
        self.assertEqual((data["marks"], data["review_questions"]), ([], []))
        self.assertEqual(data["omission"]["short"], "未批1处")

    def test_unknown_coverage_and_a_new_answer_key_do_not_relabel_an_old_scan(self):
        self.questions = self.questions[:1]
        self.questions[0]["fields"] = self.questions[0]["fields"][2:]
        self.records = {"c": self.records["c"]}
        self.save(excluded=None)
        self.assertEqual(self.client.get(URL).json()["summary"], "仅批客观题，均判对")
        self.save(excluded=[])
        self.assertEqual(self.client.get(URL).json()["summary"], "本页作答全部判对")
        self.records["c"]["verdict"] = "incorrect"
        self.store.save_answer_key({"workbook_id": BOOK, "page": 12, "status": "teacher_approved",
                                    "questions": self.questions, "rules": []})
        self.save(excluded=[], frozen="unrelated", display=False)
        data = self.client.get(URL).json()
        self.assertEqual(data["incorrect_questions"], [])
        self.assertEqual(data["unlocated"], [{"verdict": "incorrect", "label": "题号待核"}])
        key = self.store.get_answer_key(BOOK, 12)
        self.records["c"]["verdict"] = "correct"
        self.save(excluded=[], frozen=_sha256_json(key), display=False)
        with patch.object(self.store, "get_answer_key", return_value=key) as load:
            self.assertEqual(self.client.get(URL).json()["summary"], "本页作答全部判对")
            load.assert_called_once_with(BOOK, 12)


if __name__ == "__main__":
    unittest.main()

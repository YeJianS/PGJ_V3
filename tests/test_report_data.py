"""Synthetic report evidence, including the same scan history shown by the collector."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from pgj.collector_feedback import display_questions
from pgj.report_data import class_report_data
from pgj.service import _sha256_json
from pgj.storage import PGJStore
from pgj.time_utils import iso_to_epoch_seconds


BOOK = "WB-G2A-2025"


class ReportDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = PGJStore(Path(directory.name))
        self.store.create_teacher(teacher_id="t", username="t", display_name="模拟教师", password="fixture")
        self.store.create_class(class_id="c", teacher_id="t", name="模拟班")
        for number in (3, 1, 2):
            self.store.add_student(student_id=f"s{number}", class_id="c", seat_no=str(number), name=f"模拟{number}")
        self.key = {
            "page": 12, "workbook_id": BOOK, "status": "teacher_approved",
            "draft_meta": {"created_at": "2026-12-01T00:00:00Z"},
            "questions": [{
                "question_id": "q1", "title": "口算",
                "fields": [{"field_id": "q1_f1", "prompt_label": "2+3=（ ）"}],
            }],
            "rules": [{
                "rule_id": "r1", "field_ids": ["q1_f1"], "kind": "integer", "expected": 5,
                "knowledge_ids": ["KP-U01-01"], "competency_ids": ["COMP-01"],
            }],
        }
        self.store.save_answer_key(self.key, approved_by="t")
        self.frozen = self.store.get_answer_key(BOOK, 12)

    def scan(self, sid, *, student="s1", page=12, book=BOOK, status="graded", day=1,
             verdict="incorrect", hashed=True, **run):
        context = dict(teacher_id="t", class_id="c", student_id=student)
        if status == "graded":
            frozen = {"photo_sha256": "hidden-photo-hash"}
            if hashed:
                frozen["answer_key_sha256"] = _sha256_json(self.frozen)
            self.store.save_submission(submission_id=sid, **context, run={
                "workbook_id": book, "page": page, "frozen_inputs": frozen,
                "display_questions": display_questions(self.frozen),
                "records": {"q1_f1": {"verdict": verdict, "literal": "6", "readings": ["hidden-reading"]}},
                "calls": {"hidden-model-response": True},
                **run,
            })
        event = self.store.record_capture_event(
            event_id=sid, teacher_id="t", class_id="c", device_id="test",
            captured_at=f"2026-12-{day:02d}T10:00:00+08:00", roster_sha256="",
            original_bytes=sid.encode(), page_bytes_list=[sid.encode()],
        )
        self.store.upsert_capture_page(
            page_id=sid, event_id=sid, position=1, **context, workbook_id=book,
            page=page, photo_sha256=event["original_sha256"], status=status,
            submission_id=sid if status == "graded" else None,
        )

    def report(self, book=None):
        return class_report_data(self.store, "c", book)

    def test_bound_books_and_active_roster_before_any_scan(self):
        self.store.upsert_workbook(workbook_id="extra", name="另册")
        self.store.upsert_workbook(workbook_id="other", name="他班")
        self.store.set_class_workbooks("c", [BOOK, "extra"], default_workbook_id="extra")
        report = self.report()
        self.assertEqual(report["pages"], [])
        self.assertEqual(report["workbook_id"], "extra")
        self.assertEqual([w["id"] for w in report["workbooks"]], ["extra", BOOK])
        self.assertEqual([s["number"] for s in report["students"]], ["01", "02", "03"])
        with self.assertRaises(ValueError):
            self.report("other")

    def test_first_by_capture_time_overrides_archive_and_discard(self):
        self.scan("second", day=2, verdict="correct")
        self.scan("first", day=1)
        self.scan("archive", status="archived_marked", day=3)
        self.scan("last", status="archived_marked", day=4)
        page = self.report()["pages"][0]
        self.assertEqual(page["captured_at"], iso_to_epoch_seconds("2026-12-01T10:00:00+08:00"))
        self.assertEqual([r["state"] for r in page["results"]], ["graded", "missing", "missing"])
        first = page["results"][0]
        self.assertEqual(first["submission_id"], "first")
        self.assertEqual(first["photo_url"], "/api/submissions/first/photo")
        self.assertEqual(first["archive_url"], "/api/capture-pages/last/photo")
        self.assertEqual([s["id"] for s in first["submissions"]], ["first", "second"])
        self.assertEqual(first["fields"][0]["verdict"], "incorrect")
        self.assertFalse(first["fields"][0]["reviewed"])
        self.store.save_field_override(submission_id="first", field_id="q1_f1", teacher_verdict="uncertain",
                                       teacher_note="hidden-note", reviewed_by="t")
        rev = self.store.get_feedback_revision("c")
        reviewed = self.report()["pages"][0]["results"][0]
        self.assertEqual(self.store.get_feedback_revision("c"), rev)
        self.assertEqual(reviewed["state"], "review")
        self.assertEqual(reviewed["fields"][0]["verdict"], "uncertain")
        self.assertTrue(reviewed["fields"][0]["reviewed"])
        self.assertNotIn("hidden-", json.dumps(reviewed))
        feedback = self.store.build_device_feedback("c")["assignments"][0]["results"][0]
        self.assertEqual(feedback["first_scan"]["submission_id"], reviewed["submission_id"])
        self.assertEqual(feedback["state"], reviewed["state"])
        self.store.discard_capture_page("first", teacher_id="t")
        replacement = self.report()["pages"][0]["results"][0]
        self.assertEqual(replacement["submission_id"], "second")
        self.assertEqual(replacement["fields"][0]["verdict"], "correct")
        self.assertFalse(replacement["fields"][0]["reviewed"])

    def test_historical_labels_survive_revised_or_removed_key_without_new_answer(self):
        self.scan("a")
        original = self.report()["pages"][0]["results"][0]
        self.assertEqual(original["key_status"], "matched")
        field = original["fields"][0]
        self.assertEqual((field["number"], field["prompt"], field["answer"]), ("1", "2+3=（ ）", "5"))
        self.assertEqual(field["knowledge"], ["按给定标准分类"])
        self.assertEqual(field["competencies"], ["数感"])
        self.key["questions"][0]["fields"][0]["prompt_label"] = "4+4=（ ）"
        self.key["rules"][0]["expected"] = 8
        self.store.save_answer_key(self.key, approved_by="t")
        changed = self.report()["pages"][0]["results"][0]
        self.assertEqual(changed["key_status"], "changed")
        self.assertEqual(changed["fields"][0]["prompt"], field["prompt"])
        self.assertEqual(changed["fields"][0]["answer"], "")
        self.assertEqual(changed["fields"][0]["knowledge_ids"], [])
        self.store.delete_answer_key(BOOK, 12)
        removed = self.report()["pages"][0]["results"][0]
        self.assertEqual(removed["key_status"], "missing")
        self.assertEqual(removed["fields"], changed["fields"])

    def test_legacy_no_hash_no_questions_never_borrow_current_answer(self):
        self.scan("old", hashed=False, display_questions=[], records={
            "q1_f1": {"verdict": "incorrect", "literal": 0, "knowledge_ids": ["old", "old"]},
            "other": {"verdict": "not-recognized"},
        })
        row = self.report()["pages"][0]["results"][0]
        self.assertEqual((row["key_status"], row["answer_key_sha256"]), ("unknown", ""))
        self.assertEqual(row["state"], "review")
        first, second = row["fields"]
        self.assertEqual((first["number"], first["literal"], first["answer"]), ("1", "0", ""))
        self.assertIsNone(first["position"])
        self.assertEqual(first["knowledge"], ["old"])
        self.assertEqual((second["number"], second["verdict"]), ("", "uncertain"))

    def test_ungraded_archived_and_failed_never_produce_outcomes(self):
        self.scan("archive", status="archived_marked")
        self.scan("wait", student="s2", status="awaiting_answer_key")
        self.scan("retry", student="s3", status="requeued")
        self.scan("failed", page=11, day=2, status="failed")
        self.scan("process", student="s2", page=11, day=2, status="processing")
        self.scan("ignored", student="s3", page=11, status="skipped_blank")
        first, second = self.report()["pages"]
        self.assertEqual((first["page"], second["page"]), (12, 11))
        self.assertEqual([r["state"] for r in first["results"]], ["archived", "ungraded", "grading"])
        self.assertEqual([r["state"] for r in second["results"]], ["error", "grading", "missing"])
        self.assertTrue(all(not r["fields"] and not r["submissions"] for r in first["results"] + second["results"]))
        self.assertTrue(first["results"][0]["archived"])
        self.assertIsNone(second["results"][2]["photo_url"])

    def test_visible_objective_blank_and_unassessed_fields_stay_separate(self):
        self.scan("a", scope="objective", excluded_fields=["omitted"], display_questions=[
            {"question_id": "q1", "fields": [{"field_id": "omitted"}, {"field_id": "q1_f1"}]},
        ], records={
            "q1_f1": {"verdict": "incorrect", "status": "blank", "source": "objective"},
            "omitted": {"verdict": "correct"},
        })
        self.scan("b", student="s2", records={"q1_f1": {"verdict": "incorrect", "status": "blank"}})
        self.scan("c", student="s3", scope="objective", records={}, excluded_fields=["q1_f1"])
        a, b, c = self.report()["pages"][0]["results"]
        self.assertTrue(a["objective_only"])
        self.assertEqual(a["excluded"], 1)
        self.assertEqual(a["fields"][0]["position"], 2)
        self.assertEqual([f["verdict"] for f in a["fields"]], ["incorrect"])
        self.assertEqual((b["state"], b["fields"]), ("ungraded", []))
        self.assertEqual((c["state"], c["excluded"]), ("ungraded", 1))

    def test_unknown_objective_coverage_stays_distinct_from_proven_coverage(self):
        self.scan("old", scope="objective", verdict="correct")
        self.scan("full", student="s2", scope="objective", excluded_fields=[], verdict="correct")
        self.scan("short", student="s3", scope="objective", verdict="correct", excluded_fields=[],
                  display_questions=[{"question_id": "q1", "fields": [{"field_id": "q1_f1"}, {"field_id": "x"}]}])
        old, full, short = self.report()["pages"][0]["results"]
        self.assertEqual([r["excluded"] for r in (old, full, short)], [0, 0, 0])
        self.assertTrue(old["coverage_unknown"])
        self.assertFalse(full.get("coverage_unknown"))
        self.assertTrue(short["coverage_unknown"])

    def test_no_mixing_across_workbooks_students_or_classes(self):
        self.scan("here")
        self.scan("other-book", day=2, book="historical", verdict="correct")
        self.scan("inactive", day=3, student="s2")
        self.store.set_student_active("s2", teacher_id="t", active=False)
        self.store.create_class(class_id="other", teacher_id="t", name="另班")
        self.store.add_student(student_id="elsewhere", class_id="other", seat_no="01", name="模拟他班")
        self.scan("foreign", student="elsewhere", day=4, book="unrelated")
        self.scan("unassigned", student=None, day=5)
        report = self.report()
        self.assertEqual(report["workbook_id"], "historical")
        self.assertEqual([s["id"] for s in report["students"]], ["s1", "s3"])
        self.assertEqual(report["pages"][0]["results"][0]["fields"][0]["verdict"], "correct")
        self.assertEqual(self.report(BOOK)["pages"][0]["results"][0]["fields"][0]["verdict"], "incorrect")
        with self.assertRaises(ValueError):
            self.report("unrelated")

    def test_comparison_matches_detailed_report_with_no_peer_data(self):
        self.scan("s1-first", records={
            "q1_f1": {"verdict": "incorrect", "literal": "hidden-incorrect"},
            "q1_f2": {"verdict": "correct", "status": "blank"},
            "q1_f3": {"verdict": "incorrect", "status": "blank", "source": "objective"},
            "q1_f4": {"verdict": "correct"},
        }, excluded_fields=["q1_f4"])
        self.scan("s1-second", day=3, verdict="correct")
        self.scan("s2-first", student="s2", verdict="correct")
        self.scan("s3-old", student="s3", hashed=False)
        self.scan("archive", status="archived_marked", student="s2", day=4)
        self.store.save_field_override(submission_id="s1-first", field_id="q1_f1", teacher_verdict="uncertain",
                                       teacher_note="hidden-note", reviewed_by="t")
        expected = Counter()
        for page in self.report()["pages"]:
            for result in page["results"]:
                if result["answer_key_sha256"]:
                    for f in result["fields"]:
                        expected[page["page"], result["answer_key_sha256"], f["field_id"], f["verdict"]] += 1
        with patch("pgj.report_data.approved_keys", side_effect=AssertionError("unused peer key")):
            peer = class_report_data(self.store, "c", BOOK, comparison=True)
        self.assertEqual(set(peer), {"cells"})
        self.assertEqual(len(peer["cells"]), 2)
        actual = Counter()
        for cell in peer["cells"]:
            self.assertLessEqual(set(cell), {"page", "sha", "field_id", "correct", "incorrect", "uncertain"})
            for verdict in ("correct", "incorrect", "uncertain"):
                actual[cell["page"], cell["sha"], cell["field_id"], verdict] += cell.get(verdict, 0)
        self.assertEqual(expected, actual)
        self.assertEqual(sum(actual.values()), 3)
        self.assertNotIn("hidden-", json.dumps(peer))

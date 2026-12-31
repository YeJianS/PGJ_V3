"""Complete answer positions from grading to teacher, device, comparisons and reports."""

import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from pgj.collector_feedback import display_questions
from pgj.response_units import freeze_units, group_reference, override_key, project_units, unit_plan
from pgj.review_context import group_region, result_slots
from pgj.service import _sha256_json, build_exception_list
from pgj.visual_audit import scan_region
from pgj.web import SESSION_COOKIE, create_app

BOOK = "WB-G2A-2025"
IDS = ["a", "b", "c"]


def key():
    templates = ["{{slot}}+___=___", "___+{{slot}}=___", "___+___={{slot}}"]
    return {
        "workbook_id": BOOK, "page": 9, "status": "teacher_approved",
        "questions": [{"question_id": "q", "title": "3. 填一填",
                       "fields": [{"field_id": fid, "display_template": tpl, "prompt_label": tpl}
                                  for fid, tpl in zip(IDS, templates, strict=True)]}],
        "rules": [{"rule_id": "r" + f, "field_ids": [f], "kind": "integer", "expected": n,
                   "basis": "按题意填数", "knowledge_ids": ["k" + f]} for f, n in zip(IDS, (2, 2, 4), strict=True)],
    }


def example(ak):
    recs = {}
    for fid, value in zip(IDS, ("2", "3", "6"), strict=True):
        recs[fid] = {"field_id": fid, "source": "objective", "kind": "integer",
                     "verdict": "correct" if fid == "a" else "incorrect", "status": "written",
                     "literal": value, "reason": "value_mismatch", "review_required": fid != "a",
                     "knowledge_ids": ["k" + fid],
                     "readings": [{"call": 0, "literal": value}, {"call": 1, "literal": "5"}]}
    return {"submission_id": "s", "scope": "objective", "page": 9, "workbook_id": BOOK,
            "display_questions": display_questions(ak), "frozen_inputs": {"answer_key_sha256": _sha256_json(ak)},
            "records": recs, "excluded_fields": []}


class UnitTests(unittest.TestCase):
    def test_frozen_groups_survive_key_changes_and_preserve_component_readings(self):
        ak = key()
        raw = example(ak)
        snapshot = copy.deepcopy(raw)
        run = freeze_units(raw, ak)
        changed = unit_plan({**ak, "answer_groups": []})
        self.assertEqual(project_units(raw, {}, changed)[0], raw)
        self.assertEqual(project_units(raw, {}, unit_plan(ak))[0]["records"].keys(), {"a"})
        view, _ = project_units(run, {}, changed)
        self.assertEqual(list(view["records"]), ["a"])
        rec = view["records"]["a"]
        self.assertEqual((rec["literal"], rec["verdict"]), ("2+3=6", "incorrect"))
        self.assertEqual([r["literal"] for r in rec["readings"]], ["2+3=6", "5+5=5"])
        self.assertEqual(rec["knowledge_ids"], ["ka", "kb", "kc"])
        self.assertEqual(raw, snapshot)
        self.assertEqual(project_units(view, {}), (view, {}))
        metrics = build_exception_list([run])["teacher_burden_metrics"]
        self.assertEqual((metrics["total_fields"], metrics["review_fields"], metrics["total_incorrect_fields"]),
                         (1, 1, 1))
        split = {**ak, "answer_groups": []}
        self.assertEqual(len(project_units(freeze_units(example(split), split), {})[0]["records"]), 3)

    def test_incomplete_prior_decisions_cannot_confirm_a_unit(self):
        ak = key()
        run = freeze_units(example(ak), ak)
        view, ov = project_units(run, {"b": "correct"})
        self.assertEqual(ov, {})
        self.assertTrue(view["records"]["a"]["review_required"])
        self.assertEqual(view["records"]["a"]["verdict"], "uncertain")
        for verdict in ("correct", "incorrect"):
            mixed, decisions = project_units(run, {"b": verdict, "c": "correct"})
            self.assertEqual(decisions, {})
            self.assertEqual(mixed["records"]["a"]["verdict"], verdict)
            self.assertFalse(mixed["records"]["a"]["review_required"])
        self.assertEqual(project_units(run, dict.fromkeys(IDS, "correct"))[1], {"a": "correct"})
        decision = override_key(view["records"]["a"])
        self.assertEqual(project_units(run, {"c": "incorrect", decision: "correct"})[1], {"a": "correct"})

    def test_no_teacher_attribution_of_unreviewed_error_or_loss_of_partial_notes(self):
        ak = key()
        run = freeze_units(example(ak), ak)
        run["records"]["c"]["review_required"] = False
        view, ov = project_units(run, {"b": {"teacher_verdict": "correct", "teacher_note": "看过第2空"}})
        self.assertEqual(ov, {})
        rec = view["records"]["a"]
        self.assertEqual(rec["verdict"], "incorrect")
        self.assertEqual(rec["prior_reviews"], [{"position": 2, "verdict": "correct", "note": "看过第2空"}])
        run["records"]["b"]["verdict"] = "uncertain"
        self.assertEqual(project_units(run, {})[0]["records"]["a"]["verdict"], "uncertain")

    def test_candidate_from_different_reads_is_not_an_individual_transcription(self):
        ak = key()
        run = freeze_units(example(ak), ak)
        del run["records"]["a"]["readings"][0]
        view, _ = project_units(run, {})
        rec = view["records"]["a"]
        self.assertTrue(rec["assembled"])
        self.assertEqual([x["literal"] for x in rec["readings"]], ["5+5=5"])

    def test_mixed_and_all_excluded_do_not_drop_components(self):
        ak = key()
        run = freeze_units(example(ak), ak)
        del run["records"]["c"]
        run["excluded_fields"] = ["c"]
        self.assertEqual(project_units(run, {})[0], run)
        run.update(records={"b": run["records"]["b"]}, excluded_fields=IDS)
        view, _ = project_units(run, {})
        self.assertEqual(view["excluded_fields"], ["a"])
        self.assertEqual(len(view["display_questions"][0]["fields"]), 1)
        self.assertEqual(view["records"], {})

    def test_legacy_ungraded_blank_is_not_folded_into_a_wrong_answer(self):
        ak = key()
        run = freeze_units(example(ak), ak)
        run["records"]["b"].update(status="blank", source="rule", literal="")
        self.assertEqual(project_units(run, {})[0], run)

    def test_reference_keeps_repeated_values_and_conditions(self):
        rule = {"field_ids": IDS, "basis": "条件联动空（a、b、c）：参考值为 2、2、4，答案不唯一"}
        self.assertEqual(group_reference(IDS, "{{slot}}+{{slot}}={{slot}}", dict.fromkeys(IDS, rule),
                                         lambda r: r["basis"]), "参考写法 2+2=4，答案不唯一")

    def test_result_needs_a_unique_blank_sign_and_correct_row(self):
        import numpy as np

        slots = {"a": ("nearby", [190, 80, 330, 120]), "b": ("field", [20, 90, 45, 112])}
        anchors = {"a": [260, 100], "b": [40, 100]}
        with (patch("pgj.review_context._alignment", return_value=(np.eye(3), None)),
              patch("pgj.review_context._blank_equal_signs") as signs):
            signs.return_value = [(200, 100, 85), (200, 140, 85)]
            aligned = result_slots(None, None, anchors, slots, {"a", "b"})
            self.assertEqual(aligned["a"], ("result", [203, 86, 285, 114]))
            self.assertEqual(aligned["b"], slots["b"])
            for unsafe in ([(200, 140, 85)], [(200, 100, 85), (201, 104, 80)], [(200, 100, 32)]):
                signs.return_value = unsafe
                self.assertEqual(result_slots(None, None, anchors, slots, {"a"}), slots)

    def test_no_partial_or_cross_row_geometry(self):
        a = ("field", [20, 200, 60, 230])
        b = ("nearby", [100, 202, 155, 232])
        self.assertEqual(group_region(IDS[:2], {"a": a, "b": b}), ("nearby", [20, 200, 155, 232]))
        self.assertIsNone(group_region(IDS, {"a": a, "b": b}))
        self.assertIsNone(group_region(["b", "a"], {"a": a, "b": b}))
        self.assertIsNone(group_region(IDS[:2], {"a": a, "b": b, "c": ("field", [70, 200, 90, 228])}))
        for other in (a, ("question", b[1]), ("field", [20, 260, 60, 290])):
            self.assertIsNone(group_region(IDS[:2], {"a": a, "b": other}))


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.locator = Mock(side_effect=AssertionError("must not request a paid locator"))
        app = create_app(Path(temp.name), enable_worker=False, vlm_client_factory=self.locator)
        self.client = self.enterContext(TestClient(app))
        self.store = app.state.store
        self.store.create_teacher(teacher_id="t", username="teacher", display_name="T", password="test-only")
        self.store.create_class(class_id="c", teacher_id="t", name="class")
        self.store.add_student(student_id="p", class_id="c", seat_no="01", name="sample")
        token = self.store.issue_device_token(device_id="sim", teacher_id="t", class_id="c", raw_token="test-device")
        self.headers = {"Authorization": "Bearer " + token}
        self.client.cookies.set(SESSION_COOKIE, self.store.create_session("t"))
        buf = io.BytesIO()
        Image.new("RGB", (600, 900), "white").save(buf, "JPEG")
        self.sha = self.store.store_photo_bytes(buf.getvalue())[0]
        self.ak = key()
        self.store.save_answer_key(self.ak, approved_by="t")
        self.url = "/api/classes/c/learning-report?workbook_id=" + BOOK

    def save(self, run):
        run["frozen_inputs"]["photo_sha256"] = self.sha
        self.store.save_submission(submission_id="s", teacher_id="t", class_id="c", student_id="p", run=run)

    def test_one_teacher_decision_and_one_mark_for_two_errors_on_one_row(self):
        self.save(example(self.ak))  # legacy run, exact match
        review = self.client.get("/api/review/exceptions").json()
        self.assertEqual((len(review["groups"]), review["exception_counts"]), (1, {"s": 1}))
        item, = review["groups"][0]["items"]
        self.assertEqual((item["member_ids"], item["literal"]), (IDS, "2+3=6"))
        self.assertEqual(item["expected_text"], "2+2=4")
        slots = {f: ("field", [i * 120, 120, i * 120 + 70, 156]) for i, f in enumerate(IDS, 1)}
        with patch("pgj.review_context.scan_slots", return_value=slots), patch("pgj.web.ScanBoxCache.get",
                return_value={"focus_boxes": {"a": [10, 500, 100, 600]}}):
            # No matching blank file yet. Do not resurrect just the old first opening.
            self.assertEqual(self.client.get(item["highlight_url"]).headers["X-Review-Scope"], "page")
            self.assertEqual(self.client.get("/api/submissions/s/scan").json()["marks"], [])
            self.ak["blank_photo_sha256"] = self.sha
            self.store.save_answer_key(self.ak, approved_by="t")
            self.save(freeze_units(example(self.ak), self.ak))
            response = self.client.put("/api/answer-keys/9/slot-anchors?workbook_id=" + BOOK,
                                       json={"anchors": {f: [x[1][0], 140] for f, x in slots.items()}})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.client.get(item["highlight_url"]).headers["X-Review-Scope"], "field")
            scan = self.client.get("/api/submissions/s/scan").json()
            mark, = scan["marks"]
            self.assertEqual(mark["region"], scan_region([120, 120, 430, 156], "field"))
            self.assertNotIn("2+3", str(scan))
            self.assertEqual(self.client.get("/api/capture-device/scans/s", headers=self.headers).json()["marks"],
                             scan["marks"])
        self.locator.assert_not_called()
        roster = self.client.get("/api/classes/c/summary?page=9").json()["page_roster_rows"][0]
        self.assertEqual((roster["total_fields"], roster["incorrect_fields"]), (1, 1))
        report = self.client.get(self.url).json()
        self.assertEqual(len(report["bank"]), 1)
        field, = report["pages"][0]["results"][0]["fields"]
        self.assertEqual((field["literal"], field["answer"], field["verdict"]), ("2+3=6", "2+2=4", "incorrect"))
        path = "/api/submissions/s/fields/a/override"
        self.assertEqual(self.client.post(path, json={"verdict": "correct"}).status_code, 409)
        self.assertEqual(self.client.post(path.replace("/a/", "/b/"), json={"verdict": "correct"}).status_code, 404)
        result = self.client.post(path, json={"verdict": "correct", "member_ids": IDS})
        self.assertEqual(result.json()["field_id"], "a")
        self.assertEqual(self.client.get("/api/submissions/s/scan").json()["marks"], [])
        self.assertEqual(self.client.get("/api/capture-device/scans/s", headers=self.headers).json()["summary"],
                         "本页作答全部判对")
        peer, = self.client.get(self.url + "&comparison=true").json()["cells"]
        self.assertEqual((peer["field_id"], peer["correct"]), ("a", 1))
        result = self.client.post("/api/review/batch-override", json={"verdict": "incorrect", "items": [
            {"submission_id": "s", "field_id": "a", "member_ids": IDS},
            {"submission_id": "s", "field_id": "a"}, {"submission_id": "s", "field_id": "c"}]})
        self.assertEqual(result.json()["updated"], 1)
        original = self.store.get_submission("s", teacher_id="t")
        self.assertEqual(list(original["overrides"]), [override_key({"member_ids": IDS})])
        self.assertEqual(len(original["run"]["records"]), 3)
        self.assertEqual(self.client.get("/api/submissions/s/scan").json()["incorrect_questions"], ["3"])

    def test_review_of_a_legacy_answer_survives_changed_or_deleted_rubric(self):
        self.save(example(self.ak))
        def raw():
            with self.store._conn() as conn:
                return conn.execute("SELECT run_json FROM submissions WHERE id='s'").fetchone()[0]
        original = raw()
        url = "/api/submissions/s/fields/a/override"
        self.assertEqual(self.client.post(url, json={"verdict": "correct", "member_ids": IDS}).status_code, 200)
        changed = copy.deepcopy(self.ak)
        changed["rules"][1]["expected"] = 7
        changed["answer_groups"] = []
        self.store.save_answer_key(changed, approved_by="t")
        for i in range(2):
            group, = self.client.get("/api/review/exceptions").json()["groups"]
            self.assertEqual(group["expected_text"], "")
            self.assertEqual(group["items"][0]["teacher_verdict"], "correct")
            self.assertEqual(self.client.get("/api/submissions/s/scan").json()["marks"], [])
            report, = self.client.get(self.url).json()["pages"][0]["results"][0]["fields"]
            self.assertEqual(report["verdict"], "correct")
            self.assertTrue(report["reviewed"])
            self.assertEqual(report["answer"], "")
            peer, = self.client.get(self.url + "&comparison=true").json()["cells"]
            self.assertEqual((peer["cell_id"], peer["correct"]), (report["cell_id"], 1))
            self.assertEqual(raw(), original)
            if i == 0:
                self.store.delete_answer_key(BOOK, 9)

    def test_legacy_partial_review_keeps_its_initial_filter_and_notes_out_of_the_device(self):
        run = example(self.ak)
        run["records"]["b"]["verdict"] = "uncertain"
        run["records"]["c"]["verdict"] = "correct"
        self.save(run)
        self.store.save_field_override(submission_id="s", field_id="b", teacher_verdict="correct",
                                       teacher_note="先前备注", reviewed_by="t")
        review = self.client.get("/api/review/exceptions").json()
        item = review["groups"][0]["items"][0]
        self.assertTrue(item["initial_review_required"])
        self.assertFalse(item["review_required"])
        self.assertEqual(item["effective_verdict"], "correct")
        self.assertIsNone(item["teacher_verdict"])
        self.assertEqual(item["prior_reviews"][0]["note"], "先前备注")
        self.assertEqual(review["teacher_burden_metrics"]["review_fields"], 0)
        scan = self.client.get("/api/submissions/s/scan").json()
        self.assertEqual(scan["source"], "teacher_review")
        self.assertNotIn("先前备注", str(scan))

    def test_stale_digit_boxes_are_not_reused_without_alignment(self):
        ak = key()
        ak["questions"][0]["fields"][1]["prompt_label"] = "（ ）×9=36"
        run = example(ak)
        for fid, record in run["records"].items():
            record.update(evidence_kind="digits", evidence_box=[.45, .55, .65, .60])
        self.save(run)
        with patch("pgj.web.ScanBoxCache.get", return_value={"focus_boxes": {"b": [50, 600, 300, 700]}}):
            photo = self.client.get("/api/submissions/s/highlight/q?field_id=b")
            self.assertEqual(photo.headers["X-Review-Scope"], "page")
            self.assertEqual(self.client.get("/api/submissions/s/scan").json()["marks"], [])
        self.locator.assert_not_called()

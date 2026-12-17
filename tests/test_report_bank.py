"""Synthetic workbook tests. No photos, live rosters, or grading calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pgj.answer_key import SCHEMA_VERSION
from pgj.report_bank import page_items, report_catalog, rule_answer
from pgj.report_data import class_report_data
from pgj.service import _sha256_json
from pgj.storage import PGJStore


BOOK = "WB-G2A-2025"


def _key(page=5, workbook=BOOK):
    return {
        "schema": SCHEMA_VERSION, "workbook_id": workbook, "page": page,
        "status": "teacher_approved", "draft_meta": {"created_at": "2026-12-01T00:00:00Z"},
        "questions": [{"question_id": "q1", "title": "算一算", "fields": [
            {"field_id": "a", "prompt_label": "8×5=", "display_template": "8×5={{slot}}"},
            {"field_id": "b", "prompt_label": "( )×9=54"},
        ]}],
        "rules": [
            {"rule_id": "r1", "kind": "integer", "field_ids": ["a"], "expected": 40,
             "basis": "教师说明", "knowledge_ids": ["KP-U02-04", "KP-U02-04", "older"],
             "competency_ids": ["COMP-01"]},
            {"rule_id": "r2", "kind": "integer", "field_ids": ["b"], "expected": 6},
        ],
    }


def _items(key):
    return page_items(key, BOOK, report_catalog("curriculum-g2a.json"), _sha256_json(key))


class TestReportBank(unittest.TestCase):
    def test_snapshot_loads_approved_workbook_even_before_first_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PGJStore(Path(tmp))
            store.create_teacher(teacher_id="t", username="test", display_name="示例", password="example")
            store.create_class(class_id="c", teacher_id="t", name="示例班")
            store.save_answer_key(_key(6))
            store.save_answer_key(_key(5))
            store.save_answer_key({**_key(7), "status": "draft"})
            store.save_answer_key(_key(5, "other"))
            key = store.get_answer_key(BOOK, 5)
            report = class_report_data(store, "c", BOOK, include_bank=True)
            self.assertEqual(report["pages"], [])
            bank = report["bank"]
            self.assertEqual([q["page"] for q in bank], [5, 5, 6, 6])
            self.assertEqual({q["workbook_id"] for q in bank}, {BOOK})
            self.assertEqual(len({q["id"] for q in bank}), len(bank))
            self.assertEqual(bank[0]["answer_key_sha256"], _sha256_json(key))
            self.assertEqual(store.get_answer_key(BOOK, 5), key)
            self.assertNotIn("draft_meta", json.dumps(bank))
            with patch("pgj.report_data.page_items", side_effect=AssertionError("unused bank read")):
                self.assertFalse(class_report_data(store, "c", BOOK, include_bank=False).get("bank"))

    def test_original_fields_tags_and_slot_templates(self):
        key = _key()
        before = _sha256_json(key)
        a, b = _items(key)
        self.assertEqual(_sha256_json(key), before)
        self.assertEqual((a["type"], a["field_ids"], a["answer"]), ("口算", ["a"], "40"))
        self.assertEqual(a["prompt"], "8×5=（　　）")
        self.assertNotIn("教师说明", json.dumps(a, ensure_ascii=False))
        self.assertEqual(a["knowledge_ids"], ["KP-U02-04", "older"])
        self.assertEqual(a["knowledge"], ["2～6的乘法口诀及1的乘法", "older"])
        self.assertEqual(a["competencies"], ["数感"])
        self.assertEqual(b["prompt"], "（　　）×9=54")
        self.assertEqual((b["type"], b["knowledge"]), ("等式填空", []))
        self.assertTrue(a["printable"] and b["printable"])
        self.assertEqual(a["reason"], "")
        self.assertEqual(_items(key), [a, b])
        key["rules"][0]["expected"] = 41
        self.assertNotEqual(a["id"], _items(key)[0]["id"])

    def test_answer_formats(self):
        for rule, expected in [
            ({"kind": "integer", "expected": 0}, "0"),
            ({"kind": "integer", "expected_min": 3, "expected_max": 5, "unit": "米"}, "3-5米"),
            ({"kind": "choice", "accepted": ["√", "✓", "√"]}, "√ / ✓"),
            ({"kind": "choice", "accepted": []}, "留空"),
            ({"kind": "open_question", "basis": " 允许两种解法 "}, "允许两种解法"),
            ({"kind": "skip", "basis": "略"}, ""),
        ]:
            with self.subTest(rule=rule):
                self.assertEqual(rule_answer(rule), expected)

    def test_more_independent_forms(self):
        key = _key()
        a, b = key["questions"][0]["fields"]
        a["display_template"] = "3千米＝（{{slot}}）米"
        key["rules"][0]["expected"] = 3000
        b["prompt_label"] = "6×8○50"
        key["rules"][1] = {"field_ids": ["b"], "kind": "choice", "accepted": ["＜"]}
        a, b = _items(key)
        self.assertEqual((a["type"], b["type"]), ("单位换算", "比大小"))
        self.assertTrue(a["printable"] and b["printable"])
        self.assertIn("＞", b["stem"])

    def test_text_choices_require_a_sufficient_prompt(self):
        for title, prompt, answer, form, printable in [
            ("把口诀补充完整", "三四（ ）", "十二", "口诀", True),
            ("判断对错", "2×3=6（ ）", "√", "判断", True),
            ("填适当的单位", "课桌高约75（ ）", "厘米", "单位填空", True),
            ("选一选", "2×4的结果是（ ）。①7 ②8 ③9", "②", "选择", True),
            ("选一选", "2×4的结果是（ ）。①7 ②8 ③9", "④", "选择", False),
            ("选一选", "2×4的结果是（ ）。", "②", "选择", False),
            ("填适当的单位", "长约（ ）", "米", "单位填空", False),
            ("判断对错", "第三个（ ）", "√", "判断", False),
        ]:
            with self.subTest(title=title, prompt=prompt):
                key = _key()
                key["questions"][0].update(title=title, fields=[{"field_id": "a", "prompt_label": prompt}])
                key["rules"] = [{"field_ids": ["a"], "kind": "choice", "accepted": [answer]}]
                item, = _items(key)
                self.assertEqual((item["type"], item["printable"]), (form, printable))
                self.assertIn(title, item["stem"])

    def test_reflow_does_not_change_operands_or_confuse_numbering(self):
        key = _key()
        a, b = key["questions"][0]["fields"]
        a["display_template"] = "1.5＋2={{slot}}"
        b["prompt_label"] = "（2）6×8="
        b["display_template"] = "{{slot}}"
        decimal, numbered = _items(key)
        self.assertEqual(decimal["prompt"], "1.5＋2=（　　）")
        self.assertFalse(decimal["printable"])
        self.assertEqual(numbered["prompt"], "6×8=（　　）")
        self.assertTrue(numbered["printable"])

    def test_question_order_comes_from_fields_not_rule_order(self):
        key = _key()
        key["rules"].reverse()
        self.assertEqual([q["field_ids"] for q in _items(key)], [["a"], ["b"]])
        key["questions"].append({"question_id": "ambiguous", "fields": [{"field_id": "a"}]})
        self.assertEqual([q["field_ids"] for q in _items(key)], [["b"]])

    def test_joint_rule_is_one_entry_and_never_split_for_print(self):
        key = _key()
        key["rules"] = [{"kind": "open_question", "requires_solution": False, "field_ids": ["a", "b"],
                         "basis": "联动核对两处"}]
        item, = _items(key)
        self.assertEqual(item["field_ids"], ["a", "b"])
        self.assertIn("8×5", item["prompt"])
        self.assertIn("×9=54", item["prompt"])
        self.assertFalse(item["printable"])
        self.assertIn("多空", item["reason"])

    def test_keep_context_dependent_fields_out_of_papers(self):
        for updates in (
            {"title": "读下表，再算一算"}, {"figure_box": [1, 2, 3, 4]},
            {"figure_url": "https://example.invalid/figure.jpg"}, {"stem": "答案为40"},
        ):
            with self.subTest(updates=updates):
                key = _key()
                key["questions"][0].update(updates)
                item = _items(key)[0]
                self.assertFalse(item["printable"])
                self.assertTrue(item["reason"])
                self.assertFalse(item["figure_url"])
        key = _key()
        key["questions"][0]["figure_sha256"] = "a" * 64
        item = _items(key)[0]
        self.assertEqual(item["figure_url"], "/api/answer-keys/figures/" + "a" * 64 + ".jpg")
        self.assertFalse(item["printable"])

    def test_open_prompt_requires_full_context(self):
        key = _key()
        question = key["questions"][0]
        question.update(title="解决问题", fields=[{"field_id": "a", "question_text": "一共多少本？"}])
        key["rules"] = [{"kind": "open_question", "field_ids": ["a"], "basis": "共12本。"}]
        self.assertFalse(_items(key)[0]["printable"])
        question["stem"] = "有3个书架，每个有4本书。"
        item, = _items(key)
        self.assertEqual(item["type"], "应用题")
        self.assertTrue(item["printable"])
        self.assertEqual(item["prompt"], "一共多少本？")
        self.assertEqual(item["stem"], question["stem"])
        question["fields"][0]["question_text"] = question["stem"] + "一共多少本？"
        self.assertFalse(_items(key)[0]["stem"])
        question["title"] = "2. " + question.pop("stem")
        question["fields"][0]["question_text"] = "一共多少本？"
        heading, = _items(key)
        self.assertEqual(heading["stem"], "有3个书架，每个有4本书。")
        self.assertTrue(heading["printable"])

    def test_skip_and_conflicting_rules_are_never_misattributed(self):
        key = _key()
        key["rules"][1]["kind"] = "skip"
        self.assertEqual([q["field_ids"] for q in _items(key)], [["a"]])
        key["rules"].append({**key["rules"][0], "rule_id": "duplicate"})
        self.assertEqual(_items(key), [])

    def test_catalog_version_precedes_book_and_paths_are_not_loaded(self):
        other = report_catalog("curriculum-g3.json", "g2a-draft-1")
        self.assertEqual(other.version, "g2a-draft-1")
        self.assertFalse(report_catalog("../curriculum/curriculum-g2a.json").knowledge)

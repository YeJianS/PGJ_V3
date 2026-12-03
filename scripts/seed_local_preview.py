"""Seed a local isolated preview database (data/preview/) with the 22 holdout runs and 5 answer keys."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pgj.answer_key import SCHEMA_VERSION
from pgj.storage import PGJStore

PREVIEW_DIR = Path("data/preview")
HOLDOUT_RUNS = Path("data/runs/phase1-holdout-v1")
HOLDOUT_PHOTOS = Path("data/holdout/photos")
ANSWER_KEYS = Path("data/benchmark/answer_keys")


def main() -> None:
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    store = PGJStore(PREVIEW_DIR)

    store.create_teacher(
        teacher_id="preview-teacher",
        username="teacher",
        display_name="预览教师",
        password="preview123",
        is_admin=True,
    )
    store.create_class(class_id="class-205", teacher_id="preview-teacher", name="205班（封存组22张预览）")

    # Seed 5 approved answer keys (strip rel_box and attach U05 curriculum tags for preview dashboard)
    for page in (45, 46, 48, 49, 50):
        raw = json.loads((ANSWER_KEYS / f"P{page}.json").read_text(encoding="utf-8"))
        v3_rules = []
        for r in raw["rules"]:
            rc = dict(r)
            kind = rc.get("kind", "integer")
            basis = str(rc.get("basis", ""))
            if not rc.get("knowledge_ids"):
                if kind == "choice" or "口诀" in basis:
                    rc["knowledge_ids"] = ["KP-U05-01"]
                    rc["competency_ids"] = ["COMP-04"]
                elif kind == "open_question" and rc.get("requires_solution", True):
                    rc["knowledge_ids"] = ["KP-U05-04"]
                    rc["competency_ids"] = ["COMP-09", "COMP-10"]
                elif kind == "open_question":
                    rc["knowledge_ids"] = ["KP-U05-03"]
                    rc["competency_ids"] = ["COMP-04", "COMP-07"]
                else:
                    rc["knowledge_ids"] = ["KP-U05-02"]
                    rc["competency_ids"] = ["COMP-04"]
            v3_rules.append(rc)

        v3_questions = []
        rule_by_fid = {fid: r for r in v3_rules for fid in r["field_ids"]}
        for q in raw["questions"]:
            v3_fields = []
            for f in q["fields"]:
                fid = f["field_id"]
                r = rule_by_fid.get(fid, {})
                v3_fields.append(
                    {
                        "field_id": fid,
                        "prompt_label": str(r.get("basis", ""))[:44],
                        "slot_kind": r.get("kind", "integer"),
                    }
                )
            v3_questions.append(
                {
                    "question_id": q["question_id"],
                    "title": f"第 {page} 页 · {q['question_id']}",
                    "fields": v3_fields,
                }
            )
        ak = {
            "schema": SCHEMA_VERSION,
            "workbook_id": "WB-G2A-2025",
            "page": page,
            "status": "teacher_approved",
            "questions": v3_questions,
            "rules": v3_rules,
        }
        store.save_answer_key(ak, approved_by="teacher")

    # Seed 22 holdout submissions + photos
    count = 0
    for run_file in sorted(HOLDOUT_RUNS.glob("HO-*.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        sha = run["frozen_inputs"]["photo_sha256"]
        src_photo = HOLDOUT_PHOTOS / f"{sha}.jpg"
        if src_photo.is_file():
            store.store_photo_bytes(src_photo.read_bytes())
        store.save_submission(
            submission_id=run["submission_id"],
            teacher_id="preview-teacher",
            class_id="class-205",
            student_id=run["submission_id"],
            run=run,
        )
        count += 1

    print(f"Seeded local preview in {PREVIEW_DIR}: {count} holdout submissions, 5 answer keys.")
    print("Login credentials for local preview only: username=teacher, password=preview123")


if __name__ == "__main__":
    main()

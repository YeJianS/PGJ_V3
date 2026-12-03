"""Seed a local isolated preview database (data/preview/) with 22 holdout runs, mock student names, and clean V3 answer keys."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from pgj.answer_key import SCHEMA_VERSION
from pgj.storage import PGJStore

PREVIEW_DIR = Path("data/preview")
HOLDOUT_RUNS = Path("data/runs/phase1-holdout-v1")
HOLDOUT_PHOTOS = Path("data/holdout/photos")
ANSWER_KEYS = Path("data/benchmark/answer_keys")
OLD_V2 = Path("D:/Ai_projects/CAT_pgj_v2/data/v2")

# Known read-only blank template images for P45-P50 (for visual side-by-side answer review)
BLANK_TEMPLATE_SHAS = {
    45: "4b407227892483643ff1c1dc5286260dead5d540b378f4a1d6858af2325529ed",
    46: "b6bce7d3e985bcec88d7244c6621c70ae9022d6b826e9b7a41fc37cdac799a0a",
    48: "5decf4bccc29e7ef2af328154d2d1cd9dbd68eb53626f29d5cb82b316030ddf1",
    49: "8e8985f92cd0c99db4f3e7f5caadf9788328c54d2ef011158f57d5b118c9ac82",
    50: "285f820d4dad7213ac1f6e713251cd9ee4eb9e6fe7e4c2313871005b05c9a6cd",
}

# Synthetic preview roster names (for UI preview only; never real student names)
MOCK_STUDENTS = [
    ("01", "王子轩"), ("02", "李雨桐"), ("03", "张浩宇"), ("04", "刘欣怡"),
    ("05", "陈思远"), ("06", "杨梓涵"), ("07", "黄明轩"), ("08", "赵诗涵"),
    ("09", "周俊熙"), ("10", "吴语嫣"), ("11", "徐子墨"), ("12", "孙梦琪"),
    ("13", "胡宇航"), ("14", "朱若溪"), ("15", "高一诺"), ("16", "林泽宇"),
    ("17", "何婉清"), ("18", "郭嘉豪"), ("19", "马可馨"), ("20", "罗子涵"),
    ("21", "梁书瑶"), ("22", "宋承泽"),
]

_INTERNAL_ID_RE = re.compile(r"\b[sq]\d+[_-]\d+(?:[_-]\d+)?\b", flags=re.IGNORECASE)


def _clean_teacher_text(text: str) -> str:
    """Remove internal field IDs like s48_3_5 from human-facing prompt/basis."""
    t = _INTERNAL_ID_RE.sub("", text)
    t = t.replace("本行的除数与商", "除数与商").replace("的除数与商", "除数与商")
    return re.sub(r"\s+", " ", t).strip()


def _friendly_prompt_label(rule: dict) -> str:
    basis = _clean_teacher_text(str(rule.get("basis", "")))
    if "乘积须等于已印刷的总数" in basis:
        m = re.search(r"总数(\d+)", basis)
        total = m.group(1) if m else "总数"
        return f"{total} ÷ □ = □（答案不唯一）"
    # Keep short readable arithmetic prompt
    return basis[:36]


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
    store.create_class(class_id="class-205", teacher_id="preview-teacher", name="205班")
    for seat_no, name in MOCK_STUDENTS:
        store.add_student(student_id=f"stu-{seat_no}", class_id="class-205", seat_no=seat_no, name=name)

    # Seed 5 approved answer keys with clean natural-Chinese titles & U05 curriculum tags
    for page in (45, 46, 48, 49, 50):
        raw = json.loads((ANSWER_KEYS / f"P{page}.json").read_text(encoding="utf-8"))
        v3_rules = []
        for r in raw["rules"]:
            rc = dict(r)
            rc["basis"] = _clean_teacher_text(str(rc.get("basis", "")))
            kind = rc.get("kind", "integer")
            basis = rc["basis"]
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
        for q_idx, q in enumerate(raw["questions"], start=1):
            v3_fields = []
            kinds_in_q = set()
            for f in q["fields"]:
                fid = f["field_id"]
                r = rule_by_fid.get(fid, {})
                kinds_in_q.add(r.get("kind", "integer"))
                v3_fields.append(
                    {
                        "field_id": fid,
                        "prompt_label": _friendly_prompt_label(r),
                        "slot_kind": r.get("kind", "integer"),
                    }
                )
            if kinds_in_q == {"choice"}:
                q_title = f"第 {q_idx} 题（口诀填空）"
            elif kinds_in_q == {"integer"}:
                q_title = f"第 {q_idx} 题（算一算，填一填）"
            elif "open_question" in kinds_in_q and len(v3_fields) >= 6:
                q_title = f"第 {q_idx} 题（开放算式填空）"
            else:
                q_title = f"第 {q_idx} 题（解决问题）"
            v3_questions.append(
                {
                    "question_id": q["question_id"],
                    "title": q_title,
                    "fields": v3_fields,
                }
            )
        blank_sha = BLANK_TEMPLATE_SHAS.get(page)
        stored_blank_sha = None
        if blank_sha:
            found = next((p for p in OLD_V2.rglob(blank_sha) if p.is_file()), None)
            if found:
                stored_blank_sha, _ = store.store_photo_bytes(found.read_bytes())

        ak = {
            "schema": SCHEMA_VERSION,
            "workbook_id": "WB-G2A-2025",
            "page": page,
            "status": "teacher_approved",
            "blank_photo_sha256": stored_blank_sha,
            "questions": v3_questions,
            "rules": v3_rules,
        }
        store.save_answer_key(ak, approved_by="teacher")

    # Seed 22 holdout submissions mapped to mock students 01..22
    count = 0
    for idx, run_file in enumerate(sorted(HOLDOUT_RUNS.glob("HO-*.json"))):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        sha = run["frozen_inputs"]["photo_sha256"]
        src_photo = HOLDOUT_PHOTOS / f"{sha}.jpg"
        if src_photo.is_file():
            store.store_photo_bytes(src_photo.read_bytes())
        seat_no = MOCK_STUDENTS[idx % len(MOCK_STUDENTS)][0]
        store.save_submission(
            submission_id=run["submission_id"],
            teacher_id="preview-teacher",
            class_id="class-205",
            student_id=f"stu-{seat_no}",
            run=run,
        )
        count += 1

    print(f"Seeded local preview in {PREVIEW_DIR}: {count} submissions (students 01..22), 5 answer keys.")
    print("Login credentials for local preview only: username=teacher, password=preview123")


if __name__ == "__main__":
    main()

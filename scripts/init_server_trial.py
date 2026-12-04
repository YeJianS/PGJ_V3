"""Initialize isolated local trial runtime (data/trial-runtime/) from data/server-trial/
and draft answer keys for P54 & P55 using drafter-v2 (status='draft', awaiting teacher approval)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pgj.answer_key import CurriculumCatalog
from pgj.drafter import draft_answer_key_from_blank_page, materialize_question_figures
from pgj.storage import PGJStore
from pgj.vlm import VLMClient

TRIAL_SRC = Path("data/server-trial")
TRIAL_RUNTIME = Path("data/trial-runtime")


def main() -> None:
    manifest = json.loads((TRIAL_SRC / "manifest.json").read_text(encoding="utf-8"))
    if TRIAL_RUNTIME.exists():
        shutil.rmtree(TRIAL_RUNTIME)
    store = PGJStore(TRIAL_RUNTIME)

    store.create_teacher(
        teacher_id="trial-teacher",
        username="teacher",
        display_name="206班教师（本地试批）",
        password="preview123",
        is_admin=True,
    )
    class_id = manifest["class_id"]
    store.create_class(
        class_id=class_id,
        teacher_id="trial-teacher",
        name=f"{manifest['class_name']}班",
        workbook_id="WB-G2A-2025",
    )
    for stu in manifest["students"]:
        store.add_student(
            student_id=stu["id"],
            class_id=class_id,
            seat_no=str(stu["number"]),
            name=str(stu["name"]),
        )

    client = VLMClient.for_drafter()
    cat = CurriculumCatalog.load("curriculum-g2a.json")
    total_cost = 0.0

    for pg_str in sorted(manifest["pages"].keys(), key=int):
        pg = int(pg_str)
        blank = manifest["pages"][pg_str].get("blank")
        if not blank:
            print(f"[SKIP] P{pg}: no blank image")
            continue
        blank_src = TRIAL_SRC / blank["path"]
        blank_sha, saved_blank_path = store.store_photo_bytes(blank_src.read_bytes())

        print(f"Drafting P{pg} from blank page ({blank_src.name}) ...")
        ak, errs = draft_answer_key_from_blank_page(
            client,
            saved_blank_path,
            page=pg,
            workbook_id="WB-G2A-2025",
            catalog=cat,
        )
        ak["blank_photo_sha256"] = blank_sha
        fig_cnt = materialize_question_figures(saved_blank_path, ak, store)
        ak["status"] = "draft"  # Never auto-approve
        store.save_answer_key(ak, approved_by=None)

        usage = ak.get("draft_meta", {}).get("usage", {})
        cost = float(usage.get("estimated_cost_cny", 0.0))
        total_cost += cost
        print(
            f"  P{pg} drafted: questions={len(ak['questions'])}, rules={len(ak['rules'])}, "
            f"figures={fig_cnt}, validation_errors={len(errs)}, cost=¥{cost:.4f}, latency={usage.get('latency_ms', 0)}ms"
        )
        if errs:
            print("  validation_errors:", errs)

    print(f"\nInitialized {TRIAL_RUNTIME} with class {manifest['class_name']} ({len(manifest['students'])} students).")
    print(f"Total drafting cost: ¥{total_cost:.4f}")


if __name__ == "__main__":
    main()

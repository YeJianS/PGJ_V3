"""Run real-class batch grading on data/trial-runtime/ for a teacher-approved page from data/server-trial/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pgj.service import build_exception_list, grade_submission
from pgj.storage import PGJStore
from pgj.vlm import VLMClient

TRIAL_SRC = Path("data/server-trial")
TRIAL_RUNTIME = Path("data/trial-runtime")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch grade a server-trial page in data/trial-runtime/.")
    parser.add_argument("--page", type=int, required=True, help="Page number to grade (e.g. 54 or 55)")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of submissions (0=all)")
    args = parser.parse_args()

    manifest = json.loads((TRIAL_SRC / "manifest.json").read_text(encoding="utf-8"))
    pg_key = str(args.page)
    if pg_key not in manifest["pages"]:
        raise SystemExit(f"Page {args.page} not found in {TRIAL_SRC / 'manifest.json'}")

    store = PGJStore(TRIAL_RUNTIME)
    ak = store.get_answer_key("WB-G2A-2025", args.page)
    if not ak:
        raise SystemExit(f"Answer key for P{args.page} not found in {TRIAL_RUNTIME}")
    if ak.get("status") != "teacher_approved":
        raise SystemExit(
            f"Answer key for P{args.page} is status={ak.get('status')!r}; "
            "teacher must review and approve it in UI before batch grading."
        )

    client = VLMClient()
    class_id = manifest["class_id"]
    items = manifest["pages"][pg_key]["items"]
    if args.limit > 0:
        items = items[: args.limit]

    existing = {
        s["id"]
        for s in store.list_submissions_for_teacher("trial-teacher", class_id=class_id, page=args.page)
    }

    total_cost = 0.0
    total_ms = 0
    newly_graded = 0
    for idx, it in enumerate(items, start=1):
        sub_id = f"TRIAL-206-P{args.page}-{it['sha256'][:8]}"
        if sub_id in existing:
            print(f"[{idx}/{len(items)}] SKIP existing {sub_id}")
            continue
        photo_src = TRIAL_SRC / it["path"]
        _, saved_photo = store.store_photo_bytes(photo_src.read_bytes())
        run = grade_submission(
            client,
            submission_id=sub_id,
            image_path=saved_photo,
            answer_key=ak,
        )
        store.save_submission(
            submission_id=sub_id,
            teacher_id="trial-teacher",
            class_id=class_id,
            student_id=it["student_id"],
            run=run,
        )
        cost = float(run["totals"]["estimated_cost_cny"])
        ms = int(run["totals"]["latency_ms"])
        total_cost += cost
        total_ms += ms
        newly_graded += 1
        recs = run["records"].values()
        inc = sum(1 for r in recs if r["verdict"] == "incorrect")
        unc = sum(1 for r in recs if r["verdict"] == "uncertain")
        print(
            f"[{idx}/{len(items)}] {sub_id} -> incorrect={inc}, uncertain={unc}, "
            f"cost=¥{cost:.4f}, latency={ms}ms"
        )

    all_subs = store.list_submissions_for_teacher("trial-teacher", class_id=class_id, page=args.page)
    exc = build_exception_list([s["run"] for s in all_subs])
    m = exc["teacher_burden_metrics"]
    print("\n=== Batch Trial Summary ===")
    print(f"Page: P{args.page} | Total submissions: {m['total_submissions']} (newly graded: {newly_graded})")
    print(f"Clean (zero-review): {m['clean_submissions']}/{m['total_submissions']}")
    print(f"Incorrect fields: {m['total_incorrect_fields']} | Uncertain fields: {m['total_uncertain_fields']}")
    print(f"Avg exception fields/submission: {m['avg_exception_fields_per_submission']}")
    print(f"Newly graded cost: ¥{total_cost:.4f} | Avg latency: {total_ms // max(1, newly_graded)}ms")


if __name__ == "__main__":
    main()

"""CLI to draft a coordinate-free AnswerKey from a blank workbook page image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pgj.answer_key import CurriculumCatalog, render_teacher_review_markdown
from pgj.drafter import draft_answer_key_from_blank_page
from pgj.vlm import VLMClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft AnswerKey from a blank workbook page.")
    parser.add_argument("--image", required=True, type=Path, help="Path to blank workbook page image")
    parser.add_argument("--page", required=True, type=int, help="Printed page number")
    parser.add_argument("--workbook-id", default="WB-G2A-2025", help="Workbook identifier")
    parser.add_argument("--curriculum", default="curriculum-g2a.json", help="Curriculum seed file name")
    parser.add_argument("--out-dir", default=Path("data/drafts"), type=Path, help="Output directory")
    parser.add_argument("--model", default=None, help="Optional VLM model override")
    args = parser.parse_args()

    catalog = CurriculumCatalog.load(args.curriculum)
    client = VLMClient(model=args.model)
    ak, errors = draft_answer_key_from_blank_page(
        client,
        args.image,
        page=args.page,
        workbook_id=args.workbook_id,
        catalog=catalog,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"P{args.page}_draft.json"
    md_path = args.out_dir / f"P{args.page}_review.md"
    json_path.write_text(json.dumps(ak, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_teacher_review_markdown(ak, catalog=catalog), encoding="utf-8")

    usage = ak["draft_meta"]["usage"]
    n_q = len(ak["questions"])
    n_f = sum(len(q["fields"]) for q in ak["questions"])
    n_r = len(ak["rules"])
    print(f"Drafted P{args.page}: {n_q} questions, {n_f} fields, {n_r} rules, validation_errors={len(errors)}")
    if errors:
        for e in errors:
            print("  ERROR:", e)
    print(
        f"Cost: ¥{usage['estimated_cost_cny']:.4f}, Latency: {usage['latency_ms']/1000:.1f}s "
        f"(tokens: {usage['prompt_tokens']} in / {usage['completion_tokens']} out)"
    )
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()

"""Extract Phase 0 answer keys from OLD job.json and inspect baselines & regression samples."""

from __future__ import annotations

import json
from pathlib import Path

OLD = Path("D:/Ai_projects/CAT_pgj_v2/data/v2")
BM = Path("data/benchmark")


def main() -> None:
    dev = json.loads((BM / "development-reviewed-02.json").read_text(encoding="utf-8"))

    print("=== Old Pipeline Baselines ===")
    for bname in ("baseline.json", "reviewed-stage4.json", "reviewed-cross-page-v6.json"):
        b = json.loads((BM / "baselines" / bname).read_text(encoding="utf-8"))
        ov = b["overall"]
        dr = ov["decision_rate"]
        er = ov["confirmed_error_rate"]
        print(
            f"{bname}: decision={dr['numerator']}/{dr['denominator']} ({dr['fraction']:.1%}), "
            f"error={er['numerator']}/{er['denominator']} ({er['fraction']:.2%}), "
            f"wrong_verdict={ov['wrong_verdicts']}, wrong_literal={ov['wrong_literals']}, "
            f"guards_failed={b['guards_failed']}/{b['guards_checked']}"
        )

    # Extract 5 page answer keys
    ak_dir = BM / "answer_keys"
    ak_dir.mkdir(exist_ok=True)
    seen: set[int] = set()
    for case in dev["cases"]:
        page = case["page"]
        if page in seen:
            continue
        seen.add(page)
        job_path = (OLD / case["question"]["path"]).parent / "job.json"
        job = json.loads(job_path.read_text(encoding="utf-8"))
        rubric = job["artifacts"]["rubric"]
        tmpl = job["artifacts"]["template"]
        img_meta = tmpl["image"]
        img_w, img_h = img_meta["width_px"], img_meta["height_px"]

        questions = []
        for q in tmpl["questions"]:
            qb = q["question_box"]
            fields_meta = []
            for f in q["fields"]:
                fb = f["box"]
                fields_meta.append(
                    {
                        "field_id": f["field_id"],
                        "rel_box": [
                            round(fb[0] / img_w, 4),
                            round(fb[1] / img_h, 4),
                            round(fb[2] / img_w, 4),
                            round(fb[3] / img_h, 4),
                        ],
                    }
                )
            questions.append(
                {
                    "question_id": q["question_id"],
                    "rel_box": [
                        round(qb[0] / img_w, 4),
                        round(qb[1] / img_h, 4),
                        round(qb[2] / img_w, 4),
                        round(qb[3] / img_h, 4),
                    ],
                    "fields": fields_meta,
                }
            )
        ak = {
            "page": page,
            "template_sha256": rubric.get("template_sha256"),
            "template_revision": rubric.get("template_revision"),
            "questions": questions,
            "rules": rubric["rules"],
        }
        (ak_dir / f"P{page}.json").write_text(json.dumps(ak, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nExtracted 5 answer_keys to data/benchmark/answer_keys/")

    print("\n=== Gold incorrect or guarded fields ===")
    for case in dev["cases"]:
        gpath = (
            case["gold"]["path"]
            .replace("benchmark-20261124/gold/", "gold-draft/")
            .replace("benchmark-20261124/gold-reviewed/", "gold-reviewed/")
        )
        gold = json.loads((BM / gpath).read_text(encoding="utf-8"))
        guards = case.get("guards", {})
        for fid, fdata in gold["fields"].items():
            if fdata.get("verdict") == "incorrect" or fid in guards:
                print(
                    f"{case['label']} (P{case['page']}) {fid}: "
                    f"literal={fdata.get('literal')!r}, status={fdata.get('status')}, "
                    f"verdict={fdata.get('verdict')}, guard={guards.get(fid)}"
                )


if __name__ == "__main__":
    main()

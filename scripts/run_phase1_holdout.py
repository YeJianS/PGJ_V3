"""Phase 1 independent holdout acceptance runner (frozen service, zero tuning)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pgj.time_utils import beijing_today_iso
from pathlib import Path
from typing import Any

from pgj.service import build_exception_list, grade_submission
from pgj.vlm import VLMClient

OLD_V2 = Path("D:/Ai_projects/CAT_pgj_v2/data/v2")
HOLDOUT_DIR = Path("data/holdout")
BM_DIR = Path("data/benchmark")
RUN_DIR = Path("data/runs/phase1-holdout-v1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def migrate_holdout() -> dict[str, Any]:
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    photos_dir = HOLDOUT_DIR / "photos"
    photos_dir.mkdir(exist_ok=True)

    src_meta = OLD_V2 / "benchmark-20261124/holdout-metadata.json"
    dst_meta = HOLDOUT_DIR / "holdout-metadata.json"
    shutil.copy2(src_meta, dst_meta)
    meta = json.loads(dst_meta.read_text(encoding="utf-8"))

    dev = json.loads((BM_DIR / "development-reviewed-02.json").read_text(encoding="utf-8"))
    dev_shas = {c["photo_sha256"] for c in dev["cases"]}

    copied = 0
    for c in meta["cases"]:
        sha = c["photo_sha256"]
        if sha in dev_shas:
            raise RuntimeError(f"Holdout overlap with development set: {sha}")
        dst = photos_dir / f"{sha}.jpg"
        if not dst.is_file():
            found = next((p for p in OLD_V2.rglob(sha) if p.is_file()), None)
            if not found:
                raise RuntimeError(f"Missing holdout photo in OLD/data/v2: {sha}")
            shutil.copy2(found, dst)
        actual = sha256_file(dst)
        if actual != sha:
            raise RuntimeError(f"Holdout photo SHA mismatch: {actual} != {sha}")
        copied += 1

    # Append holdout registration to data/MANIFEST.md if not yet registered
    manifest_md = Path("data/MANIFEST.md")
    existing = manifest_md.read_text(encoding="utf-8") if manifest_md.is_file() else ""
    if "data/holdout/holdout-metadata.json" not in existing:
        today = beijing_today_iso()
        extra = [
            "",
            "## 阶段 1 封存验收组登记",
            "",
            "| 日期 | 来源路径 | 目标路径 | 文件数 | 用途 | 摘要／备注 |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| {today} | `OLD/data/v2/benchmark-20261124/holdout-metadata.json` | `data/holdout/holdout-metadata.json` | 1 | 阶段 1 封存验收组清单 | sha256: `{sha256_file(dst_meta)[:16]}...` |",
            f"| {today} | `OLD/data/v2/*/assets/<sha256>` | `data/holdout/photos/<sha256>.jpg` | {copied} | 阶段 1 封存验收组照片（22 张） | 全部通过内容 SHA-256 核验，与开发组零重叠 |",
            "",
        ]
        manifest_md.write_text(existing.rstrip() + "\n" + "\n".join(extra), encoding="utf-8")

    print(f"Holdout ready: {copied}/{len(meta['cases'])} photos verified, 0 overlap with dev set.")
    return meta


def main() -> None:
    meta = migrate_holdout()
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    answer_keys = {
        p: json.loads((BM_DIR / "answer_keys" / f"P{p}.json").read_text(encoding="utf-8"))
        for p in (45, 46, 48, 49, 50)
    }

    client = VLMClient()
    runs: list[dict[str, Any]] = []

    cases = meta["cases"]
    for idx, c in enumerate(cases, start=1):
        sha = c["photo_sha256"]
        page = c["page"]
        sub_id = c.get("label") or f"HO-{idx:02d}-P{page}-{sha[:8]}"
        cache_file = RUN_DIR / f"{sub_id}.json"

        if cache_file.is_file():
            run = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            run = grade_submission(
                client,
                submission_id=sub_id,
                image_path=HOLDOUT_DIR / "photos" / f"{sha}.jpg",
                answer_key=answer_keys[page],
                enable_local_reread=False,
                enable_thinking=False,
            )
            cache_file.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")

        runs.append(run)
        recs = run["records"].values()
        n_wr = sum(1 for r in recs if r["status"] != "blank")
        n_dec = sum(1 for r in recs if r["status"] != "blank" and r["verdict"] != "uncertain")
        n_inc = sum(1 for r in recs if r["verdict"] == "incorrect")
        n_unc = sum(1 for r in recs if r["status"] != "blank" and r["verdict"] == "uncertain")
        cost = run["totals"]["estimated_cost_cny"]
        lat = run["totals"]["latency_ms"] / 1000.0
        print(
            f"[{idx:02d}/{len(cases):02d}] {sub_id} (P{page}): "
            f"dec={n_dec}/{n_wr}, incorrect={n_inc}, uncertain={n_unc}, cost=¥{cost:.4f}, lat={lat:.1f}s",
            flush=True,
        )

    exc = build_exception_list(runs)
    (RUN_DIR / "exception_list.json").write_text(
        json.dumps(exc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    m = exc["teacher_burden_metrics"]
    total_non_blank = m["total_fields"] - m["total_blank_fields"]
    decided = total_non_blank - m["total_uncertain_fields"]
    print("\n=== PHASE 1 HOLDOUT SUMMARY (22 frozen photos, zero tuning) ===")
    print(f"Decision rate (decided / non-blank): {decided}/{total_non_blank} ({decided/max(total_non_blank,1):.1%})")
    print(f"Clean submissions: {m['clean_submissions']}/{m['total_submissions']} ({m['clean_submissions']/max(m['total_submissions'],1):.1%})")
    print(f"Exceptions: uncertain={m['total_uncertain_fields']}, incorrect={m['total_incorrect_fields']}, avg/submission={m['avg_exception_fields_per_submission']}")
    print(f"Est. 40-student class review time: {m['estimated_class_40_review_minutes']} min")
    print(f"Cost: ¥{m['total_cost_cny']:.4f} total (¥{m['avg_cost_per_page_cny']:.4f}/page), Avg latency: {m['avg_latency_per_page_s']}s/page")

    print("\n=== Exception items for visual audit ===")
    for sub in exc["needs_review"]:
        for item in sub["uncertain_fields"]:
            print(f"  [UNCERTAIN] {sub['submission_id']} (P{sub['page']}) {item['field_id']}: literal={item['literal']!r} ({item['reason']})")
        for item in sub["incorrect_fields"]:
            print(f"  [INCORRECT] {sub['submission_id']} (P{sub['page']}) {item['field_id']}: literal={item['literal']!r} ({item['reason']})")


if __name__ == "__main__":
    main()

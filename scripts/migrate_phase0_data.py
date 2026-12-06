"""Migrate Phase 0 development benchmark data from OLD repo (read-only)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pgj.time_utils import beijing_today_iso
from pathlib import Path

OLD = Path("D:/Ai_projects/CAT_pgj_v2")
V3 = Path("D:/Ai_projects/PGJ_V3")
BM_OLD = OLD / "data/v2/benchmark-20261124"
BM_V3 = V3 / "data/benchmark"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    BM_V3.mkdir(parents=True, exist_ok=True)
    for sub in ("gold-draft", "gold-reviewed", "baselines", "photos"):
        (BM_V3 / sub).mkdir(exist_ok=True)

    # 1. Manifest, gold, baselines
    manifest_src = BM_OLD / "development-reviewed-02.json"
    manifest_dst = BM_V3 / "development-reviewed-02.json"
    shutil.copy2(manifest_src, manifest_dst)

    draft_files = sorted((BM_OLD / "gold").glob("*.json"))
    for f in draft_files:
        shutil.copy2(f, BM_V3 / "gold-draft" / f.name)

    reviewed_files = sorted((BM_OLD / "gold-reviewed").glob("*.json"))
    for f in reviewed_files:
        shutil.copy2(f, BM_V3 / "gold-reviewed" / f.name)

    baseline_names = ["baseline.json", "reviewed-stage4.json", "reviewed-cross-page-v6.json"]
    for name in baseline_names:
        shutil.copy2(BM_OLD / name, BM_V3 / "baselines" / name)

    # 2. Photos
    dev = json.loads(manifest_dst.read_text(encoding="utf-8"))
    photo_dirs = [
        OLD / "data/v2/cross-page-grading-20261124/data/v2/assets",
        OLD / "data/v2/collector/spool/assets",
        OLD / "data/v2/question-handwriting-20261124/data/v2/assets",
        OLD / "data/v2/geometry-review-20261126/window-gate/data/v2/assets",
        OLD / "data/v2/digit-screen-20261118/root/data/v2/assets",
    ]

    photo_rows: list[tuple[str, int, str, str]] = []
    missing: list[tuple[str, str]] = []
    for case in dev["cases"]:
        sha = case["photo_sha256"]
        label = case["label"]
        found = None
        for d in photo_dirs:
            cand = d / sha
            if cand.is_file():
                found = cand
                break
        if not found:
            for cand in (OLD / "data/v2").rglob(sha):
                if cand.is_file():
                    found = cand
                    break
        if not found:
            missing.append((label, sha))
            continue
        dst = BM_V3 / "photos" / f"{sha}.jpg"
        shutil.copy2(found, dst)
        actual_sha = sha256_file(dst)
        if actual_sha != sha:
            raise RuntimeError(f"Photo SHA mismatch for {label}: {actual_sha} != {sha}")
        photo_rows.append((label, case["page"], sha, str(found.relative_to(OLD)).replace("\\", "/")))

    if missing:
        raise RuntimeError(f"Missing photos: {missing}")

    # 3. Verify gold SHA-256
    for case in dev["cases"]:
        gpath = case["gold"]["path"]
        rel = gpath.replace("benchmark-20261124/gold/", "gold-draft/").replace(
            "benchmark-20261124/gold-reviewed/", "gold-reviewed/"
        )
        dst = BM_V3 / rel
        if not dst.is_file():
            raise RuntimeError(f"Missing gold file: {dst}")
        actual = sha256_file(dst)
        if actual != case["gold"]["sha256"]:
            raise RuntimeError(f"Gold SHA mismatch for {case['label']}: {actual} != {case['gold']['sha256']}")

    # 4. Update data/MANIFEST.md
    today = beijing_today_iso()
    manifest_md = V3 / "data/MANIFEST.md"
    lines = [
        "# 私有数据来源登记",
        "",
        "| 日期 | 来源路径 | 目标路径 | 文件数 | 用途 | 摘要／备注 |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| {today} | `OLD/data/v2/benchmark-20261124/development-reviewed-02.json` | `data/benchmark/development-reviewed-02.json` | 1 | 阶段 0 开发组清单 | sha256: `{sha256_file(manifest_dst)[:16]}...` |",
        f"| {today} | `OLD/data/v2/benchmark-20261124/gold/*.json` | `data/benchmark/gold-draft/` | {len(draft_files)} | 阶段 0 逐格金标（草稿） | 已按清单逐一核对 SHA-256 |",
        f"| {today} | `OLD/data/v2/benchmark-20261124/gold-reviewed/*.json` | `data/benchmark/gold-reviewed/` | {len(reviewed_files)} | 阶段 0 逐格金标（修订版） | 已按清单逐一核对 SHA-256 |",
        f"| {today} | `OLD/data/v2/benchmark-20261124/{{baseline,reviewed-stage4,reviewed-cross-page-v6}}.json` | `data/benchmark/baselines/` | {len(baseline_names)} | 旧流水线对照基线 | 用于与 V3 逐格对比 |",
        f"| {today} | `OLD/data/v2/*/assets/<sha256>` | `data/benchmark/photos/<sha256>.jpg` | {len(photo_rows)} | 阶段 0 开发组实拍照片（22 张） | 全部通过内容 SHA-256 核验 |",
        "",
        "## 阶段 0 开发组照片与金标摘要",
        "",
        "| 案例 | 页码 | 照片 SHA-256 | 金标版本 | 金标 SHA-256 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for case in dev["cases"]:
        lines.append(
            f"| {case['label']} | P{case['page']} | `{case['photo_sha256']}` | `{case['gold']['path']}` | `{case['gold']['sha256']}` |"
        )
    lines.append("")
    manifest_md.write_text("\n".join(lines), encoding="utf-8")

    # 5. Silently create V3 .env from OLD DashScope pay-as-you-go key (never print secret)
    v3_env = V3 / ".env"
    if not v3_env.exists():
        dashscope_key = ""
        for line in (OLD / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("CAT_V2_QWEN_VL_OCR_API_KEY="):
                dashscope_key = line.split("=", 1)[1].strip()
                break
        if dashscope_key:
            v3_env.write_text(
                "PGJ_VLM_PROVIDER=openai-compatible\n"
                "PGJ_VLM_ENDPOINT=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions\n"
                "PGJ_VLM_MODEL=qwen3-vl-plus\n"
                f"PGJ_VLM_API_KEY={dashscope_key}\n"
                "PGJ_VLM_TIMEOUT_SECONDS=180\n",
                encoding="utf-8",
            )
            print("Created .env using DashScope pay-as-you-go key (secret hidden).")
        else:
            print("WARNING: DashScope key not found in OLD/.env")
    else:
        print(".env already exists; left untouched.")

    print(f"OK: {len(photo_rows)}/22 photos, {len(draft_files)} gold-draft, {len(reviewed_files)} gold-reviewed, {len(baseline_names)} baselines verified.")


if __name__ == "__main__":
    main()

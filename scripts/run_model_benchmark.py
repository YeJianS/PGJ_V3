"""Fixed-benchmark gate: grade the 22-photo development set with the *current* production
service (`grade_submission`, same flags as the worker) under a chosen model, then score
against gold. Use before switching or upgrading any production transcription model.

Example:
    uv run python scripts/run_model_benchmark.py --model glm-5.3-flash --label glm53-r1
    uv run python scripts/run_model_benchmark.py --model qwen3-vl-plus --label qwen3vlplus-r1
    uv run python scripts/run_model_benchmark.py --model deepseek-flash --label deepseek-flash-r1

Results are cached per photo in data/runs/bench-<label>/ (ignored by Git); a cached photo
is never re-requested, and failed requests are not retried automatically.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from pgj.evaluator import evaluate_field, summarize_metrics
from pgj.service import grade_submission
from pgj.vlm import VLMClient

BM_DIR = Path("data/benchmark")
PAGES = (45, 46, 48, 49, 50)

MODEL_ENDPOINTS = {
    "glm-": ("https://open.bigmodel.cn/api/paas/v4/chat/completions", "PGJ_GLM_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "PGJ_VLM_API_KEY"),
}


def make_client(model: str) -> VLMClient:
    if model == "deepseek-flash":
        return VLMClient.for_deepseek_flash()
    load_dotenv()
    for prefix, (endpoint, key_env) in MODEL_ENDPOINTS.items():
        if model.startswith(prefix):
            return VLMClient(endpoint=endpoint, api_key=os.environ[key_env], model=model)
    raise SystemExit(f"Unknown model family: {model}")


def gold_path(case: dict[str, Any]) -> Path:
    p = (
        case["gold"]["path"]
        .replace("benchmark-20261124/gold/", "gold-draft/")
        .replace("benchmark-20261124/gold-reviewed/", "gold-reviewed/")
    )
    return BM_DIR / p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dev = json.loads((BM_DIR / "development-reviewed-02.json").read_text(encoding="utf-8"))
    keys = {p: json.loads((BM_DIR / "answer_keys" / f"P{p}.json").read_text(encoding="utf-8")) for p in PAGES}
    run_dir = Path("data/runs") / f"bench-{args.label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    client = make_client(args.model)

    cases = dev["cases"][: args.limit] if args.limit else dev["cases"]
    rows = []
    cost = 0.0
    latency = 0
    failed: list[str] = []
    for i, case in enumerate(cases, 1):
        label = case["label"]
        cache = run_dir / f"{label}.json"
        if cache.is_file():
            run = json.loads(cache.read_text(encoding="utf-8"))
        else:
            try:
                run = grade_submission(
                    client,
                    submission_id=label,
                    image_path=BM_DIR / "photos" / f"{case['photo_sha256']}.jpg",
                    answer_key=keys[case["page"]],
                    enable_local_reread=False,
                    enable_blank_reread=True,
                )
            except Exception as exc:  # never auto-retry; record and continue
                failed.append(f"{label}: {type(exc).__name__}: {exc}")
                print(f"[{i}/{len(cases)}] {label} FAILED {type(exc).__name__}")
                continue
            cache.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        cost += float(run["totals"]["estimated_cost_cny"])
        latency += int(run["totals"]["latency_ms"])
        gold = json.loads(gold_path(case).read_text(encoding="utf-8"))
        guards = case.get("guards", {})
        recs = run["records"]
        for fid, g in gold["fields"].items():
            r = recs.get(fid, {"status": "unclear", "literal": "", "verdict": "uncertain", "canonical_value": None})
            rows.append(
                evaluate_field(
                    case=label,
                    page=case["page"],
                    field_id=fid,
                    gold=g,
                    pred_transcription={"status": r["status"], "literal": r["literal"]},
                    pred_verdict=r["verdict"],
                    guard=guards.get(fid),
                    canonical_value=r.get("canonical_value"),
                )
            )
        print(f"[{i}/{len(cases)}] {label} ok")

    summary = summarize_metrics(rows)
    written = [r for r in rows if r.gold_status == "written"]
    confusion = Counter((r.gold_verdict, r.pred_verdict) for r in written)
    missed = [r for r in written if r.gold_verdict == "incorrect" and r.pred_verdict == "correct"]
    false_alarm = [r for r in written if r.gold_verdict == "correct" and r.pred_verdict == "incorrect"]
    out = {
        "model": args.model,
        "label": args.label,
        "cases_ok": len(cases) - len(failed),
        "failed": failed,
        "cost_cny": round(cost, 4),
        "avg_latency_s": round(latency / max(1, len(cases) - len(failed)) / 1000, 1),
        "summary": summary,
        "confusion_gold_pred": {f"{k[0]}->{k[1]}": v for k, v in sorted(confusion.items(), key=str)},
        "missed_errors": [f"{r.case}:{r.field_id} gold={r.gold_literal!r} pred={r.pred_literal!r}" for r in missed],
        "false_alarms": [f"{r.case}:{r.field_id} gold={r.gold_literal!r} pred={r.pred_literal!r}" for r in false_alarm],
        "errors": [
            f"{r.case}:{r.field_id} gold=({r.gold_verdict},{r.gold_literal!r}) pred=({r.pred_verdict},{r.pred_literal!r})"
            for r in written
            if r.wrong_verdict or r.wrong_literal
        ],
    }
    (run_dir / "_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("model", "cases_ok", "cost_cny", "avg_latency_s")}, ensure_ascii=False))
    s = summary
    print("decision", s["decision_rate"], "error", s["confirmed_error_rate"], "guards_failed", s.get("guards_failed"))
    print("confusion", out["confusion_gold_pred"])
    print("missed", out["missed_errors"])


if __name__ == "__main__":
    main()

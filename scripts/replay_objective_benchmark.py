"""Offline objective gate. Replay saved calls for every fixed development case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pgj.evaluator import evaluate_field, summarize_metrics
from pgj.objective_service import POLICY_VERSION, replay_objective_records

BENCHMARK = Path("data/benchmark")
# Extra historical misreads located by photo digest. Values stay in the private gold.
EXTRA_GUARDS = {("P50-S18", "q1_f7"), ("P50-S18", "q1_f5")}


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def state(record: dict) -> dict:
    return {
        key: record[key]
        for key in (
            "status",
            "literal",
            "verdict",
            "method",
            "reason",
            "review_required",
        )
    }


def evaluate(runs: Path) -> dict:
    cases = load(BENCHMARK / "development-reviewed-02.json")["cases"]
    rows, changes, excluded = [], [], []
    extra = {}
    for case in cases:
        label = case["label"]
        saved = load(runs / f"{label}.json")
        run = saved.get("run", saved)
        if run["frozen_inputs"]["photo_sha256"] != case["photo_sha256"]:
            raise ValueError(f"{label} 原图摘要不符")
        key = load(BENCHMARK / "answer_keys" / f"P{case['page']}.json")
        records = replay_objective_records(run, key)
        path = case["gold"]["path"].replace("benchmark-20261124/", "")
        gold = load(BENCHMARK / path.replace("gold/", "gold-draft/"))["fields"]
        if not records.keys() <= gold.keys():
            raise ValueError(f"{label} 缺少参考格")
        for fid, target in gold.items():
            if fid not in records:
                excluded.append([label, fid])
                continue
            prev, rec = run["records"][fid], records[fid]
            if state(prev) != state(rec):
                changes.append(
                    {
                        "case": label,
                        "field_id": fid,
                        "before": state(prev),
                        "after": state(rec),
                    }
                )
            rows.append(
                evaluate_field(
                    case=label,
                    page=case["page"],
                    field_id=fid,
                    gold=target,
                    pred_transcription=rec,
                    pred_verdict=rec["verdict"],
                    guard=case.get("guards", {}).get(fid),
                    baseline_verdict=prev["verdict"],
                    canonical_value=rec["canonical_value"],
                )
            )
            if (label, fid) in EXTRA_GUARDS:
                if target["status"] == "blank":
                    passed = (
                        rec["required_blank"]
                        and rec["review_required"]
                        and rec["verdict"] == "uncertain"
                    )
                else:
                    passed = (
                        rec["literal"] == target["literal"]
                        and rec["verdict"] == target["verdict"]
                    )
                extra[f"{label}/{fid}"] = passed
    if len(extra) != len(EXTRA_GUARDS):
        raise ValueError("历史误读样本未全部纳入回放")
    return {
        "policy": POLICY_VERSION,
        "photos": len(cases),
        "objective": summarize_metrics(rows),
        "extra_guards": extra,
        "excluded": excluded,
        "changes": changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="每个案例一份 JSON 的试批目录")
    parser.add_argument(
        "--output", type=Path, help="可选，逐格变化文件，限 data/ 内的新文件"
    )
    args = parser.parse_args()
    result = evaluate(args.runs)
    if args.output:
        path = args.output.resolve()
        if not path.is_relative_to(Path("data").resolve()):
            parser.error("逐格结果须保存在 data/ 内")
        with path.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
    summary = result["objective"]
    print(
        json.dumps(
            {
                "policy": POLICY_VERSION,
                "photos": result["photos"],
                "objective": summary,
                "extra_guards": result["extra_guards"],
                "excluded": len(result["excluded"]),
                "changes": len(result["changes"]),
            },
            ensure_ascii=False,
        )
    )
    if summary["guards_failed"] or not all(result["extra_guards"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

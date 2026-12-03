"""Phase 0 decisive benchmark runner: question-first transcription + independent grading + local reread."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pgj.evaluator import FieldEvalRow, evaluate_field, summarize_metrics
from pgj.grader import GRADE_TWO_CONVENTIONS, FieldJudgment, grade_deterministic
from pgj.vlm import VLMClient, crop_question_region

BM_DIR = Path("data/benchmark")

WHOLE_PAGE_SYSTEM = (
    "你是小学二年级数学作业本的【忠实抄录员】。\n"
    "你的唯一职责是：按给定的题号和空号清单，把学生实际手写的内容原样转写为 JSON。\n"
    "严格遵守以下铁律：\n"
    "1. 严禁替学生做算术、严禁纠正错数、严禁补全漏字！\n"
    "   - 对于数字空：必须逐位观察真实手写笔画（特别是十位与个位：9 是一圈加一竖，8 是上下两圈；5 与 7、4 与 7、6 与 0 要严格看字形），"
    "绝对不能因为看到等号左边的算式就脑补正确答案（例如 9×9= 后面若手写 91 必须抄 91，2×9+9= 后面若手写 25 必须抄 25）。\n"
    "   - 对于答句：学生写到哪个字就抄到哪个字，没写完绝对不能自动补全（例如只写到“玩了”绝不能补出“3次”），拼音保留原拼音（如“海dào chán”）。\n"
    "2. 区分填空区与解答区：\n"
    "   - 标注为“数字空/口诀/文字空”的格：只抄录学生手写填入该空的内容，不要抄印刷题面。\n"
    "   - 标注为“解答/开放区”的大块书写区：必须把学生在该题手写的【全部算式（含所有步骤、序号、单位）以及全部答句】从上到下逐行完整抄录，多行用 \\n 连接，绝不能只抄答句而漏掉上面的算式！\n"
    "3. 仔细核对每个空号在题目中的空间位置（按从上到下、从左到右的顺序），不要串格。\n"
    "4. 如果某个空完全没写，标记 status='blank', literal=''。\n"
    "5. 如果某个空字迹涂改严重、重叠、被遮挡或确实无法看清，严禁猜测，必须标记 status='unclear', literal=''。\n"
    "6. 仅输出合法 JSON，格式严格为：{\"fields\": {\"<空号>\": {\"status\": \"written|blank|unclear\", \"literal\": \"...\"}}}。"
)

LOCAL_REREAD_SYSTEM = (
    "你是小学二年级数学作业本的【高倍镜笔迹复核员】。\n"
    "现在只给你展示某一道大题的局部放大图，请你完全忽略数学对错，仅凭肉眼笔迹原样转写指定空号中学生的真实手写内容。\n"
    "严格遵守：\n"
    "1. 严禁计算题目答案，严禁把学生写错的数字自动改成正确答案，严禁补全学生漏写的字词！\n"
    "2. 特别注意逐位区分易混淆手写数字：9 与 8、5 与 7、4 与 7、6 与 0、1 与 7、2 与 ①。\n"
    "3. 对于解答/开放区，必须把学生手写的全部算式和答句从上到下逐行完整抄录，不要漏掉算式。\n"
    "4. 看不清或涂改无法确认时必须标记 status='unclear'，空白标记 status='blank'。\n"
    "5. 仅输出合法 JSON：{\"fields\": {\"<空号>\": {\"status\": \"written|blank|unclear\", \"literal\": \"...\"}}}。"
)

OPEN_GRADER_SYSTEM = (
    "你是小学二年级数学独立阅卷员。你【看不到图片】，只根据学生的文字转写和评分依据进行严谨判分。\n"
    f"{GRADE_TWO_CONVENTIONS}\n"
    "仅输出合法 JSON：{\"judgments\": {\"<rule_id>\": {\"verdict\": \"correct|incorrect|uncertain\", \"reason\": \"简短理由\"}}}。"
)


def describe_page_layout(answer_key: dict[str, Any]) -> str:
    """Build an answer-free layout & field-id checklist for the page."""
    lines = [f"本页是二年级数学作业本第 {answer_key['page']} 页，请逐空转写以下所有空号（不含任何答案，切勿漏空）："]
    rule_kind_by_fid: dict[str, str] = {}
    for r in answer_key["rules"]:
        for fid in r["field_ids"]:
            rule_kind_by_fid[fid] = r["kind"]

    for q_idx, q in enumerate(answer_key["questions"], start=1):
        fids = q["fields"]
        # Sort fields into visual rows by y-center to describe layout order without leaking answers
        rows: list[list[dict[str, Any]]] = []
        for f in sorted(fids, key=lambda item: (item["rel_box"][1], item["rel_box"][0])):
            y_center = f["rel_box"][1] + f["rel_box"][3] / 2
            placed = False
            for row in rows:
                ry = row[0]["rel_box"][1] + row[0]["rel_box"][3] / 2
                if abs(y_center - ry) < 0.025:
                    row.append(f)
                    placed = True
                    break
            if not placed:
                rows.append([f])
        for row in rows:
            row.sort(key=lambda item: item["rel_box"][0])

        lines.append(f"\n大题 {q_idx}（{q['question_id']}，共 {len(fids)} 空）：")
        for r_idx, row in enumerate(rows, start=1):
            desc_parts = []
            for f in row:
                fid = f["field_id"]
                kind = rule_kind_by_fid.get(fid, "unknown")
                tag = "解答/开放区" if kind == "open_question" else ("口诀/文字空" if kind == "choice" else "数字空")
                x_pct = int(round((f["rel_box"][0] + f["rel_box"][2] / 2) * 100))
                y_pct = int(round((f["rel_box"][1] + f["rel_box"][3] / 2) * 100))
                desc_parts.append(f"{fid}({tag}, 约横向{x_pct}%/纵向{y_pct}%)")
            lines.append(f"  第 {r_idx} 行（从左到右）：" + "， ".join(desc_parts))

    lines.append("\n请输出包含以上全部空号的 JSON 对象。")
    return "\n".join(lines)


def build_local_reread_prompt(
    page: int,
    question: dict[str, Any],
    target_fids: list[str],
    rule_kind_by_fid: dict[str, str],
) -> str:
    all_fids = [f["field_id"] for f in question["fields"]]
    lines = [
        f"这是第 {page} 页大题 {question['question_id']} 的局部放大图。",
        f"本题全部空号按顺序为：{', '.join(all_fids)}。",
        "请你只看真实手写笔迹（严禁做数学计算或纠错），重新仔细转写以下指定空号：",
    ]
    for fid in target_fids:
        fmeta = next(f for f in question["fields"] if f["field_id"] == fid)
        kind = rule_kind_by_fid.get(fid, "unknown")
        tag = "解答/开放区" if kind == "open_question" else ("口诀/文字空" if kind == "choice" else "数字空")
        # Relative position within question box
        qx, qy, qw, qh = question["rel_box"]
        fx, fy, fw, fh = fmeta["rel_box"]
        rx = int(round(((fx + fw / 2) - qx) / max(qw, 1e-6) * 100))
        ry = int(round(((fy + fh / 2) - qy) / max(qh, 1e-6) * 100))
        lines.append(f"- {fid}（{tag}，约在本局部图横向{rx}%/纵向{ry}%处）")
    lines.append("请仅输出上述指定空号的 JSON 对象。")
    return "\n".join(lines)


def grade_open_questions(
    client: VLMClient,
    pending_open: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
) -> tuple[dict[str, FieldJudgment], dict[str, Any] | None]:
    if not pending_open:
        return {}, None

    items = []
    for item in pending_open:
        items.append(
            {
                "rule_id": item["rule_id"],
                "field_ids": item["field_ids"],
                "scoring_basis": item["basis"],
                "student_transcription": item["transcriptions"],
            }
        )
    user_text = (
        "请根据每条规则的 scoring_basis（评分依据）和二年级判分惯例，逐条判定学生文字转写的对错：\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )
    resp = client.call_json(
        system_prompt=OPEN_GRADER_SYSTEM,
        user_text=user_text,
        image_bytes=None,
        enable_thinking=enable_thinking,
        temperature=0.0,
        max_tokens=2048,
    )
    raw_judgments = resp.parsed_json.get("judgments", {})
    out: dict[str, FieldJudgment] = {}
    for item in pending_open:
        rid = item["rule_id"]
        j = raw_judgments.get(rid, {})
        verdict = j.get("verdict", "uncertain")
        if verdict not in ("correct", "incorrect", "uncertain"):
            verdict = "uncertain"
        reason = str(j.get("reason", "text_grader"))
        for fid in item["field_ids"]:
            out[fid] = FieldJudgment(
                field_id=fid,
                rule_id=rid,
                kind="open_question",
                verdict=verdict,
                reason=reason,
                source="text_grader",
            )
    call_meta = {
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
        "raw_judgments": raw_judgments,
    }
    return out, call_meta


def _extract_fields_dict(parsed: dict[str, Any], expected_fids: set[str]) -> dict[str, Any]:
    """Support both {'fields': {fid: ...}} and flat {fid: ...} JSON outputs."""
    fields = parsed.get("fields")
    if isinstance(fields, dict) and (set(fields.keys()) & expected_fids):
        return fields
    if set(parsed.keys()) & expected_fids:
        return parsed
    return fields if isinstance(fields, dict) else {}


def run_case(
    client: VLMClient,
    case: dict[str, Any],
    answer_key: dict[str, Any],
    cache_dir: Path,
    *,
    enable_local_reread: bool = True,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    label = case["label"]
    cache_file = cache_dir / f"{label}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    photo_path = BM_DIR / "photos" / f"{case['photo_sha256']}.jpg"
    image_bytes = photo_path.read_bytes()
    prompt = describe_page_layout(answer_key)

    # Step 1: Whole-page answer-free transcription
    whole_resp = client.call_json(
        system_prompt=WHOLE_PAGE_SYSTEM,
        user_text=prompt,
        image_bytes=image_bytes,
        enable_thinking=enable_thinking,
        temperature=0.0,
        max_tokens=4096,
    )
    expected_fids = {f["field_id"] for q in answer_key["questions"] for f in q["fields"]}
    whole_fields = _extract_fields_dict(whole_resp.parsed_json, expected_fids)

    # Normalize transcription entries
    transcriptions: dict[str, dict[str, Any]] = {}
    for q in answer_key["questions"]:
        for f in q["fields"]:
            fid = f["field_id"]
            raw = whole_fields.get(fid, {})
            if not isinstance(raw, dict):
                raw = {"status": "unclear", "literal": str(raw)}
            status = str(raw.get("status", "unclear"))
            if status not in ("written", "blank", "unclear"):
                status = "unclear"
            transcriptions[fid] = {
                "status": status,
                "literal": str(raw.get("literal", "")),
            }

    # Step 2: Independent grading (deterministic + text-only open_question)
    judgments, pending_open = grade_deterministic(answer_key, transcriptions)
    open_judgments, open_meta = grade_open_questions(
        client, pending_open, enable_thinking=enable_thinking
    )
    judgments.update(open_judgments)

    # Step 3: Local question-level independent reread for incorrect or unclear (non-blank) fields
    reread_calls: list[dict[str, Any]] = []
    final_transcriptions = {k: dict(v) for k, v in transcriptions.items()}
    final_judgments = dict(judgments)
    regrade_open_meta: dict[str, Any] | None = None

    if enable_local_reread:
        rule_kind_by_fid = {
            fid: r["kind"] for r in answer_key["rules"] for fid in r["field_ids"]
        }
        # Group target fields by question
        targets_by_q: list[tuple[dict[str, Any], list[str]]] = []
        for q in answer_key["questions"]:
            t_fids = []
            for f in q["fields"]:
                fid = f["field_id"]
                tr = transcriptions[fid]
                jd = judgments[fid]
                if jd.verdict == "incorrect" or (jd.verdict == "uncertain" and tr["status"] != "blank"):
                    t_fids.append(fid)
            if t_fids:
                targets_by_q.append((q, t_fids))

        changed_any = False
        for q, t_fids in targets_by_q:
            crop_bytes = crop_question_region(photo_path, q["rel_box"])
            local_prompt = build_local_reread_prompt(
                answer_key["page"], q, t_fids, rule_kind_by_fid
            )
            local_resp = client.call_json(
                system_prompt=LOCAL_REREAD_SYSTEM,
                user_text=local_prompt,
                image_bytes=crop_bytes,
                enable_thinking=enable_thinking,
                temperature=0.0,
                max_tokens=2048,
            )
            local_fields = _extract_fields_dict(local_resp.parsed_json, set(t_fids))
            reread_calls.append(
                {
                    "question_id": q["question_id"],
                    "target_fields": t_fids,
                    "model": local_resp.model,
                    "input_sha256": local_resp.input_sha256,
                    "usage": asdict(local_resp.usage),
                    "fields": local_fields,
                }
            )
            for fid in t_fids:
                lf = local_fields.get(fid)
                if isinstance(lf, dict):
                    l_status = str(lf.get("status", "unclear"))
                    if l_status not in ("written", "blank", "unclear"):
                        l_status = "unclear"
                    l_lit = str(lf.get("literal", ""))
                    if (
                        l_status != final_transcriptions[fid]["status"]
                        or l_lit != final_transcriptions[fid]["literal"]
                    ):
                        final_transcriptions[fid] = {"status": l_status, "literal": l_lit}
                        changed_any = True

        if changed_any:
            final_judgments, pending_open2 = grade_deterministic(answer_key, final_transcriptions)
            # Only re-call text grader for open rules whose fields actually changed
            changed_fids = {
                fid for fid in final_transcriptions if final_transcriptions[fid] != transcriptions[fid]
            }
            need_regrade = [
                item for item in pending_open2 if any(fid in changed_fids for fid in item["field_ids"])
            ]
            # Reuse previous text grader verdicts for unchanged open rules
            for item in pending_open2:
                if item not in need_regrade:
                    for fid in item["field_ids"]:
                        if fid in judgments:
                            final_judgments[fid] = judgments[fid]
            if need_regrade:
                oj2, regrade_open_meta = grade_open_questions(
                    client, need_regrade, enable_thinking=enable_thinking
                )
                final_judgments.update(oj2)

    result = {
        "label": label,
        "page": case["page"],
        "photo_sha256": case["photo_sha256"],
        "whole_page_call": {
            "model": whole_resp.model,
            "input_sha256": whole_resp.input_sha256,
            "usage": asdict(whole_resp.usage),
        },
        "open_grader_call": open_meta,
        "local_reread_calls": reread_calls,
        "regrade_open_call": regrade_open_meta,
        "whole_transcriptions": transcriptions,
        "whole_judgments": {k: asdict(v) for k, v in judgments.items()},
        "final_transcriptions": final_transcriptions,
        "final_judgments": {k: asdict(v) for k, v in final_judgments.items()},
    }
    cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def evaluate_run(
    dev: dict[str, Any],
    results_by_label: dict[str, dict[str, Any]],
    *,
    stage: str = "final",
) -> tuple[dict[str, Any], list[FieldEvalRow]]:
    baseline_data = json.loads(
        (BM_DIR / "baselines" / "reviewed-cross-page-v6.json").read_text(encoding="utf-8")
    )
    baseline_map = {
        (row["case"], row["field"]): row["verdict"] for row in baseline_data["fields"]
    }

    rows: list[FieldEvalRow] = []
    for case in dev["cases"]:
        label = case["label"]
        if label not in results_by_label:
            continue
        res = results_by_label[label]
        gpath = (
            case["gold"]["path"]
            .replace("benchmark-20261124/gold/", "gold-draft/")
            .replace("benchmark-20261124/gold-reviewed/", "gold-reviewed/")
        )
        gold = json.loads((BM_DIR / gpath).read_text(encoding="utf-8"))
        tr_map = res[f"{stage}_transcriptions"]
        jd_map = res[f"{stage}_judgments"]
        guards = case.get("guards", {})

        for fid, gfield in gold["fields"].items():
            tr = tr_map.get(fid, {"status": "unclear", "literal": ""})
            jd = jd_map.get(fid, {"verdict": "uncertain", "canonical_value": None})
            rows.append(
                evaluate_field(
                    case=label,
                    page=case["page"],
                    field_id=fid,
                    gold=gfield,
                    pred_transcription=tr,
                    pred_verdict=jd["verdict"],
                    guard=guards.get(fid),
                    baseline_verdict=baseline_map.get((label, fid)),
                    canonical_value=jd.get("canonical_value"),
                )
            )
    return summarize_metrics(rows), rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 benchmark.")
    parser.add_argument("--run-id", required=True, help="Output folder under data/runs/")
    parser.add_argument("--model", default=None, help="Override VLM model name (e.g. qwen4-max)")
    parser.add_argument("--cases", nargs="*", help="Optional subset of case labels (e.g. P45-R03 P50-N01)")
    parser.add_argument("--no-reread", action="store_true", help="Disable local question-level reread")
    parser.add_argument("--thinking", action="store_true", help="Enable model thinking mode")
    args = parser.parse_args()

    dev = json.loads((BM_DIR / "development-reviewed-02.json").read_text(encoding="utf-8"))
    answer_keys = {
        p: json.loads((BM_DIR / "answer_keys" / f"P{p}.json").read_text(encoding="utf-8"))
        for p in (45, 46, 48, 49, 50)
    }

    run_dir = Path("data/runs") / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    client = VLMClient(model=args.model)
    selected = dev["cases"]
    if args.cases:
        wanted = set(args.cases)
        selected = [c for c in selected if c["label"] in wanted]

    results: dict[str, dict[str, Any]] = {}
    total_cost = 0.0
    total_latency_ms = 0

    for idx, case in enumerate(selected, start=1):
        label = case["label"]
        res = run_case(
            client,
            case,
            answer_keys[case["page"]],
            run_dir,
            enable_local_reread=not args.no_reread,
            enable_thinking=args.thinking,
        )
        results[label] = res

        c_cost = res["whole_page_call"]["usage"]["estimated_cost_cny"]
        c_lat = res["whole_page_call"]["usage"]["latency_ms"]
        if res["open_grader_call"]:
            c_cost += res["open_grader_call"]["usage"]["estimated_cost_cny"]
            c_lat += res["open_grader_call"]["usage"]["latency_ms"]
        for rc in res["local_reread_calls"]:
            c_cost += rc["usage"]["estimated_cost_cny"]
            c_lat += rc["usage"]["latency_ms"]
        if res["regrade_open_call"]:
            c_cost += res["regrade_open_call"]["usage"]["estimated_cost_cny"]
            c_lat += res["regrade_open_call"]["usage"]["latency_ms"]

        total_cost += c_cost
        total_latency_ms += c_lat
        print(
            f"[{idx:02d}/{len(selected):02d}] {label} (P{case['page']}): "
            f"rereads={len(res['local_reread_calls'])}, cost=¥{c_cost:.4f}, latency={c_lat/1000:.1f}s",
            flush=True,
        )

    whole_summary, _ = evaluate_run(dev, results, stage="whole")
    final_summary, final_rows = evaluate_run(dev, results, stage="final")

    report = {
        "run_id": args.run_id,
        "model": client.model,
        "enable_thinking": args.thinking,
        "enable_local_reread": not args.no_reread,
        "cases_run": len(results),
        "total_estimated_cost_cny": round(total_cost, 4),
        "avg_cost_per_page_cny": round(total_cost / max(len(results), 1), 4),
        "avg_latency_per_page_s": round(total_latency_ms / max(len(results), 1) / 1000, 2),
        "whole_page_only": whole_summary,
        "with_local_reread": final_summary,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "field_rows.json").write_text(
        json.dumps([asdict(r) for r in final_rows], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== SUMMARY (Whole-page only) ===")
    dr = whole_summary["decision_rate"]
    er = whole_summary["confirmed_error_rate"]
    la = whole_summary["literal_accuracy"]
    print(
        f"Decision: {dr['numerator']}/{dr['denominator']} ({(dr['fraction'] or 0):.1%}) | "
        f"Error: {er['numerator']}/{er['denominator']} ({(er['fraction'] or 0):.2%}) "
        f"[verdict={whole_summary['wrong_verdicts']}, literal={whole_summary['wrong_literals']}] | "
        f"LiteralAcc: {la['numerator']}/{la['denominator']} ({(la['fraction'] or 0):.1%}) | "
        f"GuardsFailed: {whole_summary['guards_failed']}"
    )

    print("=== SUMMARY (Final with local reread) ===")
    dr = final_summary["decision_rate"]
    er = final_summary["confirmed_error_rate"]
    la = final_summary["literal_accuracy"]
    print(
        f"Decision: {dr['numerator']}/{dr['denominator']} ({(dr['fraction'] or 0):.1%}) | "
        f"Error: {er['numerator']}/{er['denominator']} ({(er['fraction'] or 0):.2%}) "
        f"[verdict={final_summary['wrong_verdicts']}, literal={final_summary['wrong_literals']}] | "
        f"LiteralAcc: {la['numerator']}/{la['denominator']} ({(la['fraction'] or 0):.1%}) | "
        f"GuardsFailed: {final_summary['guards_failed']}"
    )
    print(
        f"Cost: ¥{total_cost:.4f} total (¥{report['avg_cost_per_page_cny']:.4f}/page), "
        f"Avg latency: {report['avg_latency_per_page_s']:.1f}s/page"
    )

    mismatches = [r for r in final_rows if r.wrong_verdict or r.wrong_literal]
    if mismatches:
        print(f"\n=== Mismatches ({len(mismatches)}) ===")
        for r in mismatches:
            print(
                f"  {r.case} {r.field_id}: gold=({r.gold_verdict}, {r.gold_literal!r}) "
                f"vs pred=({r.pred_verdict}, {r.pred_literal!r}) "
                f"[wrong_verdict={r.wrong_verdict}, wrong_literal={r.wrong_literal}]"
            )


if __name__ == "__main__":
    main()

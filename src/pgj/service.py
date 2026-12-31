"""Replayable core grading service (PGJ V3 Phase 1): transcribe -> grade -> optional reread -> exception list."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .answer_key import build_transcription_checklist
from .answer_scope import has_omissions
from .collector_feedback import display_questions
from .response_units import freeze_units, project_units
from .grader import GRADE_TWO_CONVENTIONS, FieldJudgment, grade_deterministic
from .time_utils import beijing_now_iso
from .vlm import VLMClient, crop_question_region

GRADING_RUN_SCHEMA = "pgj-v3-grading-run-v1"
WHOLE_PAGE_PROMPT_VERSION = "whole-page-v2"
OPEN_GRADER_PROMPT_VERSION = "open-grader-v3"
LOCAL_REREAD_PROMPT_VERSION = "local-reread-v2"

WHOLE_PAGE_SYSTEM = (
    "你是小学二年级数学作业本的【忠实抄录员】。\n"
    "你的唯一职责是：按给定的题号和空号清单，把学生实际手写的内容原样转写为 JSON。\n"
    "严格遵守以下铁律：\n"
    "1. 严禁替学生做算术、严禁纠正错数、严禁补全漏字！\n"
    "   - 对于数字空：必须逐位观察真实手写笔画（特别是十位与个位：9 是一圈加一竖，8 是上下两圈；5 与 7、4 与 7、6 与 0 要严格看字形），"
    "绝对不能因为看到等号左边的算式就脑补正确答案（例如 9×9= 后面若手写 91 必须抄 91，2×9+9= 后面若手写 25 必须抄 25）。\n"
    "   - 对于答句与单位：学生写到哪个字就抄到哪个字，没写完绝对不能自动补全（例如只写到“玩了”绝不能补出“3次”），拼音保留原拼音（如“海dào chán”）；"
    "注意看清手写单位和运算符号字形（例如“盆”与“盒”、“÷”与“+”、“<”与“×”不要混淆）。\n"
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
    "1. 严禁计算题目答案，严禁把学生写错的数字自动改成正确答案！\n"
    "2. 特别注意逐位区分易混淆手写数字：9 与 8、5 与 7、4 与 7、6 与 0、1 与 7、2 与 ①。\n"
    "3. 看不清或涂改无法确认时必须标记 status='unclear'，空白标记 status='blank'。\n"
    "4. 仅输出合法 JSON：{\"fields\": {\"<空号>\": {\"status\": \"written|blank|unclear\", \"literal\": \"...\"}}}。"
)

OPEN_GRADER_SYSTEM = (
    "你是小学二年级数学独立阅卷员。你【看不到图片】，只根据学生的文字转写和评分依据进行严谨判分。\n"
    f"{GRADE_TWO_CONVENTIONS}\n"
    "每条规则请先在 reason 中简短核对算式、因数顺序、数值结果和必答结论是否正确，再给出与 reason 完全一致的 verdict。\n"
    "仅输出合法 JSON：{\"judgments\": {\"<rule_id>\": {\"reason\": \"简短核对理由\", \"verdict\": \"correct|incorrect|uncertain\"}}}。"
)


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_fields_dict(parsed: dict[str, Any], expected_fids: set[str]) -> dict[str, Any]:
    fields = parsed.get("fields")
    if isinstance(fields, dict) and (set(fields.keys()) & expected_fids):
        return fields
    if set(parsed.keys()) & expected_fids:
        return parsed
    return fields if isinstance(fields, dict) else {}


def _extract_judgments_dict(parsed: dict[str, Any], expected_rids: set[str]) -> dict[str, Any]:
    judgments = parsed.get("judgments")
    if isinstance(judgments, dict) and (set(judgments.keys()) & expected_rids):
        return judgments
    if set(parsed.keys()) & expected_rids:
        return parsed
    return judgments if isinstance(judgments, dict) else {}


def transcribe_page(
    client: VLMClient,
    image_path: Path,
    answer_key: dict[str, Any],
    *,
    enable_thinking: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Step 1: Answer-free whole-page transcription."""
    image_bytes = image_path.read_bytes()
    checklist = build_transcription_checklist(answer_key)
    resp = client.call_json(
        system_prompt=WHOLE_PAGE_SYSTEM,
        user_text=checklist,
        image_bytes=image_bytes,
        enable_thinking=enable_thinking,
        temperature=0.0,
        max_tokens=4096,
    )
    skip_fids = {fid for r in answer_key["rules"] if r.get("kind") == "skip" for fid in r["field_ids"]}
    expected_fids = {f["field_id"] for q in answer_key["questions"] for f in q["fields"] if f["field_id"] not in skip_fids}
    raw_fields = _extract_fields_dict(resp.parsed_json, expected_fids)

    transcriptions: dict[str, dict[str, Any]] = {}
    for q in answer_key["questions"]:
        for f in q["fields"]:
            fid = f["field_id"]
            if fid in skip_fids:
                continue
            raw = raw_fields.get(fid, {})
            if not isinstance(raw, dict):
                raw = {"status": "unclear", "literal": str(raw)}
            status = str(raw.get("status", "unclear"))
            if status not in ("written", "blank", "unclear"):
                status = "unclear"
            transcriptions[fid] = {
                "status": status,
                "literal": str(raw.get("literal", "")),
            }

    call_meta = {
        "prompt_version": WHOLE_PAGE_PROMPT_VERSION,
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
    }
    return transcriptions, call_meta


def grade_open_questions_text(
    client: VLMClient,
    pending_open: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
) -> tuple[dict[str, FieldJudgment], dict[str, Any] | None]:
    """Step 2b: Text-only open-question grading (never sees image)."""
    if not pending_open:
        return {}, None

    items = [
        {
            "rule_id": item["rule_id"],
            "field_ids": item["field_ids"],
            "scoring_basis": item["basis"],
            "requires_solution": item["requires_solution"],
            "ordered_factors": bool(item.get("ordered_factors", False)),
            "student_transcription": item["transcriptions"],
        }
        for item in pending_open
    ]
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
        max_tokens=4096,
    )
    expected_rids = {item["rule_id"] for item in pending_open}
    raw_judgments = _extract_judgments_dict(resp.parsed_json, expected_rids)

    out: dict[str, FieldJudgment] = {}
    for item in pending_open:
        rid = item["rule_id"]
        j = raw_judgments.get(rid, {})
        verdict = j.get("verdict", "uncertain") if isinstance(j, dict) else "uncertain"
        if verdict not in ("correct", "incorrect", "uncertain"):
            verdict = "uncertain"
        reason = str(j.get("reason", "text_grader")) if isinstance(j, dict) else "text_grader"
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
        "prompt_version": OPEN_GRADER_PROMPT_VERSION,
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
        "raw_judgments": raw_judgments,
    }
    return out, call_meta


def grade_submission(
    client: VLMClient,
    *,
    submission_id: str,
    image_path: Path,
    answer_key: dict[str, Any],
    enable_local_reread: bool = False,
    enable_blank_reread: bool = False,
    enable_thinking: bool = False,
    grader_client: VLMClient | None = None,
) -> dict[str, Any]:
    """Run full replayable grading pipeline for one student workbook page.

    Note: Per Phase 0 findings, whole-page mode (enable_local_reread=False) is default;
    if enable_local_reread=True, only short slots (integer/choice) marked incorrect or
    non-blank unclear are reread when optional display coordinates exist.
    """
    photo_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
    ak_sha256 = _sha256_json(answer_key)

    # 1. Whole-page transcription
    whole_trs, whole_meta = transcribe_page(
        client, image_path, answer_key, enable_thinking=enable_thinking
    )

    # 2. Independent grading
    judgments, pending_open = grade_deterministic(answer_key, whole_trs)
    open_judgments, open_meta = grade_open_questions_text(
        grader_client or client, pending_open, enable_thinking=enable_thinking
    )
    judgments.update(open_judgments)

    # 3. Optional local reread (restricted to integer/choice slots only, never overwrites open_question)
    reread_calls: list[dict[str, Any]] = []
    final_trs = {k: dict(v) for k, v in whole_trs.items()}
    final_judgments = dict(judgments)

    if enable_local_reread:
        rule_kind_by_fid = {fid: r["kind"] for r in answer_key["rules"] for fid in r["field_ids"]}
        changed = False
        for q in answer_key["questions"]:
            if "rel_box" not in q:
                continue
            targets = [
                f["field_id"]
                for f in q["fields"]
                if rule_kind_by_fid.get(f["field_id"]) in ("integer", "choice")
                and (
                    judgments[f["field_id"]].verdict == "incorrect"
                    or (
                        judgments[f["field_id"]].verdict == "uncertain"
                        and whole_trs[f["field_id"]]["status"] != "blank"
                    )
                )
            ]
            if not targets:
                continue
            crop_bytes = crop_question_region(image_path, q["rel_box"])
            local_prompt = (
                f"这是第 {answer_key['page']} 页大题 {q['question_id']} 的局部放大图。"
                f"请只看真实手写笔迹，原样转写以下空号：{', '.join(targets)}。"
            )
            local_resp = client.call_json(
                system_prompt=LOCAL_REREAD_SYSTEM,
                user_text=local_prompt,
                image_bytes=crop_bytes,
                enable_thinking=enable_thinking,
                temperature=0.0,
                max_tokens=1024,
            )
            local_fields = _extract_fields_dict(local_resp.parsed_json, set(targets))
            reread_calls.append(
                {
                    "question_id": q["question_id"],
                    "target_fields": targets,
                    "prompt_version": LOCAL_REREAD_PROMPT_VERSION,
                    "model": local_resp.model,
                    "input_sha256": local_resp.input_sha256,
                    "usage": asdict(local_resp.usage),
                    "fields": local_fields,
                }
            )
            for fid in targets:
                lf = local_fields.get(fid)
                if isinstance(lf, dict):
                    st = str(lf.get("status", "unclear"))
                    if st not in ("written", "blank", "unclear"):
                        st = "unclear"
                    lit = str(lf.get("literal", ""))
                    if st != final_trs[fid]["status"] or lit != final_trs[fid]["literal"]:
                        final_trs[fid] = {"status": st, "literal": lit}
                        changed = True
        if changed:
            det2, _ = grade_deterministic(answer_key, final_trs)
            for fid, jd in det2.items():
                if jd.kind in ("integer", "choice"):
                    final_judgments[fid] = jd

    # 3b. Targeted reread for blank/unclear short slots (catches missed handwriting inside diagram boxes)
    if enable_blank_reread:
        rule_by_fid_tmp = {fid: r for r in answer_key["rules"] for fid in r["field_ids"]}
        field_meta_by_id = {
            f["field_id"]: (q.get("title", ""), f.get("prompt_label", ""))
            for q in answer_key["questions"]
            for f in q["fields"]
        }
        blank_targets: list[str] = []
        for fid, jd in final_judgments.items():
            if jd.kind not in ("integer", "choice"):
                continue
            rule = rule_by_fid_tmp.get(fid, {})
            if jd.kind == "choice" and not [a for a in rule.get("accepted", []) if str(a).strip()]:
                continue
            if final_trs.get(fid, {}).get("status") in ("blank", "unclear"):
                blank_targets.append(fid)

        if 1 <= len(blank_targets) <= 8:
            lines = [
                f"第 {answer_key['page']} 页中有以下 {len(blank_targets)} 个空号在初读时被判为空白或看不清，"
                "请专门仔细检查这些空在图中的实际位置（特别是插图、小动物圆盘四周、方框、表格内的浅色铅笔手写字），"
                "仅原样转写真实手写笔迹；若确实未写则仍填 blank，绝不猜测或替学生算答案："
            ]
            for fid in blank_targets:
                qtitle, plbl = field_meta_by_id.get(fid, ("", ""))
                desc = f"{plbl}" if plbl else qtitle[:40]
                lines.append(f"- {fid}：{desc}")
            reread_resp = client.call_json(
                system_prompt=LOCAL_REREAD_SYSTEM,
                user_text="\n".join(lines),
                image_bytes=image_path.read_bytes(),
                enable_thinking=enable_thinking,
                temperature=0.0,
                max_tokens=1024,
            )
            reread_fields = _extract_fields_dict(reread_resp.parsed_json, set(blank_targets))
            reread_calls.append(
                {
                    "question_id": "blank_reread",
                    "target_fields": blank_targets,
                    "prompt_version": LOCAL_REREAD_PROMPT_VERSION,
                    "model": reread_resp.model,
                    "input_sha256": reread_resp.input_sha256,
                    "usage": asdict(reread_resp.usage),
                    "fields": reread_fields,
                }
            )
            changed_blank = False
            for fid in blank_targets:
                lf = reread_fields.get(fid)
                if isinstance(lf, dict):
                    st = str(lf.get("status", "unclear"))
                    lit = str(lf.get("literal", "")).strip()
                    if st == "written" and lit:
                        final_trs[fid] = {"status": "written", "literal": lit}
                        changed_blank = True
            if changed_blank:
                det_b, _ = grade_deterministic(answer_key, final_trs)
                for fid in blank_targets:
                    if fid in det_b:
                        final_judgments[fid] = det_b[fid]

    # 4. Structured per-field records (ready for Phase 3 analytics from day 1)
    rule_by_fid = {fid: r for r in answer_key["rules"] for fid in r["field_ids"]}
    records: dict[str, dict[str, Any]] = {}
    for fid, jd in final_judgments.items():
        rule = rule_by_fid.get(fid, {})
        tr = final_trs.get(fid, {"status": "unclear", "literal": ""})
        records[fid] = {
            "field_id": fid,
            "rule_id": jd.rule_id,
            "kind": jd.kind,
            "status": tr["status"],
            "literal": tr["literal"],
            "canonical_value": jd.canonical_value,
            "verdict": jd.verdict,
            "reason": jd.reason,
            "source": jd.source,
            "knowledge_ids": rule.get("knowledge_ids", []),
            "competency_ids": rule.get("competency_ids", []),
            "error_category": None,  # Populated in Phase 3 or teacher override
            "model": whole_meta["model"],
            "input_sha256": whole_meta["input_sha256"],
        }

    # Totals
    total_cost = whole_meta["usage"]["estimated_cost_cny"]
    total_latency_ms = whole_meta["usage"]["latency_ms"]
    if open_meta:
        total_cost += open_meta["usage"]["estimated_cost_cny"]
        total_latency_ms += open_meta["usage"]["latency_ms"]
    for rc in reread_calls:
        total_cost += rc["usage"]["estimated_cost_cny"]
        total_latency_ms += rc["usage"]["latency_ms"]

    return freeze_units({
        "schema": GRADING_RUN_SCHEMA,
        "display_questions": display_questions(answer_key),
        "submission_id": submission_id,
        "page": answer_key["page"],
        "workbook_id": answer_key.get("workbook_id", ""),
        "created_at": beijing_now_iso(),
        "frozen_inputs": {
            "photo_sha256": photo_sha256,
            "answer_key_sha256": ak_sha256,
            "model": whole_meta["model"],
            "enable_thinking": enable_thinking,
            "enable_local_reread": enable_local_reread,
            "prompt_versions": {
                "whole_page": WHOLE_PAGE_PROMPT_VERSION,
                "open_grader": OPEN_GRADER_PROMPT_VERSION,
                "local_reread": LOCAL_REREAD_PROMPT_VERSION,
            },
        },
        "calls": {
            "whole_page": whole_meta,
            "open_grader": open_meta,
            "local_rereads": reread_calls,
        },
        "totals": {
            "estimated_cost_cny": round(total_cost, 6),
            "latency_ms": total_latency_ms,
        },
        "records": records,
    }, answer_key)


def visible_field(record: dict[str, Any]) -> bool:
    """Preserve legacy blank handling. Objective runs account for every included field."""
    return record.get("status") != "blank" or record.get("source") == "objective"


def needs_teacher(record: dict[str, Any]) -> bool:
    return (visible_field(record) and record["verdict"] in ("incorrect", "uncertain")
            and record.get("review_required", True))


def build_exception_list(
    runs: list[dict[str, Any]],
    *,
    seconds_per_exception_field: float = 4.0,
) -> dict[str, Any]:
    """Aggregate grading runs into a teacher-first exception list and burden metrics.

    Teachers only review submissions with uncertain or incorrect fields; clean submissions
    are summarized without cluttering the queue.
    """
    needs_review: list[dict[str, Any]] = []
    clean_ids: list[str] = []
    total_uncertain = 0
    total_incorrect = 0
    total_blank = 0
    total_fields = 0
    review_count = 0
    objective_count = 0
    empty_count = 0
    total_cost = 0.0
    total_latency_ms = 0

    for run in runs:
        run, _ = project_units(run, {})
        sub_id = run["submission_id"]
        records = run["records"]
        objective_count += int(run.get("scope") == "objective")
        empty_count += int(not records)
        total_cost += float(run.get("totals", {}).get("estimated_cost_cny", 0.0))
        total_latency_ms += int(run.get("totals", {}).get("latency_ms", 0))

        uncertain_items = []
        incorrect_items = []
        for fid, rec in records.items():
            total_fields += 1
            if rec["status"] == "blank":
                total_blank += 1
            if not visible_field(rec):
                continue
            total_uncertain += int(rec["verdict"] == "uncertain")
            total_incorrect += int(rec["verdict"] == "incorrect")
            if not needs_teacher(rec):
                continue
            review_count += 1
            if rec["verdict"] == "uncertain":
                uncertain_items.append(
                    {
                        "field_id": fid,
                        "status": rec["status"],
                        "literal": rec["literal"],
                        "reason": rec["reason"],
                    }
                )
            elif rec["verdict"] == "incorrect":
                incorrect_items.append(
                    {
                        "field_id": fid,
                        "literal": rec["literal"],
                        "reason": rec["reason"],
                    }
                )

        if uncertain_items or incorrect_items:
            needs_review.append(
                {
                    "submission_id": sub_id,
                    "page": run["page"],
                    "uncertain_count": len(uncertain_items),
                    "incorrect_count": len(incorrect_items),
                    "uncertain_fields": uncertain_items,
                    "incorrect_fields": incorrect_items,
                }
            )
        elif (records and not has_omissions(run)
              and all(not visible_field(r) or r["verdict"] == "correct" for r in records.values())):
            clean_ids.append(sub_id)

    n = len(runs)
    avg_exceptions = review_count / n if n else 0.0
    est_40_min = (avg_exceptions * 40 * seconds_per_exception_field) / 60.0

    return {
        "teacher_burden_metrics": {
            "total_submissions": n,
            "objective_submissions": objective_count,
            "ungraded_submissions": empty_count,
            "review_fields": review_count,
            "clean_submissions": len(clean_ids),
            "submissions_needing_review": len(needs_review),
            "total_fields": total_fields,
            "total_blank_fields": total_blank,
            "total_uncertain_fields": total_uncertain,
            "total_incorrect_fields": total_incorrect,
            "avg_uncertain_fields_per_submission": round(total_uncertain / n, 3) if n else 0.0,
            "avg_exception_fields_per_submission": round(avg_exceptions, 3),
            "estimated_class_40_review_minutes": round(est_40_min, 2),
            "assumption": f"{seconds_per_exception_field:.1f}s per field awaiting teacher review, 40 students/class",
            "total_cost_cny": round(total_cost, 4),
            "avg_cost_per_page_cny": round(total_cost / n, 4) if n else 0.0,
            "avg_latency_per_page_s": round((total_latency_ms / n) / 1000.0, 2) if n else 0.0,
        },
        "clean_submission_ids": clean_ids,
        "needs_review": sorted(
            needs_review,
            key=lambda x: (-x["uncertain_count"], -x["incorrect_count"], x["submission_id"]),
        ),
    }

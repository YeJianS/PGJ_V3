"""Independent grading module: deterministic rules + text-only open-question grading."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .answer_key import default_ordered_factors
from .answer_scope import disputed_estimate, estimate_number, estimate_unit
from .canonical import (
    matches_choice_symbol,
    matches_unit_choice,
    matches_with_pinyin,
    normalize_choice_answer,
    parse_integer_answer,
    parse_quantity_answer,
    resolve_unit_spec,
    spelling,
)

GRADE_TWO_CONVENTIONS = (
    "小学二年级数学作业判分惯例（以下惯例优先级高于 scoring_basis 中的过严字样，如“须写答语”、封闭列式白名单或对对称图形禁止行列互换）：\n"
    "1. 不强制写“答”字、完整答句或文字解释理由：只要学生写出正确且符合题意的算式、计算结果和必要单位，"
    "省略整段“答：……”或未写文字说明（例如用 5-1=4 已体现“最少”思路），绝不能判 incorrect 或 uncertain！"
    "但若题目本身要求回答具体项目/选择/次数且学生确实漏答了关键结论（如答句写到“玩了”却漏写次数），仍须判 incorrect。\n"
    "2. 单位宽容规则：单位或答句中用拼音代替不会写的汉字不扣分；非单位换算题中，同义或手写/转写易混量词（如“盆”与“盒”、“盒”与“个”）只要算式与结果完全正确，不因单个量词字形差异判错。\n"
    "3. 允许合理的等价解法（前提是最终结果与数量关系完全正确）：scoring_basis 中的列式只是常见示例而非封闭白名单，对于看图计数、分区域/平移重排、分步心算等开放应用题，"
    "只要最终数值结果与标准答案完全一致、且学生的分区/平移算式合理可行（例如花盆图用 7×2+8×2=30、12×2+3×2=30、6×4+6=30、6×5=30、5×6=30、7×6-12=30、6×7-12=30、3×5-3=12 等），必须判 correct；"
    "绝不能把最终结果错误（如应得18却算出20）或包含错误/无关中间算式的作答当成等价解法！\n"
    "4. 因数顺序（如 a×b 与 b×a）：当规则字段 ordered_factors 为 true，或 scoring_basis 中明确写明“每份数在前”“每份数×份数”等顺序要求时，"
    "对单价×数量、每份数×份数明确不对称的情境（如每瓶8元买3瓶须写 8×3、每次9元玩2次须写 9×2、每组3个有4组须写 3×4），写反（如 2×9=18）必须判 incorrect；"
    "但对于行列对称的方阵/图形计数（如 6行×7列 与 7列×6行，或 5组×6个 与 6组×5个），按行看或按列看皆可，不得判反。\n"
    "5. 真错必须拦截：算式计算错误（如 16÷3=6、27÷9=3、7×2+8×2=32、6×4=24 后又写 24-2=22）、数量关系/题意错误（如本应求 18÷6=3 却写 48-18=30、买3瓶却减优惠）、"
    "结果错误、或漏掉题目要求的其中一步关键计算/结论，必须判 incorrect。严禁脑补学生未写出的正确算式，也严禁把错误算式或无关字词自行圆成正确。需要列式但完全没有算式绝不能判 correct。\n"
    "6. 若转写内容为空、明显残缺或确实无法判断是否符合题意，判 uncertain。"
)


def _basis_requires_ordered_factors(basis: str) -> bool:
    return any(kw in basis for kw in ("每份数在前", "每份数×份数", "单价×数量"))


@dataclass(frozen=True)
class FieldJudgment:
    field_id: str
    rule_id: str
    kind: str
    verdict: str  # "correct" | "incorrect" | "uncertain"
    reason: str
    source: str  # "deterministic" | "text_grader" | "blank_or_unclear"
    canonical_value: str | None = None


def grade_deterministic(
    answer_key: dict[str, Any],
    transcriptions: dict[str, dict[str, Any]],
) -> tuple[dict[str, FieldJudgment], list[dict[str, Any]]]:
    """Grade integer and choice rules deterministically; return pending open_question rules."""
    judgments: dict[str, FieldJudgment] = {}
    pending_open: list[dict[str, Any]] = []
    questions = answer_key.get("questions", []) if answer_key.get("status") == "teacher_approved" else []
    fields = {f["field_id"]: f for q in questions for f in q["fields"]}

    for rule in answer_key["rules"]:
        rule_id = rule["rule_id"]
        kind = rule["kind"]
        fids = rule["field_ids"]

        if kind == "skip":
            continue

        if kind == "integer":
            assert len(fids) == 1, f"Expected single field_id for integer rule {rule_id}"
            fid = fids[0]
            tr = transcriptions.get(fid, {"status": "unclear", "literal": ""})
            expected_unit = str(rule.get("unit") or "").strip()
            if expected_unit:
                parsed_q = parse_quantity_answer(
                    tr.get("status", "unclear"),
                    str(tr.get("literal", "")),
                    expected_unit,
                )
                if parsed_q.state in ("blank", "unclear"):
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="uncertain",
                        reason=parsed_q.state,
                        source="blank_or_unclear",
                    )
                elif parsed_q.state in ("missing_unit", "wrong_unit"):
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="incorrect",
                        reason=f"{parsed_q.state}:{parsed_q.normalized_text}",
                        source="deterministic",
                        canonical_value=parsed_q.normalized_text,
                    )
                elif parsed_q.state == "quantity" and parsed_q.base_value is not None:
                    exp_spec = resolve_unit_spec(expected_unit, allow_pinyin=False)
                    factor = Decimal(exp_spec.factor) if exp_spec is not None else Decimal(1)
                    emin = rule.get("expected_min")
                    emax = rule.get("expected_max")
                    if (
                        isinstance(emin, int)
                        and not isinstance(emin, bool)
                        and isinstance(emax, int)
                        and not isinstance(emax, bool)
                        and emin <= emax
                    ):
                        ok = Decimal(emin) * factor <= parsed_q.base_value <= Decimal(emax) * factor
                        reason = (
                            f"quantity_in_range_{emin}_{emax}_{expected_unit}"
                            if ok
                            else f"expected_{emin}_{emax}{expected_unit}_got_{parsed_q.normalized_text}"
                        )
                    else:
                        expected = int(rule["expected"])
                        ok = parsed_q.base_value == Decimal(expected) * factor
                        reason = (
                            "exact_quantity_match"
                            if ok
                            else f"expected_{expected}{expected_unit}_got_{parsed_q.normalized_text}"
                        )
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct" if ok else "incorrect",
                        reason=reason,
                        source="deterministic",
                        canonical_value=parsed_q.normalized_text,
                    )
                else:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="uncertain",
                        reason=f"unparsed_quantity:{parsed_q.normalized_text}",
                        source="deterministic",
                        canonical_value=parsed_q.normalized_text,
                    )
                continue

            original = str(tr.get("literal", ""))
            unit = estimate_unit(rule, fields[fid]) if fid in fields else None
            literal = estimate_number(original, unit) if unit else original
            parsed = parse_integer_answer(tr.get("status", "unclear"), literal)
            if parsed.state in ("blank", "unclear"):
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="uncertain",
                    reason=parsed.state,
                    source="blank_or_unclear",
                )
            elif parsed.state == "integer":
                emin = rule.get("expected_min")
                emax = rule.get("expected_max")
                if (
                    isinstance(emin, int)
                    and not isinstance(emin, bool)
                    and isinstance(emax, int)
                    and not isinstance(emax, bool)
                    and emin <= emax
                ):
                    ok = emin <= int(parsed.value) <= emax
                    reason = (
                        f"integer_in_range_{emin}_{emax}"
                        if ok
                        else f"expected_{emin}_{emax}_got_{parsed.value}"
                    )
                else:
                    expected = int(rule["expected"])
                    ok = parsed.value == expected
                    reason = "exact_integer_match" if ok else f"expected_{expected}_got_{parsed.value}"
                verdict = "correct" if ok else "incorrect"
                if not ok and literal != original and disputed_estimate(rule, fields[fid], literal):
                    verdict, reason = "uncertain", "measurement_policy"
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict=verdict,
                    reason=reason,
                    source="deterministic",
                    canonical_value=parsed.normalized_text,
                )
            else:
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="uncertain",
                    reason=f"unparsed_integer:{parsed.normalized_text}",
                    source="deterministic",
                    canonical_value=parsed.normalized_text,
                )

        elif kind == "choice":
            assert len(fids) == 1, f"Expected single field_id for choice rule {rule_id}"
            fid = fids[0]
            tr = transcriptions.get(fid, {"status": "unclear", "literal": ""})
            state, text = normalize_choice_answer(tr.get("status", "unclear"), str(tr.get("literal", "")))
            accepted = {spelling(str(a)) for a in rule.get("accepted", []) if str(a).strip()}
            # Empty accepted list means this checkbox/slot is expected to remain blank (not ticked)
            if not accepted:
                if state == "blank":
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct",
                        reason="expected_blank_match",
                        source="deterministic",
                        canonical_value="",
                    )
                elif state == "unclear":
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="uncertain",
                        reason="unclear",
                        source="blank_or_unclear",
                    )
                else:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="incorrect",
                        reason=f"expected_blank_got:{text}",
                        source="deterministic",
                        canonical_value=text,
                    )
            elif state in ("blank", "unclear"):
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="uncertain",
                    reason=state,
                    source="blank_or_unclear",
                )
            else:
                known = {spelling(str(k)) for k in rule.get("known", [])}
                sp = spelling(text)
                if sp in accepted:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct",
                        reason="choice_match",
                        source="deterministic",
                        canonical_value=text,
                    )
                elif matches_choice_symbol(text, accepted):
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct",
                        reason="choice_symbol_match",
                        source="deterministic",
                        canonical_value=text,
                    )
                elif any(matches_with_pinyin(text, str(a)) for a in rule.get("accepted", []) if str(a).strip()):
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct",
                        reason="choice_pinyin_match",
                        source="deterministic",
                        canonical_value=text,
                    )
                elif matches_unit_choice(text, [str(a) for a in rule.get("accepted", []) if str(a).strip()]):
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="correct",
                        reason="choice_unit_match",
                        source="deterministic",
                        canonical_value=text,
                    )
                elif known and sp not in known:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="incorrect",
                        reason=f"choice_mismatch:{text}",
                        source="deterministic",
                        canonical_value=text,
                    )
                else:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="incorrect",
                        reason=f"choice_mismatch:{text}",
                        source="deterministic",
                        canonical_value=text,
                    )

        elif kind == "open_question":
            field_trs = {
                fid: transcriptions.get(fid, {"status": "unclear", "literal": ""})
                for fid in fids
            }
            statuses = [str(v.get("status", "unclear")) for v in field_trs.values()]
            if any(s in ("blank", "unclear") for s in statuses):
                for fid in fids:
                    judgments[fid] = FieldJudgment(
                        field_id=fid,
                        rule_id=rule_id,
                        kind=kind,
                        verdict="uncertain",
                        reason=f"open_field_{field_trs[fid].get('status', 'unclear')}",
                        source="blank_or_unclear",
                    )
            else:
                req_sol = bool(rule.get("requires_solution", False))
                basis_text = str(rule.get("basis", ""))
                ord_fac = (
                    bool(rule["ordered_factors"])
                    if "ordered_factors" in rule
                    else (
                        default_ordered_factors(answer_key, requires_solution=req_sol)
                        or _basis_requires_ordered_factors(basis_text)
                    )
                )
                pending_open.append(
                    {
                        "rule_id": rule_id,
                        "field_ids": fids,
                        "basis": rule.get("basis", ""),
                        "requires_solution": req_sol,
                        "ordered_factors": ord_fac,
                        "transcriptions": {
                            fid: str(field_trs[fid].get("literal", "")).strip() for fid in fids
                        },
                    }
                )
        else:
            for fid in fids:
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="uncertain",
                    reason=f"unsupported_rule_kind:{kind}",
                    source="deterministic",
                )

    return judgments, pending_open

"""Independent grading module: deterministic rules + text-only open-question grading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .answer_key import default_ordered_factors
from .canonical import normalize_choice_answer, parse_integer_answer, spelling

GRADE_TWO_CONVENTIONS = (
    "小学二年级数学作业判分惯例（以下惯例优先级高于 scoring_basis 中的“须写答语/并写答语”字样）：\n"
    "1. 不强制写“答”字或完整答句：只要学生写出正确且符合题意的算式、计算结果和必要单位，"
    "省略整段“答：……”不能判错——即使 scoring_basis 中写有“须写出算式、计算过程和答语”或“并写答语”，也必须按本惯例执行，绝不能因缺答句判 incorrect！"
    "但若题目本身要求回答具体项目/选择/次数且学生确实漏答了关键结论，仍须按要求核对。\n"
    "2. 数学单位或答句中用拼音代替不会写的汉字（如用拼音写单位或项目名）不扣分。\n"
    "3. 因数顺序（如 a×b 与 b×a）：当规则字段 ordered_factors 为 true 或 scoring_basis 中明确要求“每份数在前”时，"
    "必须严格执行“每份数×份数”，乘法因数顺序写反判 incorrect；当 ordered_factors 为 false 且 scoring_basis 未作要求时，不苛求因数顺序。\n"
    "4. 算式计算错误（如 16÷3=6、27÷9=3）、数量关系/题意错误（如 48-18=30元）、或漏掉题目要求的其中一问/关键结论，必须判 incorrect。"
    "若题目需要列式计算但学生转写中完全没有算式（例如只有答句），绝不能判 correct（须判 incorrect 或 uncertain）。\n"
    "5. 若转写内容明显不完整、含糊或无法判断是否符合题意，判 uncertain。"
)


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

    for rule in answer_key["rules"]:
        rule_id = rule["rule_id"]
        kind = rule["kind"]
        fids = rule["field_ids"]

        if kind == "integer":
            assert len(fids) == 1, f"Expected single field_id for integer rule {rule_id}"
            fid = fids[0]
            tr = transcriptions.get(fid, {"status": "unclear", "literal": ""})
            parsed = parse_integer_answer(tr.get("status", "unclear"), str(tr.get("literal", "")))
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
                expected = int(rule["expected"])
                ok = parsed.value == expected
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="correct" if ok else "incorrect",
                    reason="exact_integer_match" if ok else f"expected_{expected}_got_{parsed.value}",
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
            if state in ("blank", "unclear"):
                judgments[fid] = FieldJudgment(
                    field_id=fid,
                    rule_id=rule_id,
                    kind=kind,
                    verdict="uncertain",
                    reason=state,
                    source="blank_or_unclear",
                )
            else:
                accepted = {spelling(str(a)) for a in rule.get("accepted", [])}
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
                elif known and sp not in known:
                    # Unknown choice text: could still be wrong or misread; mark incorrect only if clearly different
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
                ord_fac = (
                    bool(rule["ordered_factors"])
                    if "ordered_factors" in rule
                    else default_ordered_factors(answer_key, requires_solution=req_sol)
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

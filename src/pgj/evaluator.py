"""Benchmark evaluation aligned with legacy benchmark.py definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .canonical import spelling


@dataclass(frozen=True)
class FieldEvalRow:
    case: str
    page: int
    field_id: str
    gold_status: str
    gold_verdict: str | None
    gold_literal: str
    exact_literal: bool
    pred_status: str
    pred_literal: str
    pred_verdict: str
    wrong_verdict: bool
    wrong_literal: bool
    guard: list[str] | None
    guard_passed: bool | None
    baseline_verdict: str | None


def evaluate_field(
    *,
    case: str,
    page: int,
    field_id: str,
    gold: dict[str, Any],
    pred_transcription: dict[str, Any],
    pred_verdict: str,
    guard: list[str] | None = None,
    baseline_verdict: str | None = None,
    canonical_value: str | None = None,
) -> FieldEvalRow:
    gold_status = gold["status"]
    gold_verdict = gold["verdict"]
    gold_literal = str(gold.get("literal", ""))
    exact_literal = bool(gold.get("exact_literal", False))

    pred_status = str(pred_transcription.get("status", "unclear"))
    pred_literal = str(pred_transcription.get("literal", ""))

    decided = pred_verdict != "uncertain"
    exact_checked = gold_status == "written" and exact_literal and decided
    raw_mismatch = exact_checked and spelling(pred_literal) != spelling(gold_literal)
    wrong_literal = raw_mismatch and (
        canonical_value is None or spelling(canonical_value) != spelling(gold_literal)
    )
    wrong_verdict = decided and gold_verdict is not None and gold_verdict != pred_verdict
    guard_passed = (
        (pred_verdict in guard and not (wrong_literal or wrong_verdict))
        if guard is not None
        else None
    )

    return FieldEvalRow(
        case=case,
        page=page,
        field_id=field_id,
        gold_status=gold_status,
        gold_verdict=gold_verdict,
        gold_literal=gold_literal,
        exact_literal=exact_literal,
        pred_status=pred_status,
        pred_literal=pred_literal,
        pred_verdict=pred_verdict,
        wrong_verdict=wrong_verdict,
        wrong_literal=wrong_literal,
        guard=guard,
        guard_passed=guard_passed,
        baseline_verdict=baseline_verdict,
    )


def summarize_metrics(rows: list[FieldEvalRow]) -> dict[str, Any]:
    written = [r for r in rows if r.gold_status == "written"]
    judged = [r for r in written if r.pred_verdict != "uncertain"]
    errors = sum(1 for r in judged if r.wrong_verdict or r.wrong_literal)
    wrong_verdicts = sum(1 for r in judged if r.wrong_verdict)
    wrong_literals = sum(1 for r in judged if r.wrong_literal)
    exact_checked = sum(1 for r in judged if r.exact_literal)
    literal_correct = exact_checked - wrong_literals

    guards = [r for r in rows if r.guard is not None]
    guards_failed = [f"{r.case}:{r.field_id}" for r in guards if r.guard_passed is False]

    added = sum(
        1 for r in written if r.baseline_verdict == "uncertain" and r.pred_verdict != "uncertain"
    )
    lost = sum(
        1 for r in written if r.baseline_verdict in ("correct", "incorrect") and r.pred_verdict == "uncertain"
    )
    reversed_cnt = sum(
        1
        for r in written
        if r.baseline_verdict in ("correct", "incorrect")
        and r.pred_verdict in ("correct", "incorrect")
        and r.pred_verdict != r.baseline_verdict
    )

    def rate(num: int, den: int) -> dict[str, Any]:
        return {
            "numerator": num,
            "denominator": den,
            "fraction": round(num / den, 6) if den else None,
        }

    return {
        "photos": len({r.case for r in rows}),
        "total_fields": len(rows),
        "decision_rate": rate(len(judged), len(written)),
        "confirmed_error_rate": rate(errors, len(judged)),
        "literal_accuracy": rate(literal_correct, exact_checked),
        "wrong_verdicts": wrong_verdicts,
        "wrong_literals": wrong_literals,
        "blanks": sum(1 for r in rows if r.gold_status == "blank"),
        "blanks_graded": sum(
            1 for r in rows if r.gold_status == "blank" and r.pred_verdict != "uncertain"
        ),
        "guards_checked": len(guards),
        "guards_failed": guards_failed,
        "vs_baseline": {
            "added": added,
            "lost": lost,
            "reversed": reversed_cnt,
        },
    }

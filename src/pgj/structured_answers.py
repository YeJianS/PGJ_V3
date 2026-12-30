"""One answer-free view for whole equations and related responses on the same sheet."""

from __future__ import annotations

import re
from collections import Counter

from . import (
    arithmetic_rows,
    fact_family,
    formula_pairs,
    multi_answers,
    number_relations,
    reasoning_answers,
    worked_math,
)
from . import written_equations as equations
from .answer_scope import uses_written_view
from .canonical import normalize_text
from .collector_feedback import question_numbers
from .extra_equations import normalize_extra_reading
from .linked_readings import verified_links

VERSION = "structured-responses-v1"
ROW_VERSION = "structured-responses-v2"
VERSIONS = (VERSION, ROW_VERSION)


def rules(key: dict) -> list[dict]:
    return [r for r in key["rules"] if uses_written_view(r)]


def field_ids(key: dict) -> list[str]:
    return [fid for r in rules(key) for fid in r["field_ids"]]


def version(key: dict) -> str:
    if any(r["kind"] == arithmetic_rows.KIND and r.get("row_context") for r in rules(key)):
        return ROW_VERSION
    return (VERSION if any(r["kind"] != equations.KIND or r.get("position_hint") for r in rules(key))
            else equations.VERSION)


def prompt(key: dict, *, legacy: bool = False) -> tuple[str, list[str]]:
    """No examples, scoring basis or previous readings, including for multi-field rules."""
    text, ids = equations.written_prompt(key)
    extra = [r for r in rules(key) if r["kind"] != equations.KIND]
    if not extra:
        return text, ids
    lines = [text] if ids else []
    lines.append("以下每个空号单独抄写。原样保留不同答案和空缺，不要凑数、补算、调整顺序或改写。")
    fields = {f["field_id"]: f for q in key["questions"] for f in q["fields"]}
    numbers = question_numbers(key["questions"], {})
    for r in extra:
        fids = r["field_ids"]
        if r["kind"] == formula_pairs.KIND:
            hints = formula_pairs.formula_hints(r)
        elif r["kind"] in (fact_family.KIND, arithmetic_rows.KIND):
            hints = r["position_hints"]
            if r["kind"] == arithmetic_rows.KIND and not legacy:
                hints = [r["row_context"] + hint for hint in hints]
        elif r["kind"] == worked_math.KIND:
            hints = r.get("position_hints") or [r["position_hint"]]
            hints = [hint if hint.endswith("。") else hint + "。抄全部手写内容，保留算式、单位、文字结论，分行用换行符。"
                     for hint in hints]
        elif r.get("extra_choice") == "fraction":
            hints = ["只抄手写分数或完整计算，用斜杠分隔分子和分母。不得化简、约分或补写。"]
        elif r.get("extra_choice") == "divisors":
            hints = ["平均分成几大块的括号，抄实际手写的数字。"]
        elif r["kind"] == number_relations.KIND:
            hints = [fields[fid]["prompt_label"] + "。完整抄该空的数字和手写运算符，不抄空外印刷的算式。"
                     for fid in fids]
        else:
            hints = [fields[fid]["prompt_label"] + "，只抄该空手写数字" for fid in fids]
        for fid, hint in zip(fids, hints, strict=True):
            ids.append(fid)
            lines.append(f"{fid} 第{numbers[fid]}大题，{hint}")
    return "\n".join(lines), ids


def expand_call(call: dict, key: dict) -> dict:
    expanded = equations.expand_call(call, equations.equation_rules(key))
    for rule in rules(key):
        if rule["kind"] != equations.KIND:
            for fid in rule["field_ids"]:
                if fid in call["readings"]:
                    expanded["readings"][fid] = call["readings"][fid]
    return {**expanded, "field_ids": field_ids(key)}


def _normalize(raw: dict, rule: dict) -> str | None:
    if not raw or raw.get("correction") or raw["status"] == "unclear":
        return None
    if raw["status"] == "blank":
        return ""
    literal = raw["literal"]
    if rule["kind"] == worked_math.KIND:
        return worked_math.normalize_lines(literal) or None
    if rule.get("extra_choice"):
        return normalize_extra_reading(literal, rule)
    text = normalize_text(literal.strip(), math=False)
    if rule["kind"] == formula_pairs.KIND:
        return text or None
    if rule.get("relation", {}).get("op") == "product" and not rule["relation"].get("peers"):
        product = re.fullmatch(r"([1-9][0-9]{0,2})[×xX*]([1-9][0-9]{0,2})", text)
        if product:
            return "×".join(product.groups())
    return text if re.fullmatch(r"0|[1-9][0-9]{0,5}", text) else None


def _consensus(rule: dict, calls: list[dict]) -> tuple[dict, dict, str]:
    fids = rule["field_ids"]
    if (len(calls) != 3 or any(c.get("error") == "EvidenceMismatch" for c in calls)
            or len({c["model"] for c in calls}) != 3
            or len({c.get("returned_model") or c["model"] for c in calls}) != 3):
        return {}, {}, "duplicate_reader"
    seen = []
    for call in calls:
        raw = [call["readings"].get(f, {}) for f in fids]
        if any(r.get("correction") for r in raw):
            return {}, {}, "correction"
        values = tuple(_normalize(r, rule) for r in raw)
        if any(v is None and r.get("status") == "written" for v, r in zip(values, raw)):
            return {}, {}, "check_solution"
        seen.append(values)
    # Require two complete matching transcriptions from the same readers. An
    # incomplete third may neither contradict those readings nor repair them.
    counts = Counter(t for t in seen if None not in t)
    candidates = [t for t, n in counts.items() if n >= 2]
    if not candidates:
        return {}, {}, "page_conflict"
    candidate = candidates[0]
    if any(a is not None and a != b for t in seen for a, b in zip(t, candidate)):
        return {}, {}, "page_conflict"
    return dict(zip(fids, candidate, strict=True)), calls[seen.index(candidate)], (
        "unanimous" if counts[candidate] == 3 else "consensus"
    )


def _judge(rule: dict, values: list, accepted: dict) -> tuple[str, str]:
    if rule["kind"] == number_relations.KIND:
        if any("×" in v for v in values):
            if rule["relation"]["op"] != "product" or rule["relation"].get("peers"):
                return "uncertain", "relation_incomplete"
            def as_number(value: str) -> str:
                if "×" not in value:
                    return value
                a, b = value.split("×")
                return str(int(a) * int(b))
            return number_relations.grade_relation(rule, [as_number(v) for v in values])
        return number_relations.grade_relation(rule, values, readings=accepted)
    if rule["kind"] == formula_pairs.KIND:
        return formula_pairs.grade_formula(rule, values)
    if not values[0]:
        return "uncertain", "required_blank"
    if rule.get("extra_choice"):
        good = values[0] in rule["accepted"]
    elif rule.get("independent_number"):
        good = int(values[0]) == rule["expected"]
    else:
        raise ValueError("缺少可复核的批改条件")
    return ("correct", "value_match") if good else ("incorrect", "value_mismatch")


def _solutions(rule: dict, values: list[str], records: dict) -> list[tuple[str, str]]:
    if "" in values:
        return [("uncertain", "required_blank" if not v else "relation_incomplete") for v in values]
    if rule.get("multi_answer"):
        return multi_answers.judge(rule, values)
    if rule.get("reasoning"):
        return [reasoning_answers.judge(rule, values[0])]
    return [worked_math.judge(rule, values[0], records)]


def _response(raw: dict | None) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("correction"):
        return ""
    if raw.get("status") == "unclear" and not raw.get("literal"):
        return None
    text = raw.get("literal")
    if raw.get("status") != "written" or not isinstance(text, str):
        return ""
    return worked_math.normalize_lines(text)


def grade(key: dict, calls: list[dict], records: dict | None = None) -> dict:
    output = equations.grade_rows(key, calls)
    extra = [r for r in rules(key) if r["kind"] != equations.KIND]
    evidence = [(i, c) for i, c in enumerate(calls) if c["view"] == equations.KIND and not c.get("superseded")]
    agreed = {}
    groups = []
    for r in extra:
        related = r["field_ids"]
        if r["kind"] == fact_family.KIND:
            related = [fid for index, fid in enumerate(r["family_ids"]) if index != 2]
        elif r.get("relation", {}).get("op") == "product_pairs":
            related = r["relation"]["fields"]
        relevant = [(i, c) for i, c in evidence if set(related) <= set(c["field_ids"])]
        values, source, status = _consensus({**r, "field_ids": related}, [c for _, c in relevant])
        values = {fid: values[fid] for fid in r["field_ids"] if fid in values}
        agreed.update(values)
        groups.append((r, relevant, values, source, status))
    for rule, rows, values, source, status in groups:
        required = rule.get("required_numbers")
        linked = rule.get("family_ids") or ([*required, *rule["field_ids"]] if required else [])
        if rule["kind"] == arithmetic_rows.KIND:
            linked = rule["field_ids"]
            judgments = (arithmetic_rows.judge(rule, list(values.values())) if values
                         else [("uncertain", status)] * len(linked))
        elif values and rule["kind"] == fact_family.KIND:
            product = rule["family_ids"][2]
            anchor = (records or {}).get(product, {})
            literal = fact_family.verified_product(rule, calls, anchor)
            judgments = fact_family.judge(rule, {**agreed, product: literal})
        elif values and required and not verified_links(required, set(values), calls, records or {}, _response):
            judgments = [("uncertain", "relation_incomplete")] * len(values)
        elif values and rule["kind"] == worked_math.KIND:
            judgments = _solutions(rule, list(values.values()), records or {})
        else:
            decision = _judge(rule, list(values.values()), agreed) if values else ("uncertain", status)
            judgments = [decision] * len(rule["field_ids"])
        for fid, (verdict, reason) in zip(rule["field_ids"], judgments, strict=True):
            if verdict == "incorrect" and status != "unanimous":
                verdict, reason = "uncertain", "wrong_needs_confirmation"
            raw = source.get("readings", {}).get(fid, {"literal": "", "status": "unclear"})
            if raw["status"] == "blank":
                verdict, reason = "uncertain", "required_blank"
            output[fid] = {
                "field_id": fid, "rule_id": rule["rule_id"], "kind": (
                    rule["kind"] if rule["kind"] in ("integer", "choice") else "open_question"
                ),
                **raw, "canonical_value": values.get(fid) or None, "verdict": verdict,
                "reason": reason, "source": "objective", "method": "structured_response",
                **({"linked_fields": linked} if linked else {}),
                "review_required": verdict != "correct", "required_blank": raw["status"] == "blank",
                "model": source.get("model"), "input_sha256": source.get("input_sha256"),
                "knowledge_ids": rule.get("knowledge_ids", []),
                "competency_ids": rule.get("competency_ids", []), "error_category": None,
                "readings": [{"call": i, **c["readings"][fid]} for i, c in rows if fid in c["readings"]],
            }
    return output

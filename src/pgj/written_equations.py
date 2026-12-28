"""Read whole equations before judging them. Never assemble a row from separate votes."""

from __future__ import annotations

import re
import unicodedata

from . import compound_rows
from .canonical import matches_with_pinyin, resolve_unit_spec
from .collector_feedback import question_numbers

VERSION = "written-equations-v1"
KIND = "written_equation"

_NUMBER = r"(?:0|[1-9][0-9]{0,4})"
_BINARY = re.compile(rf"({_NUMBER})([+×÷-])({_NUMBER})=({_NUMBER})")
_ADD = re.compile(rf"{_NUMBER}(?:\+{_NUMBER}){{2,15}}={_NUMBER}")
_UNIT = re.compile(r"(?<=[0-9])\(?([a-zA-Z\u00c0-\u024f\u4e00-\u9fff]{1,10})\)?$")
_OPS = str.maketrans("xX*✕−﹣/", "××××--÷")
_IN_CIRCLE = str.maketrans("⊗⊕⊖⊘⨸", "×+-÷÷")


def equation_rules(key: dict) -> list[dict]:
    return [r for r in key["rules"] if r["kind"] == KIND]


def written_prompt(key: dict) -> tuple[str, list[str]]:
    """One transcription per row, identified by its first field. Keep the rubric private."""
    rules = {r["field_ids"][0]: r for r in equation_rules(key)}
    numbers = question_numbers(key["questions"], {})
    lines = [
        "只抄指定位置的手写算式。每条横线或一排方框作为一整行，用所列空号输出一个 literal。"
        "先看等号右边实际写的数字和单位，再逐笔从左到右核对。保留原来的数、顺序、运算符、等号、结果。"
        "横线上的手写单位和括号也要原样抄，尤其核对单位汉字和字母，没写绝不补。"
        "方框行抄成完整等式，包含印刷等号，圆圈内只抄手写运算符，不抄方框、圆圈和印好的单位。"
        "不要抄上方文字里的括号答案。某一格空缺用□占位，看不清的字符用?，整行没写才标 blank。"
        "不根据题意推算，不纠正错误或交换左右数字。注意区分减号和除号。"
    ]
    ids = []
    for q in key["questions"]:
        fields = q["fields"]
        for i, field in enumerate(fields):
            fid = field["field_id"]
            if fid not in rules:
                continue
            ids.append(fid)
            rule = rules[fid]
            label = unicodedata.normalize("NFKC", field.get("prompt_label", ""))
            sub = re.search(r"\(([0-9]{1,2})\)", label)
            if len(rule["field_ids"]) == 6:
                where = "方框与圆圈组成的算式行（□○□○□=□，两个运算符都要抄）"
            elif len(rule["field_ids"]) == 4:
                where = "方框与圆圈组成的算式行"
            elif rule.get("require_answer"):
                where = "完整手写算式和答语，保留“答”和后面的文字，没写不补"
            else:
                where = "完整手写算式"
            if rule.get("position_hint"):
                position = rule["position_hint"]
            elif sub:
                position = f"小题（{sub[1]}）"
            elif len(rule["field_ids"]) == 1 and isinstance(q.get("layout_cols"), int) and q["layout_cols"] > 1:
                row, col = divmod(i, q["layout_cols"])
                position = f"从上到下第{row+1}行，从左到右第{col+1}列"
            else:
                position = f"按先行后列顺序的第{i+1}个作答位起"
            lines.append(f"{fid} 第{numbers[fid]}大题，{position}，{where}")
    return "\n".join(lines), ids


def _compact(text: str) -> str:
    # NFKC would also turn superscripts or circled digits into ordinary operands.
    text = "".join(chr(ord(c) - 0xFEE0) if "！" <= c <= "～" else c
                   for c in unicodedata.normalize("NFC", text)).strip()
    if re.search(r"[0-9]\s+[0-9]", text):
        return text  # Two separated numbers are not a single result.
    return re.sub(r"\s+", "", text).translate(_OPS)


def _unit_name(raw: str) -> str:
    spec = resolve_unit_spec(raw)
    if spec:
        return spec.canonical_cn
    return "".join(c for c in unicodedata.normalize("NFD", raw.lower()) if not unicodedata.combining(c))


def _parts(literal: str) -> tuple[str, str]:
    text = _compact(literal)
    suffix = _UNIT.search(text)
    if not suffix:
        return text, ""
    return text[:suffix.start()], _unit_name(suffix[1])


def _tokens(text: str) -> tuple[str, ...] | None:
    match = _BINARY.fullmatch(text)
    return match.groups() if match else None


def _value(raw: dict, rule: dict) -> tuple[str, str] | None:
    if not raw or raw.get("correction") or raw["status"] == "unclear":
        return None
    if raw["status"] == "blank":
        return "", ""
    literal = raw["literal"]
    if rule.get("require_answer"):
        sample = _compact(rule.get("answer_sample") or "")
        full = _compact(literal)
        if not sample or not full.endswith(sample):
            return full + "?", ""
        literal = full[:-len(sample)]
    expr, unit = _parts(literal)
    if len(rule["field_ids"]) in (4, 6):
        expr = expr.translate(_IN_CIRCLE)
    # Some readers include the unit already printed beside the last box.
    if unit and rule.get("printed_unit") and unit == _unit_name(rule["printed_unit"]):
        unit = ""
    return expr, unit


def expand_call(call: dict, rules: list[dict]) -> dict:
    """Retain the original row responses and index evidence by every original field."""
    row_reads = call["readings"]
    fields = {}
    for rule in rules:
        ids = rule["field_ids"]
        raw = row_reads.get(ids[0])
        if not raw:
            continue
        if len(ids) == 1:
            fields[ids[0]] = raw
        elif raw["status"] != "written":
            fields.update((fid, raw) for fid in ids)
        else:
            parts = _value(raw, rule)
            tokenize = compound_rows.tokens if len(ids) == 6 else _tokens
            tokens = tokenize(parts[0]) if parts and not parts[1] else None
            for idx, fid in enumerate(ids):
                fields[fid] = {
                    "status": "written" if tokens else "unclear",
                    "literal": tokens[idx] if tokens else "",
                    **({"correction": raw["correction"]} if raw.get("correction") else {}),
                }
    return {**call, "field_ids": [fid for r in rules for fid in r["field_ids"]],
            "row_readings": row_reads, "readings": fields}


def _variants(rule: dict) -> list[str]:
    examples = list(rule["equation_examples"])
    first = _tokens(examples[0])
    if first is None:
        return examples
    left, op, right, result = first
    if op == "+" or (op == "×" and not rule["ordered_factors"]):
        examples.append(f"{right}{op}{left}={result}")
    # A one-operator box can express two equal groups as an addition. Do not
    # change the requested operation in an explicitly multiplication-only task.
    if len(rule["field_ids"]) == 4 and op == "×" and right == "2":
        examples.append(f"{left}+{left}={result}")
    return list(dict.fromkeys(examples))


def _true_equation(expr: str) -> bool:
    values = _tokens(expr)
    if values:
        left, op, right, result = values
        a, b, c = int(left), int(right), int(result)
        return {"+": a + b == c, "-": a - b == c, "×": a * b == c,
                "÷": b != 0 and a == b * c}[op]
    if _ADD.fullmatch(expr):
        left, result = expr.split("=")
        return sum(map(int, left.split("+"))) == int(result)
    return False


def _single(rule: dict, expr: str, unit: str) -> tuple[str, str]:
    examples = _variants(rule)
    if expr in rule.get("review_equations", ()):
        return "uncertain", "rubric_conflict"
    if rule.get("allow_result") and re.fullmatch(_NUMBER, expr) and expr == examples[0].split("=")[-1]:
        expr = examples[0]
    if not (_tokens(expr) or _ADD.fullmatch(expr)):
        return "uncertain", "check_solution"
    if expr not in examples:
        first = _tokens(examples[0])
        if first and first[1] == "×" and rule["ordered_factors"]:
            if expr == f"{first[2]}×{first[0]}={first[3]}":
                return "incorrect", "factor_order"
        if not _true_equation(expr) or expr.split("=")[1] != examples[0].split("=")[1]:
            return "incorrect", "equation_mismatch"
        # A sound calculation with the right result may still be unrelated.
        return "uncertain", "check_solution"
    expected = rule.get("equation_units", {}).get(expr, rule["result_unit"])
    expected = _unit_name(expected) if expected else ""
    if expected != unit and not (unit and expected and matches_with_pinyin(unit, expected)):
        return "uncertain", "check_unit"
    return "correct", "equation_match"


def _linked(rule: dict, expr: str) -> list[tuple[str, str]]:
    """Compare a single observed equation to whole valid variants, without repairing it."""
    actual = _tokens(expr)
    if not actual:
        return [("uncertain", "check_solution")] * 4
    variants = [v for text in _variants(rule) if (v := _tokens(text))]
    differences = [[a != v for a, v in zip(actual, candidate, strict=True)] for candidate in variants]
    minimum = min(map(sum, differences))
    closest = [diff for diff in differences if sum(diff) == minimum]
    # If multiple alignments are plausible, don't assign a specific wrong position.
    equivalent = _true_equation(expr) and actual[3] == variants[0][3]
    reversed_order = (
        rule["ordered_factors"] and actual[1] == variants[0][1] == "×"
        and actual[0] == variants[0][2] and actual[2] == variants[0][0]
    )
    decisions = []
    for mismatch in zip(*closest, strict=True):
        if not any(mismatch):
            decisions.append(("correct", "equation_match"))
        elif not all(mismatch) or (equivalent and not reversed_order):
            decisions.append(("uncertain", "check_solution"))
        else:
            decisions.append(("incorrect", "factor_order" if reversed_order else "equation_mismatch"))
    return decisions


def grade_rows(key: dict, calls: list[dict]) -> dict:
    """Judge whole transcriptions. Never accept an error on two votes alone."""
    records = {}
    numbered = [(i, c) for i, c in enumerate(calls) if c["view"] == KIND and not c.get("superseded")]
    for rule in equation_rules(key):
        ids = rule["field_ids"]
        first = ids[0]
        rows = [(i, c, c.get("row_readings", {}).get(first, {})) for i, c in numbered
                if first in c["field_ids"]]
        distinct = (not any(c.get("error") == "EvidenceMismatch" for _, c, _ in rows) and
                    len(rows) == len({c["model"] for _, c, _ in rows}) ==
                    len({c.get("returned_model") or c["model"] for _, c, _ in rows}) == 3)
        observations = [_value(raw, rule) for _, _, raw in rows]
        clear = [v for v in observations if v is not None]
        value = None
        reason = "equation_conflict"
        if not distinct:
            reason = "duplicate_reader" if len(rows) >= 3 else "equation_conflict"
        elif any(raw.get("correction") for _, _, raw in rows):
            reason = "correction"
        elif len(clear) >= 2 and len(set(clear)) == 1:
            value = clear[0]
            reason = "required_blank" if value == ("", "") else "check_solution"
        selected = rows[observations.index(value)][1] if value is not None else {}
        decisions = [("uncertain", reason)] * len(ids)
        if value and value[0]:
            expr, unit = value
            if len(ids) == 1:
                decisions = [_single(rule, expr, unit)]
            elif len(ids) == 6 and not unit:
                decisions = compound_rows.judge(rule, expr)
            elif not unit:
                decisions = _linked(rule, expr)
            else:
                decisions = [("uncertain", "check_unit")] * len(ids)
        elif len(ids) == 4 and distinct and len(clear) == 3 and all(not u and _tokens(e) for e, u in clear):
            # Even with a disputed digit, an identical operand can be correct in
            # every complete observed row. Do not splice together a fourth row.
            comparisons = [_linked(rule, expr) for expr, _ in clear]
            for index, fid in enumerate(ids):
                if (len({c["readings"][fid]["literal"] for _, c, _ in rows}) == 1
                        and all(result[index][0] == "correct" for result in comparisons)):
                    decisions[index] = ("correct", "equation_match")
        for fid, (verdict, why) in zip(ids, decisions, strict=True):
            if verdict == "incorrect" and len(clear) < 3:
                verdict, why = "uncertain", "equation_conflict"
            source = rows[0][1] if verdict == "correct" and not selected else selected
            read = source.get("readings", {}).get(fid, {"status": "unclear", "literal": ""})
            if read["status"] == "unclear" and verdict != "uncertain":
                verdict, why = "uncertain", "equation_conflict"
            records[fid] = {
                "field_id": fid, "rule_id": rule["rule_id"], "kind": "open_question",
                "status": read["status"], "literal": read["literal"],
                "canonical_value": read["literal"] or None,
                "verdict": verdict, "reason": why, "source": "objective",
                "method": "written_line" if len(ids) == 1 and not rule.get("printed_unit") else "written_boxes",
                "review_required": verdict != "correct", "required_blank": why == "required_blank",
                "model": source.get("model"), "input_sha256": source.get("input_sha256"),
                "knowledge_ids": rule.get("knowledge_ids", []),
                "competency_ids": rule.get("competency_ids", []), "error_category": None,
                "readings": [{"call": i, **c["readings"][fid]} for i, c, _ in rows if fid in c["readings"]],
            }
    return records

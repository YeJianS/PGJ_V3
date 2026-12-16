"""Conservative projection of reviewed length sums. Never infer a rubric from a photo."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .grader import FieldJudgment

SUM_VERSION = "length-sum-v1"
_NUMBER = r"[1-9][0-9]{0,3}"
_UNIT = r"(?:厘米|cm)"
_TERM = rf"{_NUMBER}(?:×{_NUMBER})?"
_SUM = rf"{_TERM}(?:\+{_TERM}){{0,15}}"
_EXAMPLE = re.compile(rf"({_NUMBER}(?:\+{_NUMBER}){{1,15}})=({_NUMBER})\(厘米\)")


def length_rule(rule: dict, field: dict) -> dict | None:
    """Require an explicit total and a matching worked addition in the approved basis."""
    if (rule["kind"] != "open_question" or len(rule["field_ids"]) != 1
            or rule.get("requires_solution") is not True
            or not re.search(r"总长|周长", field.get("prompt_label") or "")):
        return None
    basis = unicodedata.normalize("NFKC", rule.get("basis") or "").replace(" ", "")
    standard, sep, methods = basis.partition("【允许解法】")
    total = re.search(rf"(?:总长|周长)(?:是|为)?({_NUMBER})厘米[。.]?$", standard)
    if not sep or not total or not standard.startswith("【标准结果】"):
        return None
    example = _EXAMPLE.match(methods)
    if not example or example[2] != total[1]:
        return None
    terms = sorted(map(int, example[1].split("+")))
    if sum(terms) != int(total[1]) or re.search(r"不唯一|约为|估计|取值范围|误差", basis):
        return None
    # Reject inconsistent examples rather than picking one solution.
    if any(int(v) != sum(terms) for v in re.findall(r"=([0-9]+)", methods)):
        return None
    return {**rule, "kind": "choice", "length_terms": terms,
            "ordered_factors": bool(rule.get("ordered_factors") or "长度在前" in methods)}


def sum_prompt(key: dict) -> tuple[str, list[str]]:
    ids = [r["field_ids"][0] for r in key["rules"] if r.get("length_terms")]
    lines = [
        "只抄下列各图形下方横线上的手写作答，不抄图上各边括号里的数字。"
        "逐字保留所有加数（包括重复项）、运算符、等号、结果、单位和比较符。"
        "特别核对等号右侧每一笔，不验算、不纠错。只写结果就只抄结果，"
        "没有单位不要补写。整条横线没有作答记 blank。"
    ]
    for n, q in enumerate(key["questions"], 1):
        for f in q["fields"]:
            if f["field_id"] in ids:
                lines.append(f"{f['field_id']} 第{n}大题 {f['prompt_label']}")
    return "\n".join(lines), ids


def normalize_sum(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    if re.search(r"\d\s+\d", text):
        return text  # Don't join separate numbers into an invented result.
    text = re.sub(r"\s+", "", text).translate(str.maketrans("xX*", "×××"))
    text = re.sub(r"(?<=[0-9])十(?=[0-9])", "+", text)
    return re.sub(r"\(?(?:厘米|cm)\)?", "cm", text, flags=re.I)


def grade_length(rule: dict, text: str | None) -> FieldJudgment:
    def result(verdict: str, reason: str) -> FieldJudgment:
        return FieldJudgment(rule["field_ids"][0], rule["rule_id"], "open_question",
                             verdict, reason, "deterministic", text)

    if not text:
        return result("uncertain", "required_blank" if text == "" else "equation_conflict")
    if re.fullmatch(rf"{_NUMBER}(?:[<>=]{_NUMBER})*[<>]{_NUMBER}(?:={_NUMBER})*", text):
        return result("incorrect", "comparison_instead_of_sum")
    # Units on individual addends must also be lengths, never erase unknown symbols.
    expr = re.sub(rf"(?<=[0-9]){_UNIT}(?=[+×=])", "", text)
    match = re.fullmatch(rf"({_SUM})=({_NUMBER})({_UNIT})?", expr)
    if not match:
        return result("uncertain", "check_solution")
    terms = Counter(rule["length_terms"])
    total = sum(rule["length_terms"])
    value = 0
    expanded: Counter[int] = Counter()
    reversed_terms: Counter[int] = Counter()
    for part in match[1].split("+"):
        number, _, count = part.partition("×")
        a, b = int(number), int(count or 1)
        value += a * b
        expanded[a] += b
        reversed_terms[b if count else a] += a if count else 1
    if value != int(match[2]) or value != total:
        return result("incorrect", "length_sum_mismatch")
    if not match[3]:
        return result("uncertain", "check_unit")
    if expanded == terms:
        return result("correct", "length_terms_match")
    if reversed_terms == terms:
        if rule["ordered_factors"]:
            return result("incorrect", "factor_order")
        return result("correct", "length_terms_match")
    # A regrouped sum can be valid. A matching total alone is insufficient.
    return result("uncertain", "check_solution")

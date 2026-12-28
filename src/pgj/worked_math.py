"""Reviewed arithmetic solutions. Validate every equality before comparing a complete method."""

from __future__ import annotations

import ast
import re

from .canonical import matches_with_pinyin, normalize_text, resolve_unit_spec
from .picture_methods import certify_picture
from .story_constraints import certify_story

KIND = "worked_solution"
_N = r"(?:0|[1-9][0-9]{0,5})"
_U = r"(?:千米|厘米|毫米|分米|米|千克|克|元|角|[条个辆棵段朵盆瓶盒根支枝本名人只件颗张袋盘次]|[a-zA-Züāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]{1,12})"
_EQUATION = re.compile(rf"[0-9()×÷+\-]+(?:=[0-9()×÷+\-]+)*={_N}")
_UNSURE = ("uncertain", "check_solution")
_MATCH = ("correct", "equation_match")
_BAD = ("incorrect", "equation_mismatch")


def normalize_lines(literal: str) -> str:
    """Keep successive results separate, even when the writer omitted intermediate units."""
    literal = re.sub(r"(?<=[a-zA-Z)])\s+(?=[0-9]+[+×÷-])", "\n", literal)
    return "\n".join(normalize_text(s, math=False) for s in literal.splitlines() if s.strip())


def _unit(unit: str) -> str:
    found = resolve_unit_spec(unit, allow_pinyin=False)
    return found.canonical_cn if found else unit


def _unit_matches(raw: str, expected: set[str]) -> bool:
    unit = _unit(raw)
    return bool(unit and (unit in expected or any(matches_with_pinyin(unit, target) for target in expected)))


def _calculate(node: ast.expr) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 999_999:
        return node.value
    if not isinstance(node, ast.BinOp):
        raise TypeError("not arithmetic")
    a, b = _calculate(node.left), _calculate(node.right)
    if isinstance(node.op, ast.Add):
        n = a + b
    elif isinstance(node.op, ast.Sub):
        n = a - b
    elif isinstance(node.op, ast.Mult):
        n = a * b
    elif isinstance(node.op, ast.Div) and b and a % b == 0:
        n = a // b
    else:
        raise ValueError("unsupported operator or non-integral division")
    if not 0 <= n <= 999_999:
        raise ValueError("out of range")
    return n


def valid_equation(text: str) -> bool | None:
    """True or false for checked integer equalities, None for unsupported notation."""
    if (len(text) > 140 or not _EQUATION.fullmatch(text) or not re.search(r"[+\-×÷]", text)
            or re.search(r"(?:^|[^0-9])0[0-9]|[+\-×÷]{2}|\(\)|[0-9]\(", text)):
        return None
    parts = text.split("=")
    try:
        values = [_calculate(ast.parse(s.replace("×", "*").replace("÷", "/"), mode="eval").body)
                  for s in parts]
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return None
    return len(set(values)) == 1


def _hint(question: dict, field: dict) -> str | None:
    fields = question["fields"]
    if len(fields) == 1:
        return "整题答题区"
    hints = set()
    for s in ("prompt_label", "question_text"):
        text = normalize_text(field.get(s, ""), math=False)
        if sub := re.match(r"^\*?\(([1-9][0-9]?)\)", text):
            hints.add(f"第{sub[1]}小题")
        if start := re.match(r"^(左图|右图)", text):
            hints.add(start[1])
    if len(hints) == 1:
        return hints.pop()
    if (not hints and "算一算" in field.get("prompt_label", "")
            and sum("算一算" in f.get("prompt_label", "") for f in fields) == 1):
        return "算一算答题区"
    return None


def project_math(rule: dict, question: dict) -> dict | None:
    """Select single-result calculations with explicit reviewed examples and a unit."""
    ids = rule.get("field_ids")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not True
            or not isinstance(rule.get("ordered_factors"), bool)
            or not isinstance(ids, list) or len(ids) != 1 or not isinstance(rule.get("basis"), str)
            or rule.get("unit") or rule.get("accepted")):
        return None
    fields = [f for f in question["fields"] if f.get("field_id") == ids[0]]
    if len(fields) != 1:
        return None
    field = fields[0]
    if (field.get("slot_kind") != "open_question"
            or field.get("response_mode", question.get("response_mode")) not in (None, "objective")
            or not all(isinstance(s, str) for s in (field.get("prompt_label"), question.get("title"),
                                                    field.get("question_text", "")))):
        return None
    hint = _hint(question, field)
    if not hint or len(rule["basis"]) > 1800 or not field.get("question_text"):
        return None
    proof = certify_story(rule, question, field) or certify_picture(rule, question, field)
    if not proof or not proof["methods"]:
        return None
    for path in proof["methods"]:
        if (not path or not all(valid_equation(e) is True for e in path)
                or path[-1].split("=")[-1] != proof["total"]):
            return None
    return {**rule, "kind": KIND, "position_hint": hint, "math_solution": proof}


def _parts(text: str) -> list[tuple[str, str]] | None:
    lines = normalize_lines(text).replace("\n", ";")
    lines = re.sub(r"(?<=[0-9)])\s*[xX*]\s*(?=[0-9(])", "×", lines)
    lines = re.sub(r"(?<=\))(?=[0-9])", ";", lines)
    entries = []
    for s in re.split(r"[;,、。]", lines):
        if not s:
            continue
        parsed = re.fullmatch(rf"([0-9()+×÷=\-]+?)(?:\(({_U})\)|({_U}))?", s)
        if not parsed:
            return None
        entries.append((parsed[1], parsed[2] or parsed[3] or ""))
    return entries or None


def _same(expr: str, expected: str) -> bool:
    if expected == expr:
        return True
    # Adding the same quantities in reverse order is equivalent. Keep all
    # multiplication order, intermediate results and grouping unchanged.
    m = re.fullmatch(rf"({_N})\+({_N})=({_N})", expected)
    return bool(m and expr == f"{m[2]}+{m[1]}={m[3]}")


def _calculation(path: list[str]) -> tuple | None:
    """Expand earlier results in the last expression, preserving factor and division order."""
    previous = {}
    used = set()
    budget = 256

    def expand(node: ast.expr) -> tuple:
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("calculation too large")
        if isinstance(node, ast.Constant):
            if node.value in previous:
                index, summary = previous[node.value]
                used.add(index)
                return summary
            return ("number", node.value)
        if not isinstance(node, ast.BinOp):
            raise TypeError("not an expression")
        left, right = expand(node.left), expand(node.right)
        if isinstance(node.op, ast.Add):
            terms = [t for v in (left, right) for t in (v[1:] if v[0] == "sum" else (v,))]
            if len(terms) > 48:
                raise ValueError("too many terms")
            return ("sum", *sorted(terms))
        return (type(node.op).__name__, left, right)

    try:
        for i, equation in enumerate(path):
            first, *_, result = equation.split("=")
            expr = ast.parse(first.replace("×", "*").replace("÷", "/"), mode="eval").body
            form = expand(expr)
            previous[int(result)] = i, form
        return form if path and len(used) == len(path) - 1 else None
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return None


def reviewable_method(rule: dict, text: str) -> bool:
    """Check the *entire* calculation before sending an unfamiliar method to review."""
    spec = rule.get("math_solution")
    if not spec or not spec.get("methods"):
        return False
    work, marker, answer = normalize_lines(text).partition("答:")
    final_units = {_unit(spec["unit"]), *spec.get("aliases", [])}
    if marker:
        # Do not let a correct final line conceal another amount or a blank answer.
        match = re.fullmatch(rf"[\u4e00-\u9fff]{{0,24}}({_N})({_U})[。!]?", answer)
        if (not match or match[1] != spec["total"] or not _unit_matches(match[2], final_units)
                or re.search(r"不|没|或|错|再加|再减|还要|十|[二三四五六七八九百千]", answer[:match.start(1)])):
            return False
    parts = _parts(work)
    if not parts or len(parts) > 8 or not _unit_matches(parts[-1][1], final_units):
        return False
    if parts[-1][0].split("=")[-1] != spec["total"]:
        return False
    known = {e for method in spec["methods"] for e in method}
    units = spec.get("method_units", {})
    blocked = set(spec.get("review_equations", ()))
    for i, (expr, unit) in enumerate(parts):
        if (valid_equation(expr) is not True or expr in blocked
                or (expr.count("=") > 1 and expr not in known)):
            return False
        if unit and i < len(parts) - 1:
            form = _calculation([expr])
            accepted = {_unit(units.get(e, spec["unit"])) for e in known if _calculation([e]) == form}
            if not _unit_matches(unit, accepted or final_units):
                return False
    # Never accept the right total calculated with unrelated quantities.
    observed = _calculation([e for e, _ in parts])
    return observed is not None and any(observed == _calculation(m) for m in spec["methods"])


def judge(rule: dict, text: str, records: dict | None = None) -> tuple[str, str]:
    parts = _parts(text)
    if not parts:
        return _UNSURE
    expressions = [e for e, _ in parts]
    if "subtraction_steps" in rule:
        count = (records or {}).get(rule["count_field_id"], {})
        if count.get("verdict") != "correct" or count.get("literal") != str(rule["expected_count"]):
            return "uncertain", "relation_incomplete"
        if expressions in ([rule["subtraction_chain"]], rule["subtraction_steps"]) and not any(u for _, u in parts):
            return _MATCH
        return "uncertain", "rubric_conflict"
    spec = rule["math_solution"]
    if any(e in spec.get("review_equations", []) for e in expressions):
        return "uncertain", "rubric_conflict"
    validity = [valid_equation(e) for e in expressions]
    if False in validity:
        return _BAD
    if None in validity:
        return _UNSURE
    if expressions[-1].split("=")[-1] != spec["total"]:
        return _BAD if len(expressions) == 1 else _UNSURE
    aliases = spec.get("aliases", [])
    if not _unit_matches(parts[-1][1], {_unit(spec["unit"]), *aliases}):
        return "uncertain", "check_unit"
    for method in spec["methods"]:
        if len(method) == len(parts) and all(_same(e, goal) for e, goal in zip(expressions, method)):
            units = spec.get("method_units", {})
            if any(u and not _unit_matches(u, {_unit(units.get(m, spec["unit"]))})
                   for (_, u), m in zip(parts[:-1], method[:-1])):
                return "uncertain", "check_unit"
            return _MATCH
    return _UNSURE

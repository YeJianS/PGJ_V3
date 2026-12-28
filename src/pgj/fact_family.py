"""A reviewed array, one product and both inverse divisions, in nine fixed boxes.

The existing product is independently read and graded as an integer. All other
boxes require explicit opt-in from all three open rules on an approved key.
"""

from __future__ import annotations

import re

from .canonical import normalize_text
from .linked_readings import digit_reading, verified_links

KIND = "fact_family"
_FACTOR = r"[1-9][0-9]{0,2}"
_NUMBER = r"[1-9][0-9]{0,5}"
_PROOF = re.compile(
    rf"同组乘除算式:因数({_FACTOR})和({_FACTOR}),积({_NUMBER});乘数可交换,两道除法顺序可交换且不得重复。"
)
_ARRAY = re.compile(
    rf"根据([\u4e00-\u9fff]{{1,6}}图)\(({_FACTOR})列({_FACTOR})行共({_NUMBER})[\u4e00-\u9fff]{{1,3}}\)列式"
)
_MUL = ("第一个乘数", "第二个乘数", "积")
_DIV = ("被除数", "除数", "商")
_ROWS = (("□×□=□", _MUL), ("□÷□=□", _DIV), ("□÷□=□", _DIV))
_OPEN_GROUPS = ((0, 2), (3, 6), (6, 9))
_CHECK = ("uncertain", "check_solution")


def _text(value: str) -> str:
    return normalize_text(value.strip(), math=False) if isinstance(value, str) else ""


def _positions(question: dict) -> tuple[list[str], int, int, int] | None:
    fields = question.get("fields")
    title = re.sub(r"^[0-9]+[.、]", "", _text(question.get("title")))
    if (not isinstance(fields, list) or len(fields) != 9 or not all(isinstance(f, dict) for f in fields)
            or not re.fullmatch(r"看图列式(?:计算)?。?", title) or question.get("stem")
            or question.get("layout_cols") != 1 or question.get("response_mode") not in (None, "objective")):
        return None
    graph = _ARRAY.fullmatch(_text(fields[0].get("question_text")))
    if not graph:
        return None
    a, b, product = map(int, graph.groups()[1:])
    if a == b or a * b != product:  # A square has only one distinct inverse division.
        return None
    ids = []
    for i, f in enumerate(fields):
        row, col = divmod(i, 3)
        layout, roles = _ROWS[row]
        index = 2 * col
        template = layout[:index] + "{{slot}}" + layout[index + 1:]
        label = layout + roles[col] + ("(第二道)" if row == 2 else "")
        fid = f.get("field_id")
        if (not isinstance(fid, str) or not fid.strip() or fid in ids or f.get("slot_kind") != "integer"
                or f.get("response_mode") not in (None, "objective")
                or _text(f.get("display_template")) != template or _text(f.get("prompt_label")) != label
                or i and _text(f.get("question_text")) != f"根据{graph[1]}列式"):
            return None
        ids.append(fid)
    return ids, a, b, product


def project_family(question: dict, rules: list[dict]) -> dict[str, dict]:
    """Return only the eight open slots. Never replace a skipped or integer rule."""
    if not isinstance(question, dict) or not isinstance(rules, list) or not (positions := _positions(question)):
        return {}
    ids, a, b, product = positions
    owners = {}
    names = set()
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("field_ids"), list):
            return {}
        name, fields = rule.get("rule_id"), rule["field_ids"]
        if not isinstance(name, str) or not name.strip() or name in names or not all(isinstance(x, str) for x in fields):
            return {}
        names.add(name)
        if not set(ids).intersection(fields):
            continue
        group = tuple(fields)
        if group in owners or rule.get("kind") == "skip" or rule.get("unit") or rule.get("accepted"):
            return {}
        owners[group] = rule
    anchor = owners.pop((ids[2],), {})
    if (len(owners) != 3 or anchor.get("kind") != "integer" or type(anchor.get("expected")) is not int
            or anchor["expected"] != product or _text(anchor.get("basis")) not in (f"{a}×{b}={product}", f"{b}×{a}={product}")):
        return {}
    result = {}
    basis = None
    for row, (start, end) in enumerate(_OPEN_GROUPS):
        rule = owners.get(tuple(ids[start:end]), {})
        text = _text(rule.get("basis"))
        if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not False
                or rule.get("ordered_factors") is not False or rule.get("expected") is not None
                or (basis is not None and text != basis) or not (proof := _PROOF.fullmatch(text))):
            return {}
        left, right, total = map(int, proof.groups())
        if {left, right} != {a, b} or total != product:
            return {}
        basis = text
        hints = [f"从上到下第{row+1}行，{_ROWS[row][1][i]}，只抄该格手写数字" for i in range(end - start)]
        result[rule["rule_id"]] = {
            **rule, "kind": KIND, "family_ids": ids, "family_factors": [left, right],
            "family_product": product, "position_hints": hints,
        }
    return result


def verified_product(rule: dict, calls: list[dict], anchor: dict) -> str | None:
    """Check both views of a complete array without filling in missing digits."""
    ids = rule.get("family_ids")
    if (rule.get("kind") != KIND or not isinstance(ids, list) or len(ids) != 9
            or not all(isinstance(fid, str) and fid for fid in ids) or len(set(ids)) != 9):
        return None
    required = {ids[2]: rule.get("family_product")}
    if verified_links(required, set(ids) - set(required), calls, {ids[2]: anchor}):
        return digit_reading(anchor)
    return None


def judge(rule: dict, values: dict[str, str | None]) -> list[tuple[str, str]]:
    """Require all nine actual transcriptions; never infer the product or fill a gap."""
    fields, ids = rule.get("field_ids"), rule.get("family_ids")
    size = len(fields) if isinstance(fields, list) else 0
    review = [_CHECK] * size
    if (rule.get("kind") != KIND or not isinstance(values, dict) or not isinstance(ids, list) or len(ids) != 9
            or not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != 9
            or not any(ids[start:end] == fields for start, end in _OPEN_GROUPS)
            or not (proof := _PROOF.fullmatch(_text(rule.get("basis"))))):
        return review
    a, b, product = map(int, proof.groups())
    if (a == b or a * b != product or rule.get("family_factors") != [a, b]
            or rule.get("family_product") != product):
        return review
    read = [_text(values.get(fid)) for fid in ids]
    if not all(re.fullmatch(_NUMBER, value) for value in read):
        return review
    x, y, result, d1, divisor1, quotient1, d2, divisor2, quotient2 = map(int, read)
    if ({x, y} != {a, b} or result != product or d1 != result or d2 != result
            or {(divisor1, quotient1), (divisor2, quotient2)} != {(a, b), (b, a)}):
        return review
    return [("correct", "equation_match")] * size

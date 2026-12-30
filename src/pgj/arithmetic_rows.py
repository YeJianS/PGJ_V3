"""Reviewed numeric rows with several valid solutions and a fixed printed equation."""

from __future__ import annotations

import re

from .canonical import normalize_text

KIND = "arithmetic_row"
_N = r"(?:0|[1-9][0-9]{0,5})"
_TABLE = {i * j for i in range(1, 10) for j in range(1, 10)}
_MEAN = "□+□+□=□×3"
_PRODUCTS = re.compile(r"□×□\+□×□=([1-9][0-9]{0,2})")
_SEQUENCE_RULE = re.compile(
    rf"(?:参考值为({_N})、({_N})、({_N})、({_N}),)?(?:答案不唯一,)?"
    r"前三个空(?:格)?为连续的三个自然数,第四个数是前三个数的中间数(?:即可)?。?"
)
_PRODUCT_RULE = re.compile(
    r"各因数取表内乘法口诀范围内的一位数,且两个乘积之和为([1-9][0-9]{0,2})(?:即可)?。?"
)
_EXAMPLE = re.compile(
    r"([1-9])×([1-9])\+([1-9])×([1-9])=([1-9][0-9]{0,2})"
    r"(?:\(([1-9][0-9]?)\+([1-9][0-9]?)=([1-9][0-9]{0,2})\))?"
)


def _text(s: str) -> str:
    return normalize_text(s, math=False)


def _products(basis: str, target: int) -> bool:
    """Check every supplied example, but never use examples as an answer list."""
    examples, _, condition = basis.rpartition(";")
    match = _PRODUCT_RULE.fullmatch(condition)
    if not match or int(match[1]) != target or target > 2 * 9 * 9:
        return False
    if not examples:
        return any(target - i in _TABLE for i in _TABLE)
    sample = re.fullmatch(r"标准结果:([^。]+)。(?:也允许填写([^。]+?),或交换两个乘积的位置)?", examples)
    if not sample:
        return False
    for text in [sample[1], *(sample[2].split("、") if sample[2] else [])]:
        m = _EXAMPLE.fullmatch(text)
        if not m:
            return False
        a, b, c, d, total = map(int, m.groups()[:5])
        if total != a * b + c * d or total != target:
            return False
        if m[6] and list(map(int, m.groups()[5:])) != [a * b, c * d, total]:
            return False
    return True


def _shape(text: str) -> str:
    return re.sub(r"\((?:_+|□)?\)|_+", "□", _text(text).replace("({{slot}})", "{{slot}}"))


def _position(fields: list[dict], equation: str, ids: list[str]) -> str | None:
    """Identify identical printed rows by occurrence, never by rule order or the example."""
    matching = []
    slots = equation.split("□")
    for field in fields:
        raw = field.get("question_text", "")
        template = field.get("display_template", "")
        label = field.get("prompt_label", "")
        if not all(isinstance(v, str) and v.strip() for v in (raw, template, label)):
            return None
        layout = _shape(template)
        marker = _shape(_text(label).replace("()", "{{slot}}"))
        if equation not in (_shape(raw), layout.replace("{{slot}}", "□"), marker.replace("{{slot}}", "□")):
            continue
        index = len(matching) % 4
        expected = "□".join(slots[:index + 1]) + "{{slot}}" + "□".join(slots[index + 1:])
        if _shape(raw) != equation or layout != expected or marker != expected:
            return None
        matching.append(field["field_id"])
    if len(matching) % 4:
        return None
    for i in range(0, len(matching), 4):
        if matching[i:i + 4] == ids:
            return "" if len(matching) == 4 else f"从上往下第{i // 4 + 1}行，"
    return None


def project_row(rule: dict, question: dict, owners: dict[str, int]) -> dict | None:
    """The caller checks approval. Require a complete rule, matching layout and slot order."""
    ids = rule.get("field_ids")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not False
            or rule.get("ordered_factors", False) is not False or rule.get("unit")
            or not isinstance(ids, list) or len(ids) != 4 or not isinstance(rule.get("basis"), str)
            or any(not isinstance(fid, str) or owners.get(fid) != 1 for fid in ids)
            or question.get("stem") or not isinstance(question.get("title"), str)
            or question.get("response_mode") not in (None, "objective")
            or question.get("layout_cols", 1) != 1):
        return None
    fields = question.get("fields")
    if not isinstance(fields, list) or any(not isinstance(f, dict) or not isinstance(f.get("field_id"), str)
                                          or not f["field_id"] for f in fields):
        return None
    names = [f["field_id"] for f in fields]
    if len(set(names)) != len(fields) or ids[0] not in names:
        return None
    start = names.index(ids[0])
    if names[start:start + 4] != ids or any(
        f.get("response_mode") not in (None, "objective") or f.get("slot_kind") not in ("open_question", "integer")
        for f in fields[start:start + 4]
    ):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question["title"]))
    if not re.fullmatch(r"(?:(?:想口诀|找规律|根据左边算式的规律),)?"
                        r"(?:填算式|填一填|(?:将|把)(?:右边的)?算式填写?完整)。?", title):
        return None
    raw = fields[start].get("question_text")
    if not isinstance(raw, str):
        return None
    equation = _shape(raw)
    basis = _text(rule["basis"]).removeprefix("条件联动空(" + "、".join(ids) + "):")
    if equation == _MEAN:
        m = _SEQUENCE_RULE.fullmatch(basis)
        if not m:
            return None
        if m[1]:
            a, b, c, d = map(int, m.groups())
            if not (b == d and a + 1 == b == c - 1):
                return None
    elif m := _PRODUCTS.fullmatch(equation):
        if not _products(basis, int(m[1])):
            return None
    else:
        return None
    row = _position(fields, equation, ids)
    if row is None:
        return None
    context = ""
    if not row and start and start + len(ids) == len(fields):
        side = "右边" if "右边" in title else ""
        context = f"只看本大题{side}最下面一行，跳过上面的算式和印刷示例。"
    hints = [f"有四个空的算式 {equation}，{row}从左往右第{i}个空。只抄该空手写数字。"
             for i in range(1, 5)]
    return {**rule, "kind": KIND, "printed_equation": equation, "position_hints": hints,
            "row_context": context}


def judge(rule: dict, values: list[str]) -> list[tuple[str, str]]:
    """Never treat a failed equality alone as evidence of four individual mistakes."""
    correct = ("correct", "relation_match")
    wrong = ("incorrect", "relation_mismatch")
    review = ("uncertain", "relation_mismatch")
    if len(values) != 4 or any(not isinstance(v, str) or not re.fullmatch(_N, v) for v in values):
        return [("uncertain", "required_blank" if v == "" else "relation_incomplete") for v in values]
    a, b, c, d = numbers = list(map(int, values))
    equation = rule["printed_equation"]
    if equation == _MEAN:
        if abs(a - b) == 1 and a + c == 2 * b:
            return [correct] * 3 + [correct if d == b else wrong]
    elif m := _PRODUCTS.fullmatch(equation):
        total = int(m[1])
        if all(1 <= n <= 9 for n in numbers) and a * b + c * d == total:
            return [correct] * 4
        # An impossible factor is individually refutable, even when the remaining
        # positions cannot be attributed to a unique solution.
        possible = {i for i in range(1, 10) if any(total - i * j in _TABLE for j in range(1, 10))}
        return [review if n in possible else wrong for n in numbers]
    return [review] * 4

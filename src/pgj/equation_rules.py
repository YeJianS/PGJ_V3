"""Project explicit, reviewed one-step equations without guessing answers from a diagram."""

from __future__ import annotations

import re

from .canonical import normalize_text, parse_integer_answer

_N = r"(?:0|[1-9][0-9]{0,4})"
_UNIT = r"(?:毫米|厘米|分米|千米|米|mm|cm|dm|km|m|千克|克|元|角|[个只件段份袋盒盘箱排行列本支颗根朵把瓶笼张棵块条辆人组次])"
_EQUATION = rf"{_N}[+×÷-]{_N}={_N}"
_BOX = "□○□=□"
_STANDARD = re.compile(
    rf"标准结果:({_N})({_UNIT})。允许解法:({_EQUATION})(?:\(([^()]+)\))?"
    rf"(?:或({_N}(?:\+{_N}){{1,15}}={_N}))?。"
)
_LINKED = re.compile(rf"条件联动空\(([^()]+)\):参考值为({_N})、([+×÷-])、({_N})、({_N})。")
_PICTURE = re.compile(r"(?:看图)?(?:写出?算式|列式(?:计算)?)。?")
_ITEM = r"[\u4e00-\u9fff]{0,6}"
_Candidate = tuple[list[str], str, str]  # Examples, handwritten unit, preprinted unit.


def _text(text: str | None) -> str:
    # Preserve separated digits, e.g. "1 2" cannot certify a reference of 12.
    return normalize_text((text or "").strip(), math=False)


def _single_figure(field: dict, basis: str) -> _Candidate | None:
    """A second solution must be the same multiplication expanded as repeated addition."""
    match = _STANDARD.fullmatch(basis)
    label = _text(field.get("prompt_label"))
    if not match or not label.endswith("算式") or field.get("question_text"):
        return None
    result, unit, equation, note, addition = match.groups()
    expression, total = equation.split("=")
    left, op, right = re.split(r"([+×÷-])", expression)
    if result != total:
        return None
    examples = [equation]
    if addition:
        terms, value = addition.split("=")
        addends = terms.split("+")
        if op != "×" or value != total or len(addends) != int(right) or set(addends) != {left}:
            return None
        examples.append(addition)

    # An annotation after a result can contain a restriction. Only accept a unit
    # or an explicit quantity relationship consistent with the operands and label.
    plain = re.fullmatch(r"(?:完整|看图写)?算式", label)
    if not note or note == unit:
        return (examples, unit, "") if plain else None
    if op == "×" and re.fullmatch(rf"每({_UNIT}){left}{unit},共{right}\1", note):
        prompt = rf"{note},求总(?:长|数|量)的算式"
    elif op == "-" and re.fullmatch(rf"总长{left}{unit},去掉{right}{unit}(?:的一段)?", note):
        prompt = rf"总长{left}{unit},(?:其中一段|去掉){right}{unit},求(?:另一段长度|剩余长度)的算式"
    elif op == "÷" and (split := re.fullmatch(rf"总长{left}{unit},平均分成{right}({_UNIT})", note)):
        prompt = rf"{note},求每{split[1]}长度的算式"
    elif op == "÷" and re.fullmatch(rf"总长{left}({_UNIT}),每{unit}{right}\1", note):
        prompt = rf"{note},求可分{unit}数的算式"
    else:
        return None
    if not plain and not re.fullmatch(prompt, label.replace("、", ",")):
        return None
    return examples, unit, ""


def _single_product(field: dict, basis: str, title: str) -> _Candidate | None:
    """For a whole boxed product, check the printed question independently of the example."""
    match = re.fullmatch(
        rf"每({_UNIT})({_N})({_UNIT})([\u4e00-\u9fff]{{1,6}}),({_N})\1,共({_N})\3。算式({_EQUATION})。", basis,
    )
    label = re.fullmatch(r"第(\([0-9]+\))小题的完整乘法算式", _text(field.get("prompt_label")))
    if not match or not label:
        return None
    group, each, unit, item, count, total, equation = match.groups()
    if equation != f"{each}×{count}={total}" or not re.fullmatch(rf"一共(?:用了|有)多少{unit}{item}\?", title):
        return None
    text = _text(field.get("question_text"))
    given = rf"\([0-9]+\){count}{group}[\u4e00-\u9fff]{{1,6}},每{group}{each}{unit}{item},"
    if not text.startswith(label[1]) or not re.fullmatch(given + re.escape(title + _BOX + f"({unit})"), text):
        return None
    return [equation], "", unit


def _consistent_givens(text: str, unit: str, left: str, op: str, right: str) -> bool:
    """Verify any accompanying story: same numbers alone can describe different operations."""
    if op == "×":
        return bool(re.fullmatch(
            rf"每({_UNIT})(?:有|装|放)?{left}{unit}({_ITEM}),(?:有|共){right}\1,一共(?:有)?\(\){unit}\2。", text,
        ))
    if op == "÷":
        by_size = rf"{left}({_UNIT}){_ITEM},每{unit}(?:装|放|有)?{right}\1,(?:能|可)(?:装|放|分)?\(\){unit}。"
        by_count = rf"{left}{unit}{_ITEM},平均(?:装|分)成{right}({_UNIT}),每\1(?:装|放|有|分得)?\(\){unit}。"
        return any(re.fullmatch(pattern, text) for pattern in (by_size, by_count))
    return False


def _linked_row(fields: list[dict], rule: dict, basis: str) -> _Candidate | None:
    # Each slot must occupy its own position in one and the same printed row.
    templates = [_text(f.get("display_template")) for f in fields]
    suffix = re.fullmatch(re.escape("{{slot}}○□=□") + rf"(?:\(({_UNIT})\))?", templates[0])
    if not suffix:
        return None
    unit = suffix[1] or ""
    row = _BOX + (f"({unit})" if unit else "")
    if templates != [row[:i] + "{{slot}}" + row[i+1:] for i in (0, 1, 2, 4)]:
        return None
    for field, kind in zip(fields, ("integer", "choice", "integer", "integer")):
        if field.get("slot_kind") not in (None, "open_question", kind):
            return None
    texts = {_text(f.get("question_text")) for f in fields}
    if len(texts) != 1:
        return None
    text = texts.pop()
    labels = [_text(f.get("prompt_label")) for f in fields]
    sub = re.match(r"\([0-9]+\)", text)
    if sub:
        if not all(label.startswith((sub[0], "第"+sub[0])) for label in labels):
            return None
        labels = [re.sub(r"^第?\([0-9]+\)(?:小?题)?", "", label) for label in labels]
        text = text[sub.end():]
    if any(labels):
        roles = (r"第一个[数□]", r"运算符号?○?", r"第二个[数□]", r"得数□?")
        prefix = rf"(?:一共有多少{unit}\?)?(?:列式:?{re.escape(row)}|算式)?(?:左边|中的|的)?"
        if not all(re.fullmatch(prefix + role, label) for role, label in zip(roles, labels)):
            return None

    linked = _LINKED.fullmatch(basis)
    if linked:
        names, left, op, right, total = linked.groups()
        if names.split("、") != rule["field_ids"] or rule.get("requires_solution") is not False:
            return None
        if text and text != row:
            if not unit or not text.endswith(row):
                return None
            if not _consistent_givens(text.removesuffix(row), unit, left, op, right):
                return None
        return [f"{left}{op}{right}={total}"], "", unit

    # A separate reviewed form explicitly supplies a count, a per-group
    # quantity and their product. Never pull just one equation from longer prose.
    product = re.fullmatch(
        rf"({_N})({_UNIT}),每\2({_N}){unit},({_EQUATION}){unit}(或正确等价列式)?。", basis,
    )
    if not product or not unit or rule.get("requires_solution") is not True or text != f"一共有多少{unit}?":
        return None
    count, _, each, equation, equivalent = product.groups()
    if not equation.startswith(f"{each}×{count}=") or (equivalent and rule.get("ordered_factors")):
        return None
    if not all(row in label for label in labels):
        return None
    return [equation], "", unit


def project_equation(rule: dict, question: dict) -> dict | None:
    """Caller checks teacher approval and drawing exclusions before projection."""
    ids = rule.get("field_ids")
    ordered = rule.get("ordered_factors", False)
    if (rule.get("kind") != "open_question" or not isinstance(ids, list) or len(ids) not in (1, 4)
            or not all(isinstance(fid, str) and fid for fid in ids) or len(set(ids)) != len(ids)
            or not isinstance(ordered, bool) or question.get("stem") or rule.get("unit")
            or not isinstance(rule.get("basis"), str) or not isinstance(question.get("title", ""), str)):
        return None
    fields = question.get("fields") or []
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields):
        return None
    indices = [i for i, field in enumerate(fields) if field.get("field_id") in ids]
    if not indices or indices != list(range(indices[0], indices[0] + len(ids))):
        return None
    selected = [fields[i] for i in indices]
    if [f["field_id"] for f in selected] != ids:
        return None
    if any(not isinstance(f.get(key, ""), str)
           for f in selected for key in ("prompt_label", "display_template", "question_text")):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question.get("title")))
    basis = _text(rule.get("basis"))
    if len(ids) == 1:
        field = selected[0]
        if (rule.get("requires_solution") is not True or field.get("slot_kind") not in (None, "open_question")
                or _text(field.get("display_template")) != "{{slot}}"):
            return None
        candidate = (_single_figure(field, basis) if _PICTURE.fullmatch(title)
                     else _single_product(field, basis, title))
    else:
        if title and not _PICTURE.fullmatch(title):
            return None
        candidate = _linked_row(selected, rule, basis)
    if not candidate:
        return None
    examples, unit, printed_unit = candidate
    if parse_integer_answer("written", examples[0]).state != "integer":
        return None
    return {**rule, "kind": "written_equation", "equation_examples": examples, "result_unit": unit,
            "ordered_factors": ordered, "printed_unit": printed_unit}

"""Reviewed, student-chosen multiplication facts paired with the written table phrase."""

from __future__ import annotations

import re

from .canonical import matches_with_pinyin, normalize_text

KIND = "formula_pair"
_SLOT = "{{slot}}"
_SUB = r"\([1-9][0-9]{0,2}\)"
_STORY = re.compile(r"一共(?:用了|有)多少([个件枚本根朵张颗辆袋条支棵只块])([\u4e00-\u9fff]{1,8})\?")
_AXIS = re.compile(
    r"空数轴终点([1-9][0-9]?),未指定每次跳几格。接受乘积\1且与所填口诀匹配的整数组合"
    r"(?:,如([1-9]×[1-9](?:[、或][1-9]×[1-9])*))?。仅核算式与口诀,绘图不独立判分。"
)
_AXIS_TEXT = re.compile(r"画一画,并写出相应的乘法算式\(每格([1-9]),跳([1-9])次到([1-9][0-9]?),即\1×\2=\3\)")
_CHINESE = "零一二三四五六七八九"
_DIGIT = "[一二三四五六七八九]"
_PHRASE = re.compile(rf"({_DIGIT})({_DIGIT})(得{_DIGIT}|一十|十{_DIGIT}|[二三四五六七八九]十{_DIGIT}?)")
_PINYIN = re.compile(r"[一二三四五六七八九十得a-zāáǎàēéěèīíǐìōóǒòūúǔùüǖǘǚǜ ]{1,40}", re.IGNORECASE)
_EQUATION = re.compile(r"([1-9])\s*([×+÷-])\s*([1-9])=(0|[1-9][0-9]{0,2})")
_OPERATORS = str.maketrans("xX*⊗⊕⊖⊘⨸", "××××+-÷÷")


def _text(value: str) -> str:
    return normalize_text(value, math=False)


def _creative(rule: dict, title: str, first: dict, second: dict) -> dict | None:
    """The pupil supplies the situation. No printed quantities determine the order of the factors."""
    story = _STORY.fullmatch(title)
    label = re.fullmatch(rf"第({_SUB})小题的完整乘法算式", _text(first["prompt_label"]))
    if (not story or not label or _text(rule["basis"]) != "自创一组乘法情境,算式乘积与所写口诀相符。"
            or _text(first["display_template"]) != _SLOT
            or _text(second["prompt_label"]) != f"第{label[1]}小题的口诀"):
        return None
    unit, noun = story.groups()
    expected = f"{label[1]}我来创造:自己写一道用乘法求{noun}总数的算式□○□=□({unit})"
    if _text(first.get("question_text", "")) != expected:
        return None
    return {"subitem": label[1], "printed_unit": unit, "target": None}


def _number_line(rule: dict, question: dict, title: str, first: dict, second: dict) -> dict | None:
    """A drawing remains outside the two written fields, with its own explicit ungraded slot."""
    if (title != "画一画,并写出相应的乘法算式和所用的口诀。" or rule["ordered_factors"]
            or rule["requires_solution"] or _text(first["prompt_label"]) != "乘法算式:"
            or _text(first["display_template"]) != _SLOT + "○" + _SLOT + "=" + _SLOT
            or _text(second["prompt_label"]) != "口诀:"):
        return None
    drawings = [f for f in question["fields"] if f.get("field_id") not in rule["field_ids"]
                and f.get("field_id") and f.get("slot_kind") == "skip"
                and isinstance(f.get("prompt_label"), str) and "画一画" in f["prompt_label"]]
    basis = _AXIS.fullmatch(_text(rule["basis"]))
    sample = _AXIS_TEXT.fullmatch(_text(first.get("question_text", "")))
    if not drawings or not basis or not sample:
        return None
    endpoint = int(basis[1])
    if int(sample[1]) * int(sample[2]) != endpoint or int(sample[3]) != endpoint:
        return None
    if basis[2] and any(int(a) * int(b) != endpoint for a, b in re.findall(r"([1-9])×([1-9])", basis[2])):
        return None
    # The reviewed rule explicitly permits other splits. The printed example is never a whitelist.
    return {"subitem": "", "printed_unit": "", "target": endpoint}


def project_formula(rule: dict, question: dict) -> dict | None:
    """The caller checks teacher approval. Require a complete equation and a separate phrase slot."""
    ids = rule.get("field_ids")
    if (rule.get("kind") != "open_question" or not isinstance(ids, list) or len(ids) != 2
            or not all(isinstance(fid, str) and fid for fid in ids) or ids[0] == ids[1]
            or not isinstance(rule.get("requires_solution"), bool) or not isinstance(rule.get("ordered_factors"), bool)
            or rule.get("unit") or not isinstance(rule.get("basis"), str)
            or question.get("stem") or not isinstance(question.get("title"), str)):
        return None
    fields = question.get("fields")
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields):
        return None
    indices = [i for i, f in enumerate(fields) if f.get("field_id") in ids]
    if len(indices) != 2 or indices[1] != indices[0] + 1:
        return None
    first, second = (fields[i] for i in indices)
    if ([first["field_id"], second["field_id"]] != ids or first.get("slot_kind") != "open_question"
            or second.get("slot_kind") not in ("choice", "open_question") or second.get("question_text")
            or any(f.get("response_mode", question.get("response_mode")) not in (None, "objective")
                   or not isinstance(f.get("prompt_label"), str) or not isinstance(f.get("display_template"), str)
                   or not isinstance(f.get("question_text", ""), str) for f in (first, second))
            or _text(second["display_template"]) != "口诀:" + _SLOT):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question["title"]))
    spec = _creative(rule, title, first, second) or _number_line(rule, question, title, first, second)
    return {**rule, "kind": KIND, "formula": spec} if spec else None


def formula_hints(rule: dict) -> list[str]:
    """Only share locations. In particular, a legacy question_text can contain a worked example."""
    sub = rule["formula"]["subitem"]
    prefix = f"第{sub}小题，" if sub else ""
    return [prefix + "方框算式整行，依次抄原数、运算符、原数、等号和得数，不抄印刷单位。缺字用□，不补算。",
            prefix + "口诀栏，原样抄写手写汉字或拼音，不补全。"]


def _ending(product: int) -> str:
    if product < 10:
        return "得" + _CHINESE[product]
    tens, ones = divmod(product, 10)
    return (_CHINESE[tens] if tens > 1 or not ones else "") + "十" + (_CHINESE[ones] if ones else "")


def _matches_phrase(value: str, a: int, b: int) -> bool | None:
    """Both factors must agree. Two different facts can have the same product."""
    x, y = sorted((a, b))
    expected = _CHINESE[x] + _CHINESE[y] + _ending(a * b)
    if value == expected:
        return True
    if _PHRASE.fullmatch(value):
        if value == expected[1] + expected[0] + expected[2:]:
            return None
        return False
    if _PINYIN.fullmatch(value) and matches_with_pinyin(value, expected):
        return True
    return None


def project_marked_axis(question: dict, rules: list[dict]) -> dict[str, dict]:
    """Verify a marked number line independently of its accepted factor order.

    The printed jumps, endpoints, addition, both products and the separately
    graded phrase must describe the same groups. An old correction is allowed
    only when the current rubric explicitly accepts the swapped factors.
    """
    fields = question.get("fields", [])
    if (len(fields) != 2 or question.get("stem")
            or not re.fullmatch(r"(?:[0-9]+[.、])?看图写出相应的乘法算式和所用的口诀。", _text(question.get("title") or ""))
            or any(f.get("response_mode", question.get("response_mode")) not in (None, "objective") for f in fields)):
        return {}
    first, second = fields
    if (first.get("slot_kind") != "open_question" or second.get("slot_kind") != "choice"
            or _text(first.get("prompt_label") or "") != "乘法算式:"
            or _text(first.get("display_template") or "") != _SLOT + "○" + _SLOT + "=" + _SLOT
            or _text(second.get("prompt_label") or "") != "口诀:"):
        return {}
    line = re.fullmatch(r"数轴从0到([1-9][0-9]?),每次跳([1-9])格,共跳([1-9])次,写出乘法算式。", _text(first.get("question_text") or ""))
    if not line:
        return {}
    end, step, count = map(int, line.groups())
    if end != step * count:
        return {}
    owners = [r for f in fields for r in rules if r["field_ids"] == [f["field_id"]]]
    if len(owners) != 2:
        return {}
    rule, phrase = owners
    if (rule["kind"] != "open_question" or rule.get("requires_solution") is not True or rule.get("unit")
            or phrase["kind"] != "choice" or len(phrase.get("accepted", [])) != 1):
        return {}
    word = phrase["accepted"][0]
    if not isinstance(word, str) or _matches_phrase(word, step, count) is not True:
        return {}
    direct, inverse = f"{step}×{count}={end}", f"{count}×{step}={end}"
    points = "、".join(map(str, range(0, end + 1, step)))
    addition = "+".join([str(step)] * count) + f"={end}"
    standard = (
        f"【标准结果】数轴0~{end},图上印有{count}条弧线,端点对齐{points},即每次跳{step}格、共跳{count}次到{end}。"
        f"按‘每份数在前、份数在后’:算式{direct},口诀:{word}。"
        f"【允许解法】连加{addition},对应乘法每份数在前写{direct};"
        f"因本题口诀为‘{word}’,交换因数的{inverse}与口诀自洽,作为等价解一并判对。【关键要求】"
    )
    correction = (
        f"原表‘每次跳{count}格共跳{step}次’与图不符(图只有{count}条弧、每条跨{step}格),"
        f"原‘严禁写{direct}’的限制删除;"
    )
    if _text(rule.get("basis") or "") not in {standard + note + "口诀须与算式对应。" for note in ("", correction)}:
        return {}
    return {rule["rule_id"]: {
        **rule, "kind": "written_equation", "equation_examples": [direct, inverse],
        "ordered_factors": False, "result_unit": "", "printed_unit": "",
        "position_hint": "数轴下方的乘法算式栏",
    }}


def grade_formula(rule: dict, literals: list[str | None]) -> tuple[str, str]:
    """Grade the observed equation and phrase together, without filling in either from its partner."""
    if rule.get("kind") != KIND or len(literals) != 2 or not all(isinstance(v, str) for v in literals):
        return "uncertain", "formula_incomplete"
    if "" in literals:
        return "uncertain", "required_blank" if literals == ["", ""] else "formula_incomplete"
    spec = rule["formula"]
    equation, phrase = map(_text, literals)
    if unit := spec["printed_unit"]:
        equation = re.sub(rf"(?:{unit}|\({unit}\))$", "", equation)
    match = _EQUATION.fullmatch(equation.translate(_OPERATORS))
    if not match:
        return "uncertain", "formula_incomplete"
    a, b, product = map(int, (match[1], match[3], match[4]))
    agrees = _matches_phrase(phrase, a, b)
    if agrees is None:
        return "uncertain", "formula_incomplete"
    if match[2] != "×" or product != a * b or spec["target"] not in (None, product):
        return "incorrect", "equation_mismatch"
    return ("correct", "formula_match") if agrees else ("incorrect", "formula_mismatch")

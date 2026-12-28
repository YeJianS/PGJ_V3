"""Reviewed diagram counts written as one row of four numbers and two operators."""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations, permutations

from .canonical import normalize_text, parse_chinese_integer

_NUM = r"(?:0|[1-9][0-9]{0,4})"
_TERM = rf"({_NUM})([+×÷-])"
_ROW = re.compile(rf"{_TERM}{_TERM}({_NUM})=({_NUM})")
_BOXES = "□○□○□=□"
_ROLES = ("第一个□", "第一个○", "第二个□", "第二个○", "第三个□", "得数□")
_STORY = re.compile(
    r"([\u4e00-\u9fff]{1,6}?)(获得|赢得|得到|收集|拥有|摘|买|有|种|折)了?多少"
    r"([个只件份袋盒盘箱本支颗根朵把瓶张棵块条辆枚片面串])([\u4e00-\u9fff]{1,6})\?"
)


def tokens(text: str) -> tuple[str, ...] | None:
    """Return the original six entries in order. Never complete a missing entry."""
    match = _ROW.fullmatch(text) if isinstance(text, str) else None
    return match.groups() if match else None


def _text(text: str) -> str:
    return normalize_text(text.strip(), math=False)


def _story(fields: list[dict]) -> tuple[str, ...] | None:
    """Check that all six slots address the same figure, unit and printed positions."""
    texts = {_text(f["question_text"]) for f in fields}
    if len(texts) != 1 or not (m := _STORY.fullmatch(texts.pop())):
        return None
    who, verb, unit, item = m.groups()
    row = f"{_BOXES}({unit})"
    for f, pos, role in zip(fields, (0, 1, 2, 3, 4, 6), _ROLES, strict=True):
        field_kind = "choice" if row[pos] == "○" else "integer"
        if f.get("slot_kind") not in (field_kind, "open_question"):
            return None
        if _text(f["display_template"]) != row[:pos] + "{{slot}}" + row[pos + 1:]:
            return None
        if not re.fullmatch(rf"{who}(?:{verb}{item})?列式:?{re.escape(row)}{role}", _text(f["prompt_label"])):
            return None
    return m.groups()


def _forms(counts: list[int], ordered: bool) -> set[str]:
    """Only constructions witnessed by the rows, not arbitrary expressions with the right sum."""
    forms = set()
    total = sum(counts)
    groups = Counter(counts)
    # Complete equal rows plus the rest, or a rectangle plus extras/minus gaps.
    products = [(size, n, sum(x for x in counts if x != size)) for size, n in groups.items() if n >= 2]
    for width in {min(counts), max(counts)}:
        products.append((width, len(counts), sum(x - width for x in counts)))
    for size, n, extra in products:
        if not extra:
            continue
        for a, b in [(size, n)] if ordered else [(size, n), (n, size)]:
            forms.add(f"{a}×{b}{extra:+d}={total}")
            if extra > 0:
                forms.add(f"{extra}+{a}×{b}={total}")
    # Three addends may represent three nonempty strips of the original diagram.
    for i, j in combinations(range(1, len(counts)), 2):
        strips = sum(counts[:i]), sum(counts[i:j]), sum(counts[j:])
        for a, b, c in permutations(strips):
            forms.add(f"{a}+{b}+{c}={total}")
    return forms


def project_compound(rule: dict, question: dict) -> dict | None:
    """Caller verifies teacher approval and drawing exclusions. Never inspect student text."""
    ids, fields = rule.get("field_ids"), question.get("fields")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not True
            or not isinstance(rule.get("ordered_factors"), bool) or rule.get("unit")
            or not isinstance(rule.get("basis"), str) or question.get("stem")
            or not isinstance(question.get("title"), str)
            or not isinstance(ids, list) or len(ids) != 6 or not isinstance(fields, list)
            or not fields or len(fields) % 6 or len(fields) > 60):
        return None
    if any(not isinstance(f, dict) or not all(isinstance(f.get(k), str) and f[k].strip()
           for k in ("field_id", "prompt_label", "question_text", "display_template"))
           or f.get("response_mode", question.get("response_mode")) not in (None, "objective") for f in fields):
        return None
    all_ids = [f["field_id"] for f in fields]
    if len(set(all_ids)) != len(fields) or ids[0] not in all_ids:
        return None
    start = all_ids.index(ids[0])
    if start % 6 or all_ids[start:start + 6] != ids:
        return None
    owners = []
    verb = unit = item = ""
    for first in range(0, len(fields), 6):
        story = _story(fields[first:first + 6])
        if story is None or story[0] in owners:
            return None
        if owners and story[1:] != (verb, unit, item):
            return None
        owner, verb, unit, item = story
        owners.append(owner)
    cols = question.get("layout_cols")
    if type(cols) is not int or not 1 <= cols <= len(owners):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question["title"]))
    names = r"[和与、]".join(owners)
    context = (rf"(?:下面|下图)是{names}(?:这(?:个)?[周月])?{verb}{item}的情况。"
               rf"(?:算一算,)?(?:他们|她们)?(?:分别|各自)?{verb}了?多少{unit}{item}\?")
    if not re.fullmatch(r"看图(?:写算式|列式(?:计算)?)。?", title) and not re.fullmatch(context, title):
        return None

    index = start // 6
    count_name = item[:1] if len(item) == 2 and item[0] == item[1] else item
    match = re.fullmatch(
        rf"图中{owners[index]}([二两三四五六七八九十]|[2-9]|10)行(?:{item}|{count_name})数为?"
        rf"([1-9][0-9]{{0,2}}(?:、[1-9][0-9]{{0,2}}){{1,9}}),共({_NUM})。"
        rf"接受([0-9+×÷=-]+)(或其他正确对应图意的算式)?。",
        _text(rule["basis"]),
    )
    if not match:
        return None
    n, raw, total, example, alternatives = match.groups()
    counts = list(map(int, raw.split("、")))
    if len(counts) != (int(n) if n.isdigit() else parse_chinese_integer(n)) or sum(counts) != int(total):
        return None
    if example not in _forms(counts, rule["ordered_factors"]):
        return None
    row, col = divmod(index, cols)
    return {**rule, "kind": "written_equation", "equation_examples": [example],
            "position_hint": f"从上到下第{row+1}行，从左到右第{col+1}列",
            "result_unit": "", "printed_unit": unit, "compound_counts": counts,
            "compound_alternatives": bool(alternatives)}


def judge(rule: dict, expr: str) -> list[tuple[str, str]]:
    """Score only a complete observed row. An unfamiliar decomposition needs a teacher."""
    review = [("uncertain", "check_solution")] * 6
    counts = rule.get("compound_counts")
    examples = rule.get("equation_examples")
    if (not tokens(expr) or not isinstance(counts, list) or not 2 <= len(counts) <= 10
            or any(type(v) is not int or not 0 < v < 1000 for v in counts)
            or not isinstance(rule.get("ordered_factors"), bool)
            or not isinstance(examples, list) or len(examples) != 1 or not isinstance(examples[0], str)):
        return review
    forms = _forms(counts, rule["ordered_factors"])
    if examples[0] not in forms:
        return review
    allowed = forms if rule.get("compound_alternatives") is True else examples
    correct = ("correct", "equation_match")
    if expr in allowed:
        return [correct] * 6
    if expr.partition("=")[0] in {s.partition("=")[0] for s in allowed}:
        return [correct] * 5 + [("incorrect", "equation_mismatch")]
    return review

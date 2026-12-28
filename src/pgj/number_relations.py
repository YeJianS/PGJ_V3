"""Deterministic number constraints from reviewed rules, never from example answers."""

from __future__ import annotations

import re
from collections import Counter

from .canonical import normalize_text, parse_chinese_integer

KIND = "number_relation"
_N = r"(?:0|[1-9][0-9]{0,5})"
_POS = r"[1-9][0-9]{0,5}"
_SLOT = "{{slot}}"
_DIVISION = re.compile(
    rf"(?:开放数字作答,答案不唯一:)?本行的除数([^与]+)与商(.+?)应为正整数,"
    rf"二者乘积须等于已印刷的总数({_POS})(?:;示例不是唯一取值或固定行序,须将两格一起核对)?。?"
)
_DIV_LABEL = re.compile(
    rf"({_POS})÷(?:_+|□)=(?:_+|□)\(第({_POS})组:(除数|商)\)(?:,仅抄此处的一个手写数字)?"
)
_COLUMN = rf"(?:[左右]列为)?{_POS}÷□=□\(共{_POS}行\)"
_DIV_STEM = re.compile(rf"{_COLUMN}(?:[,、;]{_COLUMN})*[,;。]每行算式(?:答案不唯一且)?(?:不能|不可|不得)重复。?")
_SCALED = re.compile(
    rf"按空位顺序读(?:两个数a、b|被减项因数a与减项因数b);只要({_POS})×a([+-])\1×b=\1×({_N}),"
    rf"即a\2b=\3(?:即可|即符合等式)。(?:不要求固定拆法。|不限制为某一组数字。)?(?:须联系两个数判分。)?"
)
_PRODUCT = re.compile(
    rf"两(?:空|数)相乘(?:必须|须)?等于({_POS})。(?:因数可换序(?:,不单独用取值范围判分)?。)?"
)
_OFFSET_PRODUCT = re.compile(
    rf"两(?:空|数)相乘再加({_N})等于({_N}),所以乘积必须是({_POS})。"
    rf"(?:接受所有合乎等式的整数因数组合。)?"
)
_POSITIVE_PRODUCT = re.compile(
    rf"(?:开放填空:)?(?:两数|两空|[\u4e00-\u9fff]{{1,8}}数与[\u4e00-\u9fff]{{1,8}}数)"
    rf"均为正整数且乘积(?:为|等于)({_POS})(?:即可)?。?"
)
_PAIR = re.compile(
    rf"两空分别填({_N})(?:和|、)({_N})(?:\(|,)顺序可互换"
    rf"(?:,\1、\2或\2、\1均对;|且)不可重复(?:填同一个数)?"
    rf"(?:,图中∠\1和∠\2均为({_POS})°([直钝锐])角)?\)?。?"
)
_UNSUPPORTED = re.compile(
    r"连线|画一画|画图|画线|作图|画出|奇数|偶数|至少|至多|不超过|[大小]于|位数|取值范围|不相同|"
    r"不同|互异|不等于|不能为|从小到大|从大到小|按大小|从左到右依次|解释|写出理由|[<>≤≥]"
)


def _text(text: str) -> str:
    return normalize_text(text, math=False)


def _printed_equation(fields: list[dict]) -> str | None:
    """Both templates must locate their own slot, in order, in the same equation."""
    templates = []
    for field in fields:
        template = _text(field.get("display_template", "")).replace("___", "□")
        template = template.replace("({{slot}})", _SLOT).replace("(□)", "□")
        if template.count(_SLOT) != 1 or template.count("□") != 1:
            return None
        templates.append(template)
    first, second = templates
    if first.index(_SLOT) > first.index("□") or second.index(_SLOT) < second.index("□"):
        return None
    printed = first.replace(_SLOT, "□")
    return printed if printed == second.replace(_SLOT, "□") else None


def _division(match: re.Match, question: dict, ids: list[str]) -> dict | None:
    """Recover every row with the same printed dividend for a no-repeat exercise."""
    if list(match.groups()[:2]) != ids:
        return None
    total = match[3]
    stem = _text(question.get("stem", ""))
    rows = {}
    for field in question["fields"]:
        label = field.get("prompt_label", "")
        row = _DIV_LABEL.fullmatch(_text(label)) if isinstance(label, str) else None
        if not row or row[1] != total:
            continue
        template = field.get("display_template", "")
        if not isinstance(template, str):
            return None
        if template:
            printed = _text(template).replace("({{slot}})", _SLOT)
            expected = (rf"{total}÷{_SLOT}=?" if row[3] == "除数"
                        else rf"(?:(?:{total}÷□)?=|==){_SLOT}(?:\(第{row[2]}个等号右边\))?")
            if not re.fullmatch(expected, printed):
                return None
        group = rows.setdefault(int(row[2]), {})
        if row[3] in group:
            return None
        group[row[3]] = field.get("field_id")
    pairs = [[row.get("除数"), row.get("商")] for row in rows.values()]
    names = [fid for pair in pairs for fid in pair]
    if (ids not in pairs or not all(isinstance(name, str) and name for name in names)
            or len(names) != len(set(names))):
        return None
    if not stem and len(pairs) == 1:
        return {"op": "product", "target": int(total), "positive": True}
    # Do not silently discard a cross-row condition or overlook an unlocated row.
    groups = re.findall(rf"({_POS})÷□=□\(共({_POS})行\)", stem)
    counts = [int(n) for value, n in groups if value == total]
    if (counts != [len(pairs)] or set(rows) != set(range(1, len(pairs) + 1))
            or not _DIV_STEM.fullmatch(stem)):
        return None
    return {"op": "product", "target": int(total), "positive": True,
            "peers": [pair for pair in pairs if pair != ids]}


def _constraint(basis: str, ids: list[str], question: dict, fields: list[dict]) -> dict | None:
    if match := _DIVISION.fullmatch(basis):
        return _division(match, question, ids)
    if basis.startswith("条件联动空"):
        prefix = "条件联动空(" + "、".join(ids) + "):"
        if not basis.startswith(prefix):
            return None
        basis = basis[len(prefix):]
    if match := _PAIR.fullmatch(basis):
        if match[1] == match[2] or basis.count("(") != basis.count(")"):
            return None
        if match[3]:
            degrees = int(match[3])
            if not {"直": degrees == 90, "锐": degrees < 90, "钝": 90 < degrees < 180}[match[4]]:
                return None
        if any(re.search(r"[÷×=+-]", _text(f.get("display_template", ""))) for f in fields):
            return None
        return {"op": "unordered", "target": sorted([int(match[1]), int(match[2])])}
    if question.get("stem"):
        return None
    if match := _POSITIVE_PRODUCT.fullmatch(basis):
        # These blanks are names of quantities, not a supplied arithmetic example.
        if any(re.search(r"[÷×=+-]", _text(f.get("display_template", ""))) for f in fields):
            return None
        return {"op": "product", "target": int(match[1]), "positive": True}
    equation = _printed_equation(fields)
    if not equation:
        return None
    if match := _SCALED.fullmatch(basis):
        factor, sign, target = match.groups()
        if ("被减项" in basis and sign != "-") or equation != f"{factor}×{target}={factor}×□{sign}{factor}×□":
            return None
        return {"op": "sum" if sign == "+" else "difference", "target": int(target)}
    if match := _PRODUCT.fullmatch(basis):
        rhs = re.fullmatch(rf"□×□=({_N})(?:×({_N}))?", equation)
        if rhs and int(rhs[1]) * int(rhs[2] or 1) == int(match[1]):
            return {"op": "product", "target": int(match[1])}
    if match := _OFFSET_PRODUCT.fullmatch(basis):
        offset, total, target = match.groups()
        if equation == f"□×□+{offset}={total}" and int(total) - int(offset) == int(target):
            return {"op": "product", "target": int(target)}
    return None


def project_relation(rule: dict, question: dict) -> dict | None:
    """The caller verifies teacher approval. Preserve the original rule and field order."""
    ids = rule.get("field_ids")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not False
            or rule.get("ordered_factors", False) is not False or rule.get("unit")
            or not isinstance(ids, list) or len(ids) != 2 or ids[0] == ids[1]
            or not all(isinstance(fid, str) and fid for fid in ids)
            or not isinstance(rule.get("basis"), str)):
        return None
    fields = question.get("fields")
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields):
        return None
    indices = [i for i, field in enumerate(fields) if field.get("field_id") in ids]
    if len(indices) != 2 or indices[1] != indices[0] + 1:
        return None
    pair = [fields[i] for i in indices]
    if [f["field_id"] for f in pair] != ids or any(
        f.get("slot_kind") not in (None, "integer", "open_question")
        or f.get("response_mode", question.get("response_mode")) not in (None, "objective")
        for f in pair
    ):
        return None
    context = [question.get("title", ""), question.get("stem", "")]
    context.extend(f.get(k, "") for f in pair for k in ("prompt_label", "question_text", "display_template"))
    if not all(isinstance(t, str) for t in context):
        return None
    if _UNSUPPORTED.search("".join(context)) or pair[0].get("question_text", "") != pair[1].get("question_text", ""):
        return None
    relation = _constraint(_text(rule["basis"]), ids, question, pair)
    if not relation or ("重复" in "".join(context) and "peers" not in relation):
        return None
    return {**rule, "kind": KIND, "relation": relation}


_FACT = r"([1-9])×([1-9])=([1-9][0-9]?)"
_DIGIT = "[一二三四五六七八九]"
_CHANT = re.compile(rf"({_DIGIT})({_DIGIT})得?({_DIGIT}?十{_DIGIT}?|{_DIGIT})")
_FIXED_ROW = re.compile(
    rf"得数({_POS})的两道算式口诀不同:([1-9]×[1-9])=\1\(([^()]+)\)与([1-9]×[1-9])=\1\(([^()]+)\),"
    r"左右两个算式各填一道,顺序可互换(?:;允许\2与\4的任意位置组合)?。"
)
_CHOSEN_ROW = re.compile(
    r"(第[一二三四五六七八九十0-9]+行)圆圈内自选一个数,需存在两道口诀不同的乘法算式得数相等。"
    r"常用选择\(限于已学的([1-9])~([1-9])口诀范围\):(.+?)等;所填两道算式积都等于圆圈内数且口诀不同即可。"
)


def _valid_example(target: int, values: tuple[str, ...], low: int, high: int) -> bool:
    a, b, x, c, d, y = map(int, values)
    return (x == y == target == a * b == c * d and all(low <= n <= high for n in (a, b, c, d))
            and sorted((a, b)) != sorted((c, d)))


def _product_row(first: str, second: str) -> tuple[dict, str] | None:
    """Require agreement of both reviewed bases. Only a mandatory list closes the solution set."""
    if match := _FIXED_ROW.fullmatch(first):
        number, first_fact, first_chant, second_fact, second_chant = match.groups()
        target = int(number)
        pairs = []
        for fact, label in ((first_fact, first_chant), (second_fact, second_chant)):
            a, b = map(int, fact.split("×"))
            chant = _CHANT.fullmatch(label)
            if not chant or (a, b, target) != tuple(map(parse_chinese_integer, chant.groups())):
                return None
            pairs.append(sorted((a, b)))
        required = re.fullmatch(rf"两个算式须分别为{_FACT}与{_FACT},口诀不同即可,位置不限。", second)
        if not required or not _valid_example(target, required.groups(), 1, 9):
            return None
        stated = sorted(sorted(map(int, pair)) for pair in (required.groups()[:2], required.groups()[3:5]))
        if sorted(pairs) != stated:
            return None
        return {"target": target, "pairs": stated}, ""
    match = _CHOSEN_ROW.fullmatch(first)
    other = re.fullmatch(
        r"第三、四个乘数所组成的两道算式积须等于圆圈内自选的数,且两道算式口诀不同"
        rf"\(如({_POS}):([1-9])×([1-9])与([1-9])×([1-9])\)。", second,
    )
    if not match or not other:
        return None
    row, lower, upper, examples = match.groups()
    low, high = int(lower), int(upper)
    for example in examples.split("、"):
        values = re.fullmatch(rf"({_POS})\({_FACT}与{_FACT}\)", example)
        if not values or not _valid_example(int(values[1]), values.groups()[1:], low, high):
            return None
    n, a, b, c, d = other.groups()
    if not _valid_example(int(n), (a, b, n, c, d, n), low, high):
        return None
    # Count unordered facts, independently of the voluntary examples above.
    counts = Counter(a * b for a in range(low, high + 1) for b in range(a, high + 1))
    return {"range": [low, high], "targets": sorted(n for n, count in counts.items() if count >= 2)}, row


def _product_slots(fields: list[dict], spec: dict, row: str) -> bool:
    """Locate both equations and, when present, the student's independently written target."""
    expected = []
    if row:
        expected.append((row + "圆圈中自选的得数", _SLOT + "(自选得数)"))
    target = spec.get("target", "该数")
    for index, ordinal in enumerate("一二三四"):
        label = f"得数是{target}的第{ordinal}个乘数"
        formula = "□×" + _SLOT if index % 2 else _SLOT + "×□"
        suffix = "(得数为圆圈内自选数)" if row else f"(与□×□得数同为{target})"
        if index >= 2:
            suffix = "(另一算式)"
            label += suffix
        expected.append((label, formula + suffix))
    actual = []
    for field in fields:
        if (field.get("slot_kind") not in ("integer", "open_question")
                or field.get("response_mode") not in (None, "objective") or field.get("question_text")
                or not isinstance(field.get("prompt_label"), str) or not isinstance(field.get("display_template"), str)):
            return False
        actual.append((_text(field["prompt_label"]), _text(field["display_template"])))
    return actual == expected


def project_product_pairs(question: dict, rules: list[dict]) -> dict[str, dict]:
    """Project linked rules from an approved key without merging or renumbering their fields."""
    if (not isinstance(question.get("title"), str) or question.get("stem")
            or question.get("response_mode") not in (None, "objective")
            or not re.fullmatch(r"(?:[0-9]+[.、])?填算式。?\(得数相同,口诀不同\)。?",
                                _text(question["title"]))):
        return {}
    fields = question.get("fields") or []
    if any(not isinstance(f, dict) or not isinstance(f.get("field_id"), str) for f in fields):
        return {}
    if any(not isinstance(r, dict) or not isinstance(r.get("rule_id"), str)
           or not isinstance(r.get("field_ids"), list)
           or not all(isinstance(fid, str) and fid for fid in r["field_ids"]) for r in rules):
        return {}
    positions = {f["field_id"]: i for i, f in enumerate(fields)}
    counts = Counter(fid for rule in rules for fid in rule["field_ids"])
    index = {r["rule_id"]: r for r in rules}
    if len(index) != len(rules) or len(fields) != len(positions):
        return {}
    projected = {}
    for right in rules:
        if not isinstance(right.get("basis"), str):
            continue
        ref = re.fullmatch(r"【标准结果】同([^:]+):(.+)", _text(right["basis"]))
        if not ref or not (left := index.get(ref[1])):
            continue
        if any(r.get("kind") != "open_question" or r.get("requires_solution") is not False
               or r.get("ordered_factors") is not False or r.get("unit")
               or not isinstance(r.get("basis"), str) for r in (left, right)):
            continue
        ids = left["field_ids"] + right["field_ids"]
        if (len(right["field_ids"]) != 2 or len(ids) not in (4, 5)
                or any(counts[i] != 1 or i not in positions for i in ids)):
            continue
        start = positions[ids[0]]
        row_fields = fields[start:start + len(ids)]
        if [f["field_id"] for f in row_fields] != ids:
            continue
        parsed = _product_row(_text(left["basis"]).removeprefix("【标准结果】"), ref[2])
        if not parsed or not _product_slots(row_fields, *parsed):
            continue
        relation = {"op": "product_pairs", "fields": ids, **parsed[0]}
        for r in (left, right):
            projected[r["rule_id"]] = {**r, "kind": KIND, "relation": relation}
    return projected


def _number(value: str | None) -> int | None:
    if not isinstance(value, str):
        return None
    text = value if value.isascii() and value.isdigit() else _text(value)
    return int(text) if re.fullmatch(_N, text) else None


def _grade_product_pairs(rule: dict, numbers: list[int], readings: dict[str, str | None]) -> tuple[str, str]:
    spec = rule["relation"]
    ids = spec["fields"]
    own = dict(zip(rule["field_ids"], numbers))
    row = [own[fid] if fid in own else _number(readings.get(fid)) for fid in ids]
    if None in row:
        return "uncertain", "relation_peers"
    left, right = sorted(row[-4:-2]), sorted(row[-2:])
    current, other = (left, right) if ids[0] in own else (right, left)
    if "pairs" in spec:
        if current not in spec["pairs"]:
            return "incorrect", "relation_mismatch"
    else:
        target = row[0]
        low, high = spec["range"]
        if target not in spec["targets"]:
            return "uncertain", "relation_target"
        if not low <= current[0] <= current[1] <= high:
            return "incorrect", "relation_mismatch"
        if current[0] * current[1] != target:
            if other[0] * other[1] != target:
                return "uncertain", "relation_target"
            return "incorrect", "relation_mismatch"
    if current == other:
        return "uncertain", "relation_duplicate"
    return "correct", "relation_match"


def grade_relation(
    rule: dict, literals: list[str | None], *, readings: dict[str, str | None] | None = None,
) -> tuple[str, str]:
    """Judge each reviewed group as a unit. Never infer a missing answer or assign blame to one field."""
    if rule.get("kind") != KIND or len(literals) != len(rule["field_ids"]):
        return "uncertain", "relation_incomplete"
    if "" in literals:
        return "uncertain", "required_blank" if all(x == "" for x in literals) else "relation_incomplete"
    numbers = list(map(_number, literals))
    if None in numbers:
        return "uncertain", "relation_incomplete"
    if readings is not None and any(
        fid in readings and _number(readings[fid]) != n for fid, n in zip(rule["field_ids"], numbers)
    ):
        return "uncertain", "relation_incomplete"
    relation = rule["relation"]
    if relation["op"] == "product_pairs":
        return _grade_product_pairs(rule, numbers, readings or {})
    a, b = numbers
    computed = {"product": a * b, "sum": a + b, "difference": a - b, "unordered": sorted([a, b])}
    if (relation.get("positive") and min(a, b) <= 0) or computed[relation["op"]] != relation["target"]:
        return "incorrect", "relation_mismatch"
    # An ordered (divisor, quotient) pair is one equation. Swapping it makes a different row.
    unresolved = False
    for left, right in relation.get("peers", []):
        row = [(readings or {}).get(fid) for fid in (left, right)]
        if "" in row:
            continue  # An observed blank cannot be a complete duplicate.
        x, y = map(_number, row)
        if (x, y) == (a, b):
            return "uncertain", "relation_duplicate"
        if x in (a, None) and y in (b, None):
            unresolved = True
    return ("uncertain", "relation_peers") if unresolved else ("correct", "relation_match")

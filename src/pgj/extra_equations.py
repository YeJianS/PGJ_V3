"""Narrow projections for reviewed references with independent structural checks.

Keep placement separate from the reference. Numeric examples are never used as
position hints. The caller enforces approval and excludes drawing instructions.
"""

from __future__ import annotations

import re
from fractions import Fraction
from itertools import pairwise

from .canonical import normalize_text, parse_chinese_integer, parse_integer_answer
from .written_equations import KIND

_N = r"(?:0|[1-9][0-9]{0,4})"
_POSITIVE = r"[1-9][0-9]{0,4}"
_FRACTION = rf"{_N}/{_POSITIVE}"
_SHARE = re.compile(rf"(?<![0-9./+-]){_FRACTION}(?![0-9./+-])")
_UNIT = r"(?:毫米|厘米|分米|千米|米|mm|cm|dm|km|m|千克|克|元|角|[个只件段份袋盒盘盆箱排行列本支颗根朵把瓶笼张棵块条辆人组次架片])"
_SUB = re.compile(r"^\(([1-9][0-9]?)\)")
_FRAME = re.compile(r"^([左中右])框第([1-9][0-9]?)行")
_DIAGRAM = re.compile(r"画|作图|绘制|连一连|连线|用线|圈一圈|圈出|涂|标出|标记|分割|划线|划出|分界线")
_CONSTRAINT = re.compile(
    r"禁|不得|必须|务必|仅限|不允许|只能|只可|只许|不能|不接受|不计|不算|不认|不可|"
    r"还要|还需|须写|要求写|需要写|另需|写出|计算过程|分步计算|同时|否则|扣分|限制|按顺序|倒序"
)


def _text(text: str) -> str:
    return normalize_text(text, math=False)


def _fraction_value(text: str) -> Fraction | None:
    """A written equality must be true in full. Never select just its last fraction."""
    if re.fullmatch(_FRACTION, text):
        return Fraction(text)
    if text.count("=") != 1:
        return None
    expression, answer = text.split("=")
    if not re.fullmatch(_FRACTION, answer):
        return None
    term = rf"(?:{_FRACTION}|{_N})"
    if not re.fullmatch(rf"{term}(?:[+-]{term}){{1,8}}", expression):
        return None
    total = sum(Fraction(t) for t in re.findall(rf"[+-]?{term}", expression))
    return total if total == Fraction(answer) else None


def normalize_extra_reading(text: str, rule: dict) -> str | None:
    """Only for the two projected choice shapes. Unknown notation stays undecided."""
    if (not isinstance(text, str) or len(text) > 256 or not isinstance(rule, dict)
            or rule.get("kind") != "choice"):
        return None
    value = _text(text)
    if rule.get("extra_choice") == "divisors":
        return value if re.fullmatch(_N, value) else None
    if rule.get("extra_choice") == "fraction":
        if len(value) > 2 and value[0] == "$" and value[-1] == "$":
            value = value[1:-1]
        value = re.sub(
            rf"(?<![0-9])\\(?:d?frac)\{{({_N})\}}\{{({_POSITIVE})\}}(?![0-9])", r"\1/\2", value
        )
        parsed = _fraction_value(value)
        return str(parsed) if parsed is not None else None
    return None


def _fraction_choice(rule: dict, question: dict, field: dict, basis: str) -> dict | None:
    # Require an explicit remainder problem and agreement between the printed
    # shares, stated answer, and every complete arithmetic example.
    title = _text(question.get("title", ""))
    prompt = _text(field.get("question_text", ""))
    if (title.count("其余") != 1 or "分数" not in field["prompt_label"] or "几分之几" not in prompt
            or _text(field["display_template"]) != prompt + "{{slot}}" or "直接答" not in basis):
        return None
    if any(not 1 <= int(n) <= question["fields"].index(field) for n in re.findall(r"第\(([0-9]{1,5})\)题", basis)):
        return None
    shares = _SHARE.findall(title.partition("其余")[0])
    if not shares or len(shares) != title.count("/") or any(not 0 < Fraction(s) < 1 for s in shares):
        return None
    remaining = 1 - sum(map(Fraction, shares))
    if remaining <= 0:
        return None
    first = basis.partition("。")[0]
    explicit = _SHARE.findall(first)
    if len(explicit) != 1 or Fraction(explicit[0]) != remaining or not first.endswith(explicit[0]):
        return None
    formulas = re.findall(r"[0-9/+-]+=[0-9/]+", basis)
    if not formulas or len(formulas) != basis.count("=") or any(_fraction_value(s) != remaining for s in formulas):
        return None
    rest = re.sub(r"[0-9/+-]+=[0-9/]+", "", basis)
    others = _SHARE.findall(rest)
    if len(others) < 2 or len(others) != rest.count("/") or any(Fraction(v) != remaining for v in others):
        return None
    counts = [int(v) for v in re.findall(rf"({_N})份", rest)]
    if counts and (not counts[0] or [Fraction(v, counts[0]) for v in counts[1:]] != [*map(Fraction, shares), remaining]):
        return None
    return {**rule, "kind": "choice", "extra_choice": "fraction", "accepted": [str(remaining)]}


def _divisor_choice(rule: dict, field: dict, basis: str) -> dict | None:
    label, template = _text(field["prompt_label"]), _text(field["display_template"])
    if ("平均分" not in label or "({{slot}})" not in template or not label.endswith(template.replace("{{slot}}", ""))
            or "开放填空" not in basis or "无需列式" not in basis or "因数" not in basis):
        return None
    # An example and an explicit exhaustive list have different semantics.
    allowed = re.search(rf"({_POSITIVE})的因数:可填({_POSITIVE}(?:、{_POSITIVE})+)(?=\(|。)", basis)
    layout = re.search(rf"({_POSITIVE})行×({_POSITIVE})列=({_POSITIVE})", basis)
    if not allowed or not layout or basis.count("可填") != 1 or basis.count("=") != 1:
        return None
    total = int(allowed[1])
    if int(layout[1]) * int(layout[2]) != total or int(layout[3]) != total:
        return None
    options = allowed[2].split("、")
    expected = [str(d) for d in range(2, total + 1) if total % d == 0]
    if sorted(options, key=int) != expected:
        return None
    sample = re.search(rf"答案填({_POSITIVE}),每[^0-9,。]+含({_POSITIVE})", basis)
    if sample and (sample[1] not in options or int(sample[1]) * int(sample[2]) != total):
        return None
    if ("答案填" in basis and not sample) or len(re.findall(r"[0-9]+", basis)) != len(options)+4+2*bool(sample):
        return None
    return {**rule, "kind": "choice", "extra_choice": "divisors", "accepted": options}


def _position(question: dict, field: dict) -> str | None:
    fields = question["fields"]
    labels = [_text(field.get(k, "")) for k in ("prompt_label", "question_text")]
    if any(re.match(r"^\([0-9]+\)", text) and not _SUB.match(text) for text in labels):
        return None
    sub = {m[1] for text in labels if (m := _SUB.match(text))}
    if sub:
        if len(sub) != 1:
            return None
        number = sub.pop()
        lines = [f for f in fields if f.get("slot_kind") == "open_question"]
        if len(lines) > 1 and lines.index(field) + 1 != int(number):
            return None
        for sibling in fields:
            if sibling is field or sibling.get("slot_kind") in ("choice", "integer"):
                continue
            for key in ("prompt_label", "question_text"):
                match = _SUB.match(_text(sibling.get(key, "")))
                if match and match[1] == number:
                    return None
        return f"小题（{number}）的算式"
    if len(fields) == 1:
        return "本题作答处"
    cols = question.get("layout_cols")
    if type(cols) is not int or cols < 1 or cols > len(fields):
        return None
    if any(f.get("slot_kind") != "open_question" for f in fields):
        return None
    row, col = divmod(fields.index(field), cols)
    return f"从上到下第{row+1}行，从左到右第{col+1}列"


def _written(rule: dict, examples: list[str], hint: str, unit: str = "", printed: str = "") -> dict:
    return {**rule, "kind": KIND, "equation_examples": examples, "ordered_factors": rule.get("ordered_factors", False),
            "result_unit": unit, "printed_unit": printed, "position_hint": hint}


def _sequence(rule: dict, question: dict, field: dict, basis: str) -> dict | None:
    """Certify a continuation against its own column of printed arithmetic progressions."""
    label = _text(field["prompt_label"])
    frame = _FRAME.match(label)
    if (not frame or "规律" not in question["title"] or "接写" not in label or not basis.startswith("【标准结果】")
            or "单位" in basis or "□÷□=□" not in label
            or _text(field["display_template"]) != "({{slot}})÷({{slot}})=({{slot}})"):
        return None
    cols, fields = question.get("layout_cols"), question["fields"]
    if type(cols) is not int or cols not in (2, 3) or len(fields) % cols:
        return None
    sides = "左右" if cols == 2 else "左中右"
    if frame[1] not in sides:
        return None
    height = len(fields) // cols
    row = int(frame[2])
    start = sides.index(frame[1]) * height
    if not 1 <= row <= height or fields[start + row - 1] is not field:
        return None
    values = []
    for index, other in enumerate(fields[start:start+height], 1):
        printed = _text(other.get("prompt_label", ""))
        given = re.fullmatch(rf"({_POSITIVE})÷({_POSITIVE})=", printed)
        if not given:
            if (other.get("slot_kind") != "open_question" or len(values) < 3
                    or not printed.startswith(f"{frame[1]}框第{index}行")):
                return None
            continue
        if (index != len(values)+1 or other.get("slot_kind") != "integer"
                or _text(other.get("display_template", "")) != printed+"{{slot}}"):
            return None
        dividend, divisor = map(int, given.groups())
        if dividend % divisor:
            return None
        values.append((dividend, divisor, dividend // divisor))
    expected, steps = [], []
    for series in zip(*values):
        differences = {b-a for a, b in pairwise(series)}
        if len(differences) != 1:
            return None
        steps.append(differences.pop())
        expected.append(series[0] + (row - 1) * steps[-1])
    a, b, c = expected
    if min(expected) <= 0 or min(steps) < 0 or not any(steps) or a != b * c:
        return None
    example = f"{a}÷{b}={c}"
    if (frame[0]+"接写:"+example+"。" not in basis or basis.count("=") < 2
            or re.findall(rf"(?<![0-9.×÷+=/-]){_N}÷{_N}={_N}(?![0-9.×÷+=/(-])", basis)
            != [example] * basis.count("=")):
        return None
    for index, (name, term, step) in enumerate(zip(("被除数", "除数", "商"), expected, steps, strict=True)):
        key = "(?<!被)" + name
        if any(int(n) != step for n in re.findall(rf"{key}(?:依次|继续)?加([0-9]+)", basis)):
            return None
        for claim in re.findall(rf"{key}(?:都是|均为|仍为|为)([0-9]+(?:、[0-9]+)*)", basis):
            expected_values = [v[index] for v in values] if "、" in claim else [term]
            if claim.split("、") != list(map(str, expected_values)):
                return None
        if any((int(prev), int(delta)) != (term-step, step)
               for prev, delta in re.findall(rf"{key}比([0-9]+)大([0-9]+)", basis)):
            return None
    for numbers in re.findall(r"被除数、除数、商须为([0-9、]+)", basis):
        if numbers != f"{a}、{b}、{c}":
            return None
    if "须" in re.sub(r"被除数、除数、商须为[0-9、]+", "", basis):
        return None
    return _written(rule, [example], frame[0])


def _mnemonic(rule: dict, field: dict, basis: str, hint: str) -> dict | None:
    label = _text(field["prompt_label"]).removesuffix(":")
    if _text(field["display_template"]) != label+"{{slot}}":
        return None
    digit = "[一二三四五六七八九]"
    mnemonic = re.fullmatch(rf"({digit})({digit})得?({digit}?十{digit}?|{digit})", label)
    if not mnemonic:
        return None
    a, b, total = map(parse_chinese_integer, mnemonic.groups())
    if not a or not b or a*b != total:
        return None
    example = f"{a}×{b}={total}"
    if not basis.startswith("【标准结果】"+example) or label not in basis or "单位" in basis:
        return None
    facts = basis.replace(f"(按口诀“{label}”顺序列式)", "").replace(f"不得写成加法{a}+{b}。", "")
    rest = facts.replace(f"积必须等于{total}", "").replace("必须是乘法算式", "")
    if _CONSTRAINT.search(rest) or "须" in rest:
        return None
    reverse = f"{b}×{a}={total}"
    options = {example, reverse} if "交换" in facts else {example}
    values = re.findall(rf"(?<![0-9.×÷+=/-]){_N}×{_N}={_N}(?![0-9.×÷+=/(-])", facts)
    if len(values) < 2 or len(values) != basis.count("=") or set(values) != options:
        return None
    if any(v != str(total) for v in re.findall(r"积必须等于([0-9]+)", basis)):
        return None
    projected = _written(rule, [example], hint)
    if rule.get("ordered_factors") and reverse != example and reverse in options:
        # The rubric and the ordering flag agree only on the canonical order.
        projected["review_equations"] = [reverse]
    return projected


_EXAMPLE = re.compile(
    rf"(?<![0-9.×÷+=/-])(?P<expr>(?P<a>{_N})(?P<op>[×÷+-])(?P<b>{_N})"
    rf"(?P<rest>(?:\+{_N}){{0,14}})=(?P<c>{_N}))(?![0-9.×÷+=/-])(?:\((?P<unit>{_UNIT})\))?"
)


def _methods(basis: str, matches: list[re.Match], ordered: bool) -> tuple[list[str], set[str]] | None:
    """Check every equality, including prohibited reversals and inverse verifications."""
    primary = matches[0]
    a, op, b, result = primary.group("a", "op", "b", "c")
    if primary["rest"] or parse_integer_answer("written", primary["expr"]).state != "integer":
        return None
    examples, units = [], set()
    disallowed = 0
    for match in matches:
        expr = match["expr"]
        reversed_expr = f"{b}{op}{a}={result}"
        prefix = basis[:match.start()]
        suffix = basis[match.end():]
        if (suffix.startswith("(") and not suffix.startswith("(乘法交换律,两序等价)")) or re.match(_UNIT, suffix):
            return None
        if prefix.endswith("严禁写份数在前的"):
            if op != "×" or not ordered or a == b or expr != reversed_expr:
                return None
            disallowed += 1
            continue
        if prefix.endswith(("验算", "想乘法:")):
            if op != "÷" or "唯一" not in basis or expr not in {f"{b}×{result}={a}", f"{result}×{b}={a}"}:
                return None
            continue
        if expr != primary["expr"]:
            commuted = expr == reversed_expr and (op == "+" or (op == "×" and not ordered))
            terms = expr.split("=")[0].split("+")
            repeated = op == "×" and match["c"] == result and len(terms) == int(b) and set(terms) == {a}
            if not commuted and not repeated:
                return None
        if match["unit"]:
            units.add(match["unit"])
        if expr not in examples:
            examples.append(expr)
    if not examples or examples[0] != primary["expr"] or disallowed != basis.count("严禁写份数在前的"):
        return None
    return examples, units


def _quantities(first: re.Match, direct: str, notes: str, unit: str) -> bool:
    """Separate counts from rates. A number mentioned in another role cannot justify an operand."""
    a, op, b, result = first.group("a", "op", "b", "c")
    for text in direct.split("；"):
        numbers = re.findall(r"[0-9]+", text)
        if not set(numbers) <= {a, b} or (len(numbers) >= 2 and set(numbers) != {a, b}):
            return False
    all_values = set(re.findall(r"[0-9]+", direct + "；" + notes))
    if not {a, b} <= all_values <= {a, b, result}:
        return False
    if not unit:
        # The quotient may also be described as a number of equal groups.
        if (any(v != a for v in re.findall(r"([0-9]+)里面有", notes))
                or any(v != (b, result) for v in re.findall(r"([0-9]+)个([0-9]+)", notes))):
            return False
        remaining = notes.replace(f"{a}里面有{b}个{result}", "").replace(f"{b}个{result}", "")
        return (op == "÷" and set(re.findall(r"[0-9]+", remaining)) == {result}
                and all(v == a for v in re.findall(r"被除数是([0-9]+)", direct))
                and all(v == b for v in re.findall(r"(?<!被)除数是([0-9]+)", direct)))
    if op == "×":
        for n, item in re.findall(rf"([0-9]+)({_UNIT})", direct + "；" + notes):
            if n not in ({a, result} if item == unit else {b}):
                return False
    if op == "÷":
        if any(v != f"{a}÷{b}" for v in re.findall(r"[0-9]+÷[0-9]+", notes)):
            return False
        for m in re.finditer(rf"([0-9]+)({_UNIT})(/?)", notes):
            prefix = re.split("[,。;、(]", notes[:m.start()])[-1]
            if m[2] == unit:
                expected = result
            elif m[3] or "每" in prefix or "平均分给" in prefix:
                expected = b
            else:
                expected = a
            if m[1] != expected:
                return False
    return True


def _intervals(first: re.Match, direct: str, prose: str) -> tuple[str, str] | None:
    """In a line of n objects, there are n−1 equal gaps between the endpoints."""
    a, b, result, unit = first.group("a", "b", "c", "unit")
    objects = re.match(rf"【标准结果】({_POSITIVE})个([^0-9,。]{{1,8}})之间", prose)
    if not objects or not unit or first["op"] != "×" or int(objects[1]) != int(b)+1:
        return None
    name, count = objects[2], f"{objects[1]}个{objects[2]}"
    if (count not in direct or f"第一个{name}" not in direct or f"最后一个{name}" not in direct
            or f"{a}{unit}" not in direct or "之间" not in direct
            or not all(token in prose for token in (f"{b}个间隔", f"每个间隔{a}{unit}", f"共{result}{unit}"))):
        return None
    if any(count not in s or f"{a}{unit}" not in s for s in direct.split("；") if name in s):
        return None
    return direct.replace(count, ""), prose.replace(count, "")


_COUNT = r"(?:[一二两三四五六七八九]|[一二三四五六七八九]?十[一二三四五六七八九]?|[1-9][0-9]?)"


def _count(value: str) -> int | None:
    return int(value) if value.isascii() else parse_chinese_integer(value)


def _grouping(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """A division by groups and a division by group size have different answer units."""
    label = _text(field["prompt_label"])
    picture = re.match(rf"第({_COUNT})幅图\(({_POSITIVE})({_UNIT})", label)
    groups = re.search(rf"分({_COUNT})({_UNIT})", label)
    if (not picture or not groups or "除法算式" not in label or "平均分" not in question["title"]
            or _text(field["display_template"]) != "({{slot}})" or field.get("question_text")
            or _count(picture[1]) != question["fields"].index(field)+1):
        return None
    n, unit, container = picture[2], picture[3], groups[2]
    if (unit == container or not basis.startswith(f"【标准结果】第{picture[1]}幅图共{n}{unit}")
            or _CONSTRAINT.search(basis.replace(f"总数{n}必须数对", "")) or "单位" in basis or "答语" in basis
            or any(v != n for v in re.findall(r"总数([0-9]+)", basis))):
        return None
    formulas = list(_EXAMPLE.finditer(basis))
    if len(formulas) != 2 or basis.count("=") != len(formulas):
        return None
    first, other = formulas
    b, c = first["b"], first["c"]
    if (first["expr"] != f"{n}÷{b}={c}" or first["unit"] != unit or _count(groups[1]) != int(b)
            or int(b) * int(c) != int(n) or f"每{container}{c}{unit}" not in basis):
        return None
    options = {first["expr"]: unit}
    if basis[:other.start()].endswith("验算"):
        if ("已是平均分" not in basis or f"{container}各{c}{unit}" not in basis or f"共{b}{container}" not in basis
                or other["expr"] != f"{b}×{c}={n}" or other["unit"]):
            return None
    else:
        # Independently count the unequal source groups and verify both readings of the regrouping.
        before, _, after = basis.partition("改成平均分")
        sizes = re.findall(rf"([0-9]+){unit}", before)[1:]
        if ("不是平均分" not in before or "也可" not in after or "改成平均分" not in question["title"]
                or len(set(sizes)) < 2 or len(sizes) != int(b) or sum(map(int, sizes)) != int(n)
                or f"{b}{container}每{container}{c}{unit}" not in after
                or f"每{c}{unit}一{container}分{b}{container}" not in after
                or other["expr"] != f"{n}÷{c}={b}" or other["unit"] != container or b == c):
            return None
        options[other["expr"]] = container
    out = _written(rule, list(options), hint, unit)
    if len(options) > 1:
        out["equation_units"] = options
    return out


def _word_problem(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """Earlier keys put a single solution and its closing sentence in the same field."""
    requirement = re.search(r"(?:并|;(?:须|要求)写出算式、计算(?:过程)?和)答语$", basis)
    if not requirement or field.get("display_template") or not field.get("question_text"):
        return None
    content = basis[:requirement.start()]
    prefix, marker, method = content.partition(",列式")
    match = _EXAMPLE.match(method)
    if (not marker or not match or content.count("=") != 1 or _CONSTRAINT.search(content)
            or parse_integer_answer("written", match["expr"]).state != "integer"):
        return None
    a, op, b, result = match.group("a", "op", "b", "c")
    body = _SUB.sub("", _text(field["question_text"]))
    label = _SUB.sub("", _text(field["prompt_label"]))
    title = _text(question["title"])
    if body.count("?") != 1 or not set(re.findall("[0-9]+", label)) <= set(re.findall("[0-9]+", body)):
        return None
    tail = method[match.end():]
    sample = re.fullmatch(rf"(?:,用口诀[一二三四五六七八九十得]+)?,答([^0-9,。;]{{0,10}})({_N})({_UNIT})", tail)
    if sample:
        unit = sample[3]
        if result != sample[2] or match["unit"] not in (None, unit):
            return None
    elif not match["unit"] and re.fullmatch(_UNIT, tail):
        unit = tail
    else:
        return None
    if not re.search(rf"(?:多少|几){unit}", body) and not (unit == "元" and "多少钱" in body):
        return None
    # Cross-check named categories against the stated capacities in the stem.
    rates = re.findall(rf"([A-Z])种[^0-9,。]{{0,6}}每({_UNIT})[^0-9,。]{{0,4}}({_N}){unit}", title)
    price = re.search(rf"({_N})元/({_UNIT})", prefix)
    if rates:
        requested = re.findall("[A-Z]", body)
        relevant = [(name, size, n) for name, size, n in rates if name in requested]
        if requested != [x[0] for x in relevant] or requested != re.findall("[A-Z]", prefix):
            return None
        if op == "×" and len(relevant) == 1:
            _, size, capacity = relevant[0]
            if (capacity != a or f"每{size}{a}{unit}" not in prefix
                    or re.findall("[0-9]+", prefix) != [a, b] or re.findall("[0-9]+", body) != [b]
                    or f"{b}{size}" not in prefix or f"{b}{size}" not in body):
                return None
        elif op == "+" and len(relevant) == 2 and "各" in body:
            if re.findall("[0-9]+", body) != ["1"] or [x[2] for x in relevant] != [a, b] or any(
                    f"{name}种1{size}{n}{unit}" not in prefix or f"1{size}" not in body
                    for name, size, n in relevant):
                return None
        else:
            return None
    elif price and "买" in body and not re.search("[A-Z]种|[0-9]+元", title):
        if op == "×":
            if (price[1] != a or unit != "元" or f"{b}{price[2]}" not in prefix or f"{b}{price[2]}" not in body
                    or re.findall("[0-9]+", prefix) != [a, b] or re.findall("[0-9]+", body) != [b]):
                return None
        elif op == "÷":
            ref = re.match(r"用\(([0-9]{1,2})\)的", prefix)
            if (price[1] != b or price[2] != unit or f"{a}元" not in prefix or "全部" not in body or not ref
                    or not 1 <= int(ref[1]) <= question["fields"].index(field)):
                return None
        else:
            return None
    elif op == "÷" and f"{a}里面有几个{b}" in prefix:
        if (re.findall("[0-9]+", re.sub(r"\([0-9]+\)班", "", body)) != [a, b] or "每" not in body
                or re.sub(r"^[0-9]+[.、]", "", title) != body):
            return None
    else:
        return None
    if op == "×" and not rule.get("ordered_factors"):
        return None
    out = {**_written(rule, [match["expr"]], hint, unit), "require_answer": True, "answer_unit": unit}
    if sample:
        out["answer_sample"] = "".join(sample.groups())
    return out


def _subtraction_count(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """Repeated subtraction checks the quotient. Its zero is not the answer to the count question."""
    label = _text(field["prompt_label"])
    pair = re.match(rf"({_POSITIVE})连续减多少({_UNIT})({_POSITIVE})", label)
    if (not pair or not label.endswith("得数是0?") or label != _SUB.sub("", _text(field.get("question_text", "")))
            or "列式计算" not in question["title"] or _text(field["display_template"]) != "({{slot}})"
            or _CONSTRAINT.search(basis) or "单位" in basis or basis.count("=") != 3):
        return None
    total, unit, delta = pair.groups()
    count, remainder = divmod(int(total), int(delta))
    if remainder or not 2 <= count <= 16:
        return None
    expr = f"{total}÷{delta}={count}"
    expected = [f"减{count}{unit}{delta}", f"共减{count}{unit}", f"结果为{count}{unit}",
                f"列式{expr}({unit})", f"验证{total}" + f"-{delta}"*count + "=0"]
    if (not basis.startswith("【标准结果】") or "得数是0" not in basis or not all(value in basis for value in expected)
            or basis.count(expr) != 2 or re.findall("[0-9]+", label) != [total, delta, "0"]):
        return None
    return _written(rule, [expr], hint, unit)


def _compact_product(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """Check a selected subset, its per-group count, and a printed-unit product."""
    parts = basis.removesuffix("。").split(",")
    if (len(parts) != 3 or _CONSTRAINT.search(basis) or "单位" in basis or rule.get("ordered_factors")
            or "□○□=□" not in field["prompt_label"]):
        return None
    group = re.search(rf"({_POSITIVE})({_UNIT})", parts[0])
    rate = re.fullmatch(rf"每({_UNIT})({_POSITIVE})({_UNIT})", parts[1])
    if not group or not rate or group[2] != rate[1]:
        return None
    count, size, unit = group[1], rate[2], rate[3]
    expr = f"{size}×{count}={int(size)*int(count)}"
    stem = _text(question.get("stem", ""))
    # A bracket may select a subset of a larger drawing; the stem and key must independently agree.
    if (parts[2] != expr + unit or "括" not in parts[0] or "只含" not in parts[0]
            or not re.search(rf"仅括[^0-9,。]*{count}{group[2]}", stem) or not re.search(rf"{group[0]}{size}", stem)
            or _text(field["display_template"]) != "{{slot}}"+f"({unit})"
            or not _text(field["prompt_label"]).endswith(f"□○□=□({unit})")
            or f"多少{unit}" not in field.get("question_text", "")):
        return None
    return _written(rule, [expr], hint, "", unit)


def _regular_price(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """The discount never applies when the stated purchase is below its threshold."""
    stem = _text(question.get("stem", ""))
    prompt = _SUB.sub("", _text(field.get("question_text", "")))
    price = re.search(rf"原价每({_UNIT})({_POSITIVE})元", stem)
    threshold = re.search(rf"买({_POSITIVE})({_UNIT})及以上", stem)
    discount = re.search(rf"每({_UNIT})优惠({_POSITIVE})元", stem)
    if (not price or not threshold or not discount or price[1] != threshold[2] or price[1] != discount[1]
            or not rule.get("ordered_factors") or _text(field["display_template"]) != "{{slot}}"
            or _SUB.sub("", _text(field["prompt_label"])) != prompt or not prompt.endswith("多少元?")):
        return None
    unit, a = price.groups()
    bought = re.match(rf"买({_POSITIVE}){unit}", prompt)
    if (not bought or int(bought[1]) >= int(threshold[1]) or int(discount[2]) >= int(a)
            or re.findall("[0-9]+", stem) != [a, threshold[1], discount[2]]):
        return None
    b, total = bought[1], str(int(a)*int(bought[1]))
    prefix, _, instructions = basis.partition("允许解法:")
    matches = list(_EXAMPLE.finditer(instructions))
    if (not matches or matches[0]["expr"] != f"{a}×{b}={total}" or len(matches) != basis.count("=")
            or f"{b}{unit}不满{threshold[1]}{unit}" not in prefix or price[0] not in prefix or f"共{total}元" not in prefix
            or f"结果{total}正确" not in instructions or "单位“元”" not in instructions):
        return None
    restrictions = ("不能优惠", f"乘法必须每{unit}{a}元在前、{b}{unit}在后", f"只能写{a}×{b},不能写{b}×{a}")
    rest = basis
    for note in restrictions:
        if rest.count(note) != 1:
            return None
        rest = rest.replace(note, "")
    valid = _methods(instructions, matches, True)
    if not valid or valid[1] != {"元"} or _CONSTRAINT.search(rest) or basis.count("单位") != 1:
        return None
    return _written(rule, valid[0], hint, "元")


def _one_step(rule: dict, question: dict, field: dict, basis: str, hint: str) -> dict | None:
    """Accept a reviewed reference only when quantities, arithmetic, task and units agree."""
    if not basis.startswith("【标准结果】") or basis.count("【标准结果】") != 1:
        return None
    label = _SUB.sub("", _text(field["prompt_label"]))
    body = _SUB.sub("", _text(field.get("question_text", "")))
    title = re.sub(r"^[0-9]+[.、]", "", _text(question["title"]))
    template = _text(field["display_template"])
    if not re.fullmatch(rf"(?:(?:列式|算式):)?□(?:\({_UNIT}\))?|\(□\)", template.replace("{{slot}}", "□")):
        return None
    matches = list(_EXAMPLE.finditer(basis))
    if not matches or len(matches) != basis.count("="):
        return None
    first = matches[0]
    a, op, b, result = first.group("a", "op", "b", "c")
    ordered = rule.get("ordered_factors", False)
    methods = _methods(basis, matches, ordered)
    if not methods:
        return None
    examples, units = methods
    # Honor explicit factor order; a contrary condition cannot be silently relaxed.
    prose = _EXAMPLE.sub("", basis)
    if op == "×":
        if re.search(r"在前|在后|严禁", basis) and not ordered:
            return None
        if ordered and (re.search(r"换序|交换|两序", basis) or "每份数" not in basis or "在前" not in basis):
            return None
        if not ordered and f"{b}×{a}={result}" not in examples:
            return None
        prose = prose.replace(f"乘法必须每份数{a}在前、份数{b}在后", "").replace("严禁写份数在前的", "")
    if _CONSTRAINT.search(prose) or "须" in prose or op == "-":
        return None
    if "答语" in basis:
        # Some layouts have a second, separately graded final-answer blank.
        other = question["fields"][question["fields"].index(field)+1:]
        sub = _SUB.match(_text(field["prompt_label"]))
        if (not sub or not other or other[0].get("slot_kind") != "integer"
                or not _text(other[0].get("prompt_label", "")).startswith(sub[0]+"答:")
                or re.findall(r"答语填([0-9]+)", basis) != [result]):
            return None
    # Require a numeric standard or a separately repeated canonical equation.
    direct = title + "；" + label + "；" + body
    if "间隔" in prose:
        intervals = _intervals(first, direct, prose)
        if not intervals:
            return None
        direct, prose = intervals
    standard = re.match(rf"【标准结果】(?:共|一共有|商是)?({_N})({_UNIT})(?![×÷+=-])", prose)
    if "间隔" in prose:
        standard = re.search(rf"共({_N})({_UNIT})。", prose)
    if standard:
        if standard[1] != result:
            return None
        units.add(standard[2])
    elif basis.count(first["expr"]) < 2 and f"结果为{result}" not in basis:
        return None
    if any(n != result for n in re.findall(r"(?:结果为?|答案|商是|填|得商?)([0-9]+)", prose)):
        return None
    listed = re.findall(r"】\(([0-9]+)\)", prose)
    if listed and any(not hint.startswith(f"小题（{n}）") for n in listed):
        return None
    notes = re.sub(r"】\([0-9]+\)", "】", prose)
    # A unit after an empty pair of parentheses must be written. A unit
    # printed after the final square must never be demanded a second time.
    markers = re.findall(rf"(?:单位(?:是|为|:)?|括号里填)“?({_UNIT})", basis)
    if len(markers) != len(re.findall(r"单位(?![/】要])|括号里填", basis)):
        return None
    units.update(markers)
    asked = set(re.findall(rf"(?:多少|几)({_UNIT})", direct))
    asked.update(re.findall(rf"\?({_UNIT})(?=。|,|；|$)", direct))
    boxes = re.findall(rf"□○□=□\(({_UNIT}?)\)", label + body)
    if (label + body).count("□") != 3 * len(boxes):
        return None
    right = re.search(rf"\}}\}}\(({_UNIT})\)$", template)
    if right:
        boxes.append(right[1])
    printed = boxes[0] if boxes else ""
    if len(set(boxes)) > 1 or (printed and printed not in units):
        return None
    if units:
        if len(units) != 1 or units != asked:
            return None
        if op == "×" and ordered:
            unit = next(iter(units))
            amounts = re.findall(rf"每[^0-9,。:、;]{{1,8}}?({_N}){unit}", body + "。" + basis)
            if not amounts or set(amounts) != {a}:
                return None
    elif op != "÷" or title != "列式计算。" or not re.search(r"商是几|里面有[0-9]+个几", label):
        return None
    unit = next(iter(units), "")
    stem = _text(question.get("stem", "")).split(";")[0]
    if op == "+" and stem and re.findall(rf"([0-9]+){unit}", stem) != [a, b, result]:
        return None
    if op == "÷" and stem and re.findall("[0-9]+", stem) != [a]:
        return None
    if not _quantities(first, direct, notes, unit):
        return None
    projected = _written(rule, examples, hint, "" if printed else unit, printed)
    if ((not unit and f"结果为{result}" in basis and "口诀" in basis)
            or (f"答案{result}{unit}即可给分" in basis and "列式" not in direct)):
        projected["allow_result"] = True
    return projected


def _selected(rule: dict, question: dict) -> tuple[dict, str] | None:
    if not isinstance(rule, dict) or not isinstance(question, dict):
        return None
    ids, fields = rule.get("field_ids"), question.get("fields")
    if (rule.get("kind") != "open_question" or not isinstance(ids, list) or len(ids) != 1
            or not isinstance(ids[0], str) or not ids[0] or not isinstance(fields, list)
            or not isinstance(rule.get("requires_solution"), bool) or not isinstance(rule.get("ordered_factors", False), bool)
            or not isinstance(rule.get("basis"), str) or not isinstance(question.get("title"), str)
            or not isinstance(question.get("stem", ""), str) or not question["title"].strip()
            or rule.get("unit") or rule.get("accepted")):
        return None
    if any(not isinstance(f, dict) or not isinstance(f.get("field_id"), str)
           or any(not isinstance(f.get(k, ""), str) for k in ("prompt_label", "display_template", "question_text"))
           for f in fields):
        return None
    if len({f["field_id"] for f in fields}) != len(fields):
        return None
    selected = [f for f in fields if f["field_id"] == ids[0]]
    if len(selected) != 1:
        return None
    field = selected[0]
    if (field.get("slot_kind") != "open_question"
            or field.get("response_mode", question.get("response_mode")) not in (None, "objective")
            or not field.get("prompt_label", "").strip()):
        return None
    basis = _text(rule["basis"])
    printed = " ".join((question["title"], question.get("stem") or "", field["prompt_label"],
                        field.get("question_text", ""), field.get("display_template", "")))
    if (_DIAGRAM.search(printed + basis) or _CONSTRAINT.search(printed)
            or re.search(r"不唯一|任选|自选|举例|至少|至多|最少|最多|按比例|误差", printed + basis)
            or re.search(r"[0-9]\s+[0-9]", basis)):
        return None
    return field, basis


def project_subtraction(rule: dict, question: dict) -> dict | None:
    """Keep a remainder of zero separate from the count in the preceding answer blank."""
    selected = _selected(rule, question)
    if not selected or not rule["requires_solution"]:
        return None
    field, basis = selected
    index = question["fields"].index(field)
    sub = _SUB.match(_text(field["prompt_label"]))
    hint = _position(question, field)
    if (not index or not sub or not hint or "用减法表示" not in field["prompt_label"]
            or "用减法表示" not in field.get("question_text", "")
            or _text(field.get("display_template", "")) != "用减法表示:{{slot}}"
            or not basis.startswith("【标准结果】") or "逐步连减" not in basis or _CONSTRAINT.search(basis)):
        return None
    above = question["fields"][index-1]
    label = _text(above.get("prompt_label", ""))
    template = _text(above.get("display_template", ""))
    suffix = re.search(rf"\(\{{\{{slot\}}\}}\)({_UNIT})。?$", template)
    if (above.get("slot_kind") != "integer" or above.get("response_mode") not in (None, "objective")
            or not label.startswith(sub[0]) or label != sub[0]+_text(above.get("question_text", ""))
            or not suffix or not label.endswith(template.replace("{{slot}}", "")) or _DIAGRAM.search(label)):
        return None
    unit = suffix[1]
    chains = re.findall(rf"(?<![0-9+-]){_POSITIVE}(?:-{_POSITIVE}){{2,16}}=0(?![0-9])", basis)
    if len(chains) != 2 or chains[0] != chains[1]:
        return None
    start, *decrements = map(int, chains[0].split("=")[0].split("-"))
    step, count = decrements[0], len(decrements)
    if (start != step*count or len(set(decrements)) != 1 or basis.count("=") != count+3
            or sorted(map(int, re.findall("[0-9]+", _SUB.sub("", label)))) != [step, start]):
        return None
    division = f"{start}÷{step}={count}"
    steps = [f"{x}-{step}={x-step}" for x in range(start, 0, -step)]
    examples = list(_EXAMPLE.finditer(basis))
    conclusion = re.search(r"即([^。]+)。", basis)
    constraints = basis.partition("【关键要求】")[2]
    if (not conclusion or f"{count}{unit}" not in conclusion[1]
            or re.findall("[0-9]+", conclusion[1]) not in ([str(count)], [str(start), str(count)])
            or any(n != "1" for n in re.findall(rf"每轮每{_UNIT}分([0-9]+){unit}", constraints))
            or not constraints or any(n != "0" for n in re.findall(r"减到([0-9]+)", constraints))):
        return None
    remaining = re.sub(rf"每轮每{_UNIT}分1{unit}|减到0", "", constraints)
    if set(re.findall("[0-9]+", remaining)) != {str(step)}:
        return None
    if ([m["expr"] for m in examples] != [division, *steps] or examples[0]["unit"] != unit
            or any(m["unit"] for m in examples[1:]) or f"等价写法{division}" not in basis
            or f"一共减了{count}次" not in basis or f"减{step}" not in basis
            or f"结果须带单位“{unit}”" not in basis or f"{chains[0]}({unit})" not in basis
            or "须" in basis.replace(f"结果须带单位“{unit}”", "")):
        return None
    return {**rule, "kind": "worked_solution", "position_hint": hint, "subtraction_steps": steps,
            "subtraction_chain": chains[0], "expected_count": count, "answer_unit": unit,
            "count_field_id": above["field_id"], "review_equations": [division]}


def project_extra(rule: dict, question: dict) -> dict | None:
    """Project one reviewed written response. Never infer its rubric from a bare answer."""
    selected = _selected(rule, question)
    if not selected:
        return None
    field, basis = selected
    if "{{slot}}" not in field.get("display_template", ""):
        hint = _position(question, field)
        if hint and rule["requires_solution"]:
            return _word_problem(rule, question, field, basis, hint)
        return None
    if not rule["requires_solution"]:
        if _CONSTRAINT.search(basis):
            return None
        if _FRAME.match(_text(field["prompt_label"])):
            return _sequence(rule, question, field, basis)
        if "须" in basis:
            return None
        return _divisor_choice(rule, field, basis) or _fraction_choice(rule, question, field, basis)
    hint = _position(question, field)
    if not hint:
        return None
    if "口诀" in question["title"] and "乘法算式" in question["title"]:
        return _mnemonic(rule, field, basis, hint)
    if "平均分" in question["title"] and "除法算式" in field["prompt_label"]:
        return _grouping(rule, question, field, basis, hint)
    if "连续减" in field["prompt_label"]:
        return _subtraction_count(rule, question, field, basis, hint)
    if "优惠" in question.get("stem", ""):
        return _regular_price(rule, question, field, basis, hint)
    if not basis.startswith("【标准结果】"):
        return _compact_product(rule, question, field, basis, hint)
    return _one_step(rule, question, field, basis, hint)

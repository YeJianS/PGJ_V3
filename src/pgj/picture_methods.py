"""Check counts in reviewed pictures and construct only the decompositions they support."""

from __future__ import annotations

import re

from .canonical import normalize_text

_POS = r"[1-9][0-9]?"
_NAME = r"[\u4e00-\u9fff]{1,8}"
_UNIT = r"(?:厘米|分米|米|根|名|条|支|盆|个|块|朵|只|颗)"
_Methods = tuple[int, str, list[list[str]]]


def _products(a: int, b: int, c: int, d: int, unit: str) -> _Methods:
    s, t = a*b, c*d
    total = s+t
    first, second, last = f"{a}×{b}={s}", f"{c}×{d}={t}", f"{s}+{t}={total}"
    methods = [[first, second, last], [second, first, last],
               [f"{a}×{b}+{c}×{d}={total}"], [f"{c}×{d}+{a}×{b}={total}"]]
    if b+d <= 18:
        methods.append(["+".join([str(a)]*b + [str(c)]*d) + f"={total}"])
    return total, unit, methods


def _two_groups(title: str, label: str, text: str, basis: str) -> _Methods | None:
    """Two categories with different amounts per item."""
    pair = re.fullmatch(
        rf"{_NAME}里有({_POS})只({_NAME})和({_POS})只({_NAME}),(一共有多少({_UNIT})({_NAME})\?)", title
    )
    if pair and text == "算一算:" + pair[5] and re.fullmatch(r"算一算(?:\(列式解答\))?", label):
        n, one, m, two, _, unit, part = pair.groups()
        amounts = re.findall(rf"([一-龥]+)每只({_POS}){unit}{part}:", basis)
        if len(amounts) != 2 or [name for name, _ in amounts] != [one, two] or one == two:
            return None
        a, c = (int(x) for _, x in amounts)
        if (f"{one}画{a}{unit}{part}画{n}只" not in basis or f"{two}画{c}{unit}{part}画{m}只" not in basis
                or "每份数" not in basis or "只数在后" not in basis):
            return None
        return _products(a, int(n), c, int(m), unit)
    polygon = re.fullmatch(
        rf"(?:左|右)图:({_POS})个({_NAME})和({_POS})个({_NAME}),(一共有多少({_UNIT}){_NAME}\?列式:)", text
    )
    if not polygon or title != "看图列式计算。" or label != polygon[5]:
        return None
    n, one, m, two, _, unit = polygon.groups()
    sides = {"三角形": 3, "正方形": 4, "长方形": 4, "五边形": 5, "六边形": 6}
    if one not in sides or two not in sides or one == two or "每份数在前" not in basis:
        return None
    a, c = sides[one], sides[two]
    if any(f"每个{kind}用{size}{unit}、共{count}个" not in basis
           for kind, size, count in ((one, a, n), (two, c, m))):
        return None
    total, unit, methods = _products(a, int(n), c, int(m), unit)
    if "允许等价列式" in basis and methods[0][-1] in basis:
        methods.append([methods[0][-1]])
    return total, unit, methods


def _shared_edges(title: str, label: str, text: str, basis: str) -> _Methods | None:
    """Each extra polygon reuses one side of the preceding one."""
    count = re.search(rf"各拼了({_POS})个(三角形|正方形|五边形|六边形)。$", title)
    if not count or not re.fullmatch(rf"{_NAME}是这样拼的:\(图\){_NAME}用了多少根小棒\?", text):
        return None
    n = int(count[1])
    edges = {"三角形": 3, "正方形": 4, "五边形": 5, "六边形": 6}[count[2]]
    add = edges-1
    if (not 2 <= n <= 16 or f"{n}个{count[2]}连续拼" not in label or "多少根小棒" not in label
            or f"图中{n}个{count[2]}一字排开、相邻共用一条边" not in basis
            or f"第1个用{edges}根,其后每增1个{count[2]}只添{add}根" not in basis):
        return None
    total = edges+add*(n-1)
    methods = [[f"{add}×{n-1}+{edges}={total}"], [str(edges) + f"+{add}"*(n-1) + f"={total}"]]
    if "按等价解接受" in basis:
        methods.append([f"{n-1}×{add}+{edges}={total}"])
    return total, "根", methods


def _rows(title: str, label: str, text: str, basis: str) -> _Methods | None:
    question = re.fullmatch(rf"图中一共有多少(名|个|只|盆){_NAME}\?", label)
    if not question or text != title or not title.endswith(label) or "按行数为" not in basis:
        return None
    counts = [(int(i), int(n)) for i, n in re.findall(rf"第({_POS})行({_POS})[人只个盆]", basis)]
    if not 2 <= len(counts) <= 16 or [i for i, _ in counts] != list(range(1, len(counts)+1)):
        return None
    total = sum(n for _, n in counts)
    return total, question[1], [["+".join(str(n) for _, n in seq) + f"={total}"]
                               for seq in (counts, reversed(counts))]


def _intervals(title: str, label: str, text: str, basis: str) -> _Methods | None:
    if not text.endswith(label.removeprefix(label.split(")")[0]+")")) or "多长?" not in label:
        return None
    item = re.search(
        rf"每([个块根])({_NAME})宽({_POS})(厘米|分米|米),每两\1\2间隔({_POS})\4,正好摆满", text
    )
    if not item or "间隔" not in basis or "每份数在前" not in basis:
        return None
    measure, kind, width, unit, gap = item.groups()
    match = re.search(
        rf"图中一共有({_POS}){measure}{kind},\1{measure}{kind}之间有({_POS})个间隔", basis
    )
    if not match or int(match[1]) != int(match[2])+1:
        return None
    a, b, c, d = int(width), int(match[1]), int(gap), int(match[2])
    total, unit, methods = _products(a, b, c, d, unit)
    methods.append([f"{a+c}×{d}={(a+c)*d}", f"{(a+c)*d}+{a}={total}"])
    if f"最后一{measure}{kind}{a}{unit}" not in basis:
        return None
    return total, unit, methods


def _frame(title: str, label: str, text: str, basis: str) -> _Methods | None:
    """Confirm both full outer rows and the repeated, shorter middle rows."""
    q = re.fullmatch(rf"(?:下面)?一共摆了多少({_UNIT}){_NAME}\?", title)
    if not q or title != label or text not in (title, title + "(看图列式解答)"):
        return None
    unit = q[1]
    m = re.search(
        rf"上下两行每行({_POS}){unit}共2行,中间({_POS})行每行({_POS}){unit}共\2行", basis
    )
    if not m or "每份数在前" not in basis:
        return None
    width, middle, short = map(int, m.groups())
    if middle > 16 or short >= width:
        return None
    height, hole = middle+2, width-short
    total, _, methods = _products(width, 2, short, middle, unit)
    area, empty = width*height, hole*middle
    if (f"补成每行{width}{unit}共{height}行" not in basis
            or f"中间空缺每行{hole}{unit}共{middle}行" not in basis
            or f"左右每列{height}{unit}共{short}列" not in basis
            or f"每段{hole}{unit}共2段" not in basis):
        return None
    methods += [[f"{width}×2+{short}×{middle}={width*2}+{short*middle}={total}"],
                [str(width) + f"+{short}"*middle + f"+{width}={total}"],
                [f"{width}×{height}-{hole}×{middle}={area}-{empty}={total}"],
                [f"{height}×{short}+{hole}×2={height*short}+{hole*2}={total}"]]
    return total, unit, methods


def certify_picture(rule: dict, question: dict, field: dict) -> dict | None:
    if question.get("stem"):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", normalize_text(question["title"], math=False))
    label, text, basis = (normalize_text(s, math=False) for s in (
        field["prompt_label"], field["question_text"], rule["basis"]
    ))
    if (re.search(r"还要|还需|必须写|限用|禁止|不得|竖式|严禁(?!写)|答案不唯一|错误|只可|只准|只能|不允许", basis)
            or re.search(r"还要|还需|必须|限用|禁止|不得|竖式|严禁|只可|只准|只能|不允许|另[求写]", title+text+label)
            or re.search(r"\d\s+\d", basis)
            or not re.fullmatch(r"(?:列式:)?\{\{slot\}\}", normalize_text(field.get("display_template", ""), math=False))):
        return None
    for verify in (_two_groups, _shared_edges, _rows, _intervals, _frame):
        info = verify(title, label, text, basis)
        if not info:
            continue
        result, unit, methods = info
        if not all(int(x) == result for x in re.findall(r"结果(?:必须等于|为)?([0-9]+)", basis)):
            return None
        required = {s for s in re.findall(rf"单位(?:为|:)?[“\"]?({_UNIT})", basis)}
        if required and required != {unit}:
            return None
        stated = re.search(r"(?:【标准结果】(?:一共|通道长)?|^共摆了)([0-9]+)(" + _UNIT + ")", basis)
        if not stated or int(stated[1]) != result or stated[2] != unit:
            return None
        proven = {e for method in methods for e in method}
        displayed = re.findall(r"[0-9]+(?:[+×÷-][0-9]+)+(?:=[0-9]+(?:[+×÷-][0-9]+)*)+", basis)
        if not displayed or sum(s.count("=") for s in displayed) != basis.count("="):
            return None
        review = set()
        for expr in set(displayed) - proven:
            # A worked example can itself contradict a later factor-order requirement.
            m = re.fullmatch(r"([0-9]+)×([0-9]+)=([0-9]+)", expr)
            if not m or f"{m[2]}×{m[1]}={m[3]}" not in proven or "每份数在前" not in basis:
                return None
            review.add(expr)
        if not any(path[-1] in displayed for path in methods):
            return None
        return {"total": str(result), "unit": unit, "methods": methods,
                "aliases": ["人"] if unit == "名" and f"{result}人" in basis else [],
                "review_equations": sorted(review)}
    return None

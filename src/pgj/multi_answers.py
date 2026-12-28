"""Reviewed two-part solutions, with separate ownership for alternative lines.

Derive both steps from the question and check the entire approved basis. The
reader only gets position hints. Unknown methods and surplus text need review.
"""

from __future__ import annotations

import re

from .canonical import matches_with_pinyin, normalize_text

_P = r"[1-9][0-9]{0,3}"
_N = rf"(?:0|{_P})"
_NAME = r"[\u4e00-\u9fff]{1,8}?"
_UNIT = r"[个只件份袋盒盘箱本支颗根朵把瓶张棵块条辆枚片面串幅枝]"
_SLOT = "{{slot}}"
_OK = ("correct", "equation_match")
_BAD = ("incorrect", "equation_mismatch")
_CHECK = ("uncertain", "check_solution")
_CHECK_UNIT = ("uncertain", "check_unit")


def _text(value: str) -> str:
    return normalize_text(value.strip(), math=False)


def _step(value: int, unit: str, forms: list[str], labels=(), replies=()) -> dict:
    quantity = f"{value}{unit}"
    return {"value": value, "unit": unit, "forms": forms, "labels": list(labels),
            "answers": [quantity, *(s.replace("{}", quantity) for s in replies)]}


def _share(title: str, stem: str, label: str, text: str, basis: str) -> list | None:
    m = re.fullmatch(
        rf"(?:一|1)([盒箱袋包盘])({_NAME})有({_P})({_UNIT}),({_P})\1\2有多少\4\?"
        rf"把这些\2平均分给({_P})([名个])(同学|学生|小朋友|孩子|人),每\7\8分到几\4\?", text)
    if not m or title != text or stem not in ("", text):
        return None
    box, item, each, unit, count, people, classifier, group = m.groups()
    if label != item + "两问应用题":
        return None
    total = int(each) * int(count)
    share, rem = divmod(total, int(people))
    first, second = f"{each}×{count}", f"{total}÷{people}"
    if rem or basis != f"两问应用题,需分别列式:{first}={total}{unit},{second}={share}{unit},并写答语":
        return None
    who = f"每{classifier}{group}"
    return [
        _step(total, unit, [first], ["总数", "一共"], [f"{count}{box}{item}有{{}}", "一共有{}", "共有{}"]),
        _step(share, unit, [second], [who, "每人"], [who + "分到{}", "每人分到{}", "每人{}"]),
    ]


def _discount(title: str, stem: str, label: str, text: str, basis: str) -> list | None:
    m = re.fullmatch(rf"({_NAME})店搞促销活动,原价每({_UNIT})({_P})元,现在买({_P})\2只要({_P})元。", title)
    if not m or text != stem or text != title + label:
        return None
    item, unit, old, count, price = m.groups()
    subject = f"现在每{unit}{item}"
    saving = f"每{unit}比原来便宜"
    if label != f"{subject}多少钱?{saving}多少钱?":
        return None
    now, rem = divmod(int(price), int(count))
    diff = int(old) - now
    first, second = f"{price}÷{count}", f"{old}-{now}"
    if rem or diff <= 0 or basis != (
        f"【标准结果】{subject}{now}元,{saving}{diff}元。【允许解法】第一步:{first}={now}(元);"
        f"第二步:{second}={diff}(元)。单位为元;若写“{first}={now}元,{second}={diff}元”即可,思路用算式体现即可。"
    ):
        return None
    return [
        _step(now, "元", [first], [subject, "现价"], [subject + "{}", f"现在每{unit}{{}}", "现价{}"]),
        _step(diff, "元", [second], [saving, "便宜"], [saving + "{}", "便宜了{}", "便宜{}"]),
    ]


def _tickets(title: str, stem: str, label: str, text: str, basis: str, table: list[dict]) -> list | None:
    if stem or not re.fullmatch(rf"{_NAME}购票。", title) or label != "(1)" + text:
        return None
    m = re.fullmatch(
        rf"({_P})个小朋友玩1次({_NAME})要({_P})元,\2的票价是多少元\?"
        rf"({_NAME})的票价比\2便宜({_P})元,\4的票价是多少元\?", text)
    if not m or m[2] == m[4]:
        return None
    count, a, total, b, diff = m.groups()
    for field, name in zip(table, (a, b), strict=True):
        slot = f"{name}每人每次({_SLOT})元"
        if (field.get("slot_kind") != "integer" or field.get("question_text")
                or _text(field["display_template"]) != slot
                or _text(field["prompt_label"]) != slot.replace(_SLOT, "")):
            return None
    price, rem = divmod(int(total), int(count))
    cheaper = price - int(diff)
    first, second = f"{total}÷{count}", f"{price}-{diff}"
    if rem or cheaper <= 0 or basis != (
        f"【标准结果】{a}票价每人每次{price}元,填入表格;{b}票价每人每次{cheaper}元,填入表格。"
        f"【允许解法】{a}:{first}={price}(元);{b}:{second}={cheaper}(元)。"
        "【关键要求】单位:元;两个票价都要填入表格对应括号内。"
    ):
        return None
    # The table keeps its own integer rules. These derived values must also
    # agree with those rules and the separate transcriptions of both boxes.
    return [_step(value, "元", [form], [name, name + "票价"],
                  [name + "{}", name + "的票价是{}", name + "每人每次{}"])
            for name, value, form in ((a, price, first), (b, cheaper, second))]


def _purchase(title: str, stem: str, label: str, text: str, basis: str) -> list | None:
    m = re.fullmatch(
        rf"(({_NAME})去{_NAME}店买一些{_NAME}),如果全买({_NAME}),需要({_P})元钱。"
        rf"[他她]觉得价格有点高,就买了同样数量的({_NAME})。\2(买了几({_UNIT})\5\?花了多少钱\?)", stem)
    if not m or label != "解答(写算式与答语)" or title != m[1] + "……" + m[6]:
        return None
    _, who, a, total, b, ask, unit = m.groups()
    prices = re.fullmatch(rf"{who}{re.escape(ask)}\({a}({_P})元/{unit},{b}({_P})元/{unit}\)", text)
    if not prices or a == b:
        return None
    old, new = map(int, prices.groups())
    count, rem = divmod(int(total), old)
    cost = count * new
    first, second = f"{total}÷{old}", f"{new}×{count}"
    saving = f"{total}-{first}×{old-new}"
    if rem or new >= old or basis != (
        f"【标准结果】{first}={count}({unit}),买{count}{unit}{b};{second}={cost}(元),花了{cost}元。"
        f"【多种允许的正确列式解法】{unit}数:{first}={count};钱数:{second}={cost}或{saving}等合理列式,结果正确即可。"
        f"【必要单位或关键要求】乘法列式须每份数在前({second}),{unit}数单位“{unit}”、钱数单位“元”;答案为{count}{unit}、{cost}元。"
    ):
        return None
    return [
        _step(count, unit, [first], [unit + "数", b], ["买了{}" + b, who + "买了{}" + b, "{}" + b]),
        _step(cost, "元", [second, saving], ["钱数", "总价"], ["花了{}", "一共花了{}", "花{}"]),
    ]


def _diagram_forms(description: str, methods: str, unit: str, total: int) -> list[str] | None:
    """Check the row counts, then each approved rearrangement against that figure."""
    rows = re.fullmatch(rf"顶层({_P}){unit},下面([1-9])行每行({_P}){unit},(.+)", description)
    tiers = re.fullmatch(
        rf"(?:金字塔形三层:)?顶层({_P}){unit}、中层({_P}){unit}、底层({_P}){unit},(.+)", description)
    extras = {}
    if rows:
        top, n, width = map(int, rows.groups()[:3])
        if top >= width:
            return None
        counts = [top] + [width] * n
        basic = {f"{width}×{n}+{top}", f"{top}+{width}×{n}"}
        gap = width - top
        columns = f"每列{n}{unit}的有{gap}列、每列{n+1}{unit}的有{top}列"
        a, b = f"{n}×{gap}", f"{n+1}×{top}"
        for form in (a + "+" + b, b + "+" + a):
            extras[f"也可按列数:{columns},{form}={total}"] = form
        rectangle = f"{width}×{n+1}-{gap}"
        extras[f"或{rectangle}={total}(补满{n+1}行再减去缺的{gap}{unit})"] = rectangle
    elif tiers:
        counts = list(map(int, tiers.groups()[:3]))
        top, middle, bottom = counts
        if not top < middle < bottom:
            return None
        basic = set()
        # A single central column, symmetric neighbours and two outer wings.
        if top == 1 and middle % 2 and bottom % 2 and bottom <= 9:
            heights = [sum(width > 2 * offset for width in counts) for offset in range(bottom // 2 + 1)]
            inner, outer = ("两" if n == 2 else str(n) for n in (middle - top, bottom - middle))
            columns = (f"中间列{heights[0]}{unit}、左右相邻{inner}列各{heights[1]}{unit}、"
                       f"最外{outer}列各{heights[-1]}{unit}")
            form = "+".join(map(str, [heights[0], *(h for h in heights[1:] for _ in range(2))]))
            extras[f"按列数:{columns},{form}={total}"] = form
        if bottom - middle == middle - top:
            moved = bottom - middle
            form = f"{middle}×3"
            extras[(f"也可平移重排:把底层最外{moved}{unit}移到顶层,三行变为"
                    f"{middle}、{middle}、{middle},{form}={total}")] = form
    else:
        return None
    addition = "+".join(map(str, counts))
    if sum(counts) != total or (rows or tiers)[4] != f"{addition}={total}":
        return None
    basic.update((addition, "+".join(map(str, reversed(counts)))))
    head, *tail = methods.split(";")
    forms = [s.partition("=")[0] for s in head.split("、")]
    if (head != "、".join(f"{s}={total}" for s in forms)
            or not set(forms) <= basic or any(s not in extras for s in tail)):
        return None
    return forms + [extras[s] for s in tail]


def _diagram(title: str, fields: list[dict], start: int, basis: str) -> tuple[dict, list] | None:
    m = re.fullmatch(rf"下面两个({_NAME})分别展出了几({_UNIT})({_NAME})\?用算式表示。", title)
    if not m or len(fields) != 4 or start not in (0, 2):
        return None
    area, unit, exhibits = m.groups()
    item = None
    for index, f in enumerate(fields):
        name = f"{index // 2 + 1}号{area}"
        alt = index % 2 == 1
        prompt = "或写另一种算式" if alt else "写算式"
        question = name + (":或写出另一种算式。" if alt else f"展出了几{unit}{exhibits}?用算式表示。")
        label = re.fullmatch(rf"{name}({_NAME})数\({prompt}\)", _text(f["prompt_label"]))
        if (f.get("slot_kind") != "open_question" or _text(f["question_text"]) != question
                or _text(f["display_template"]) != ("或" if alt else "") + _SLOT
                or not label or not exhibits.endswith(label[1]) or item and label[1] != item):
            return None
        item = label[1]
    owner = f"{start // 2 + 1}号{area}"
    proof = re.fullmatch(
        rf"【标准结果】{owner}共({_P}){unit}。【数图核对】([^。]+)。【允许解法】([^。]+)。"
        rf"其他合理分块(?:、按行或按列计数、平移重排|计数)等价列式且结果\1正确即可。"
        rf"【关键要求】乘法每份数在前、份数在后,单位:{unit}。", basis)
    if not proof:
        return None
    total = int(proof[1])
    forms = _diagram_forms(proof[2], proof[3], unit, total)
    if not forms or len(set(forms)) < 2 or len(set(forms)) != len(forms):
        return None
    hints = [owner + "，" + pos + "，仅抄本行，不借用另一行"
             for pos in ("第一行", "印有“或”的另一行")]
    return {"alternatives": True, "steps": [_step(total, unit, forms)]}, hints


def project_multi(rule: dict, question: dict) -> dict | None:
    """Called only for approved answer keys, prior to looking at any readings."""
    ids, fields = rule.get("field_ids"), question.get("fields")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not True
            or rule.get("ordered_factors") is not True or rule.get("unit")
            or not isinstance(ids, list) or len(ids) not in (1, 2)
            or not isinstance(fields, list) or not fields or len(fields) > 20
            or not isinstance(rule.get("basis"), str) or not isinstance(question.get("title"), str)
            or not isinstance(question.get("stem", ""), str)
            or question.get("response_mode") not in (None, "objective")):
        return None
    if any(not isinstance(f, dict) or not isinstance(f.get("field_id"), str) or not f["field_id"].strip()
           or not all(isinstance(f.get(k, ""), str) for k in ("prompt_label", "question_text", "display_template"))
           or f.get("response_mode", question.get("response_mode")) not in (None, "objective") for f in fields):
        return None
    all_ids = [f["field_id"] for f in fields]
    if ids[0] not in all_ids or len(set(all_ids)) != len(fields):
        return None
    start = all_ids.index(ids[0])
    if all_ids[start:start + len(ids)] != ids:
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question["title"]))
    stem, basis = _text(question.get("stem", "")), _text(rule["basis"])
    required_numbers = {}
    if len(ids) == 2:
        if (stem or question.get("layout_cols") != 2
                or not all(f.get("display_template") and f.get("prompt_label") and f.get("question_text")
                           for f in fields) or not (pair := _diagram(title, fields, start, basis))):
            return None
        spec, hints = pair
    else:
        field = fields[start]
        if field.get("slot_kind") != "open_question":
            return None
        label, text, slot = (_text(field.get(k, "")) for k in ("prompt_label", "question_text", "display_template"))
        args = title, stem, label, text, basis
        if len(fields) == 1 and slot in ("", _SLOT):
            steps = _share(*args)
            if not steps and slot == _SLOT:
                steps = _discount(*args) or _purchase(*args)
            hints = ["两问的同一作答区，按原顺序逐行抄写两问"]
        elif (start == 2 and slot == _SLOT and question.get("layout_cols", 1) == 1
              and all(f.get("display_template") and f.get("prompt_label") for f in fields[:2])):
            steps = _tickets(*args, fields[:2])
            if not steps:
                return None
            required_numbers = {fid: step["value"] for fid, step in zip(all_ids[:2], steps, strict=True)}
            hints = ["第(1)小题表格外的两项票价算式区，不抄表格和下一小题"]
        else:
            return None
        if not steps or any(s["value"] > 9999 for s in steps):
            return None
        spec = {"alternatives": False, "steps": steps}
    return {**rule, "kind": "worked_solution", "multi_answer": spec, "position_hints": hints,
            **({"required_numbers": required_numbers} if required_numbers else {})}


_UNIT_TEXT = r"(?:[\u4e00-\u9fff]|[a-zA-Züāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]{1,8})"
_LINE = re.compile(rf"({_N}(?:[+×÷-]{_N}){{1,9}})=({_N})(?:\(({_UNIT_TEXT})\)|({_UNIT_TEXT}))?")


def _solution(steps: list[dict], literal: str, *, alternative=False) -> tuple[tuple[str, str], str]:
    """Consume every statement. A written conclusion must agree, even if optional."""
    if not isinstance(literal, str) or len(literal) > 512:
        return _CHECK, ""
    text = _text(";".join(literal.strip().splitlines()))
    text = re.sub(r"(?<=[0-9])\s*[xX*]\s*(?=[0-9])", "×", text)
    text = re.sub(r"(?<!\([12]\))(?<=[)\u4e00-\u9fff])(?=[0-9]+[+×÷-])", ";", text)
    if not text:
        return ("uncertain", "required_blank"), ""
    work, marker, conclusion = text.removeprefix("答:").partition("答")
    parts = [s for s in re.split(r"[;,。!、]+", work) if s]
    if len(parts) != len(steps):
        return _CHECK, ""
    covered = [False] * len(steps)
    if marker:
        replies = [s for s in re.split(r"[;,。!、]+", conclusion.removeprefix(":")) if s]
        if len(replies) == len(steps) and all(r in s["answers"] for r, s in zip(replies, steps)):
            covered = [True] * len(steps)
        elif len(replies) == 1 and replies[0] in steps[-1]["answers"][1:]:
            covered[-1] = True
        else:
            return _CHECK, ""
    verdict = _OK
    for i, (step, part) in enumerate(zip(steps, parts, strict=True)):
        if ":" in part:
            label, _, part = part.partition(":")
            if label not in step["labels"] and (alternative or label not in (f"第{'一二'[i]}步", f"({i+1})")):
                return _CHECK, ""
        if not alternative:
            part = part.removeprefix(f"({i+1})")
        m = _LINE.fullmatch(part)
        if not m:
            return _CHECK, ""
        form, value, paren, plain = m.groups()
        unit = paren or plain
        if (not unit and not covered[i]) or (unit and not matches_with_pinyin(unit, step["unit"])):
            return _CHECK_UNIT, ""
        if form not in step["forms"]:
            if (not alternative and re.fullmatch(rf"{_P}×{_P}", form)
                    and "×".join(reversed(form.split("×"))) in step["forms"]):
                verdict = ("incorrect", "factor_order")
            else:
                return _CHECK, ""
        if int(value) != step["value"]:
            verdict = _BAD
    return verdict, form


def judge(rule: dict, literals: list[str]) -> list[tuple[str, str]]:
    """One decision per original field, never borrowing a step or unit across lines."""
    ids, spec = rule.get("field_ids"), rule.get("multi_answer")
    count = len(ids) if isinstance(ids, list) else 0
    if (rule.get("kind") != "worked_solution" or not isinstance(spec, dict) or count not in (1, 2)
            or not isinstance(literals, list) or len(literals) != count
            or spec.get("alternatives") is not (count == 2)
            or not isinstance(spec.get("steps"), list) or len(spec["steps"]) != (1 if count == 2 else 2)):
        return [_CHECK] * count
    steps = spec["steps"]
    if any(not isinstance(s, dict) or type(s.get("value")) is not int or not isinstance(s.get("unit"), str)
           or not all(isinstance(s.get(k), list) for k in ("forms", "answers", "labels")) for s in steps):
        return [_CHECK] * count
    if count == 1:
        return [_solution(steps, literals[0])[0]]
    (a, first), (b, second) = [_solution(steps, text, alternative=True) for text in literals]
    if first == second and a == b == _OK:
        b = _CHECK
    return [a, b]

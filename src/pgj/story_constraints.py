"""Prove the printed quantities and all reviewed paths before grading a story problem."""

from __future__ import annotations

import re
from collections import Counter

from .canonical import normalize_text

_N = r"[1-9][0-9]{0,4}"
_WORD = r"[\u4e00-\u9fff]{1,10}"
_ITEM = r"[个支枝本瓶袋盒件副把只块包盘箱张条罐辆]"
_LENGTH = r"(?:毫米|厘米|分米|千米|米)"
_MM = {"毫米": 1, "厘米": 10, "分米": 100, "米": 1000, "千米": 1000000}
_SUB = re.compile(r"^\(([1-9][0-9]?)\)")
_OTHER = re.compile(
    r"没|未|不|约|可能|接近|禁止|严禁|至少|至多|最多|最少|限用|只能|还要|还需|另需|必须|答语|理由|解释|竖式|"
    r"估计|画|标出|涂|连线|圈|任选|误差|如图所示|再买|退还|折扣|打折|多买|少买"
)


def _proof(total: int, unit: str, paths: list[list[str]], stated: str | None,
           intermediate: dict[str, str] | None = None, extra: list[list[str]] | None = None) -> dict | None:
    """Require whole paths with correct units, never a mixture of fragments from different solutions."""
    if not 0 < total <= 999_999:
        return None
    units = {expr: unit for path in paths + (extra or []) for expr in path}
    if any(re.search(r"[0-9]{7}", expr) for expr in units):
        return None
    if intermediate:
        units.update(intermediate)
    if stated is not None:
        actual = []
        for block in re.split(r";或?|、", stated):
            path = []
            for item in block.split(","):
                # Reviewed statements may place units on each step or only in the standard solution.
                expr = re.sub(r"\([\u4e00-\u9fff]+\)$", "", item)
                if expr not in units or item not in (expr, f"{expr}({units[expr]})"):
                    return None
                path.append(expr)
            actual.append(path)
        if Counter(map(tuple, actual)) != Counter(map(tuple, paths)):
            return None
    return {"total": str(total), "unit": unit, "method_units": units, "methods": paths + (extra or [])}


def _purchase(title: str, stem: str, prompt: str, basis: str) -> dict | None:
    # Both the initial budget and the identity of each purchase matter. A numeral appearing
    # somewhere in the text cannot substitute for the price of the item in question.
    money = re.fullmatch(rf"{_WORD}(?:带了|拿了|有)({_N})元钱?(?:去买{_WORD})?。", title)
    if (not money or stem != title or not basis.startswith("【标准结果】") or prompt.count(",") != 1):
        return None
    budget = int(money[1])
    condition, ask = prompt.removeprefix("如果").split(",")
    ask = ask.removeprefix("那么")
    standard, _, rest = basis.removeprefix("【标准结果】").partition("。【允许解法】")
    methods, _, note = rest.partition("。【关键要求】")
    facts = standard.split(",")
    if len(facts) != 4 or not note:
        return None
    first = re.fullmatch(rf"先买了?1({_ITEM})({_WORD})", condition)
    quantity = re.fullmatch(rf"剩下的钱还可以买几({_ITEM})({_WORD})\?", ask)
    if first and quantity:
        u1, item = first.groups()
        unit, target = quantity.groups()
        spent = re.fullmatch(rf"先买1{u1}{item}花({_N})元", facts[0])
        price = re.fullmatch(rf"{target}({_N})元/{unit}", facts[2])
        if not spent or not price or item == target:
            return None
        cost, rate = int(spent[1]), int(price[1])
        balance = budget - cost
        count, remainder = divmod(balance, rate)
        deduct = f"{budget}-{cost}={balance}"
        divide = f"{balance}÷{rate}={count}"
        if (remainder or facts[1] != f"剩{deduct}(元)" or facts[3] != f"{divide}({unit})"
                or note.split(",") != [f"单位“{unit}”", f"先扣{item}{cost}元再除以{target}单价{rate}元。"]):
            return None
        return _proof(count, unit, [[deduct, divide], [f"({budget}-{cost})÷{rate}={count}"]],
                      methods, {deduct: "元"})

    pair = re.fullmatch(rf"买了?1({_ITEM})({_WORD})和1({_ITEM})({_WORD})后剩({_N})元", condition)
    if not pair:
        return None
    u1, item, u2, target, left = pair.groups()
    price = re.fullmatch(rf"{item}({_N})元/{u1}", facts[2])
    if not price or item == target or ask != f"1{u2}{target}多少元?" or facts[0] != f"剩{left}元":
        return None
    balance, known = int(left), int(price[1])
    spent = budget - balance
    result = spent - known
    cost = f"{budget}-{balance}={spent}"
    difference = f"{spent}-{known}={result}"
    if (facts[1] != f"买1{u1}{item}和1{u2}{target}共花{cost}(元)" or facts[3] != f"{target}{difference}(元)"
            or note.split(",") != ["单位“元”", f"{target}单价{result}元/{u2}。"]):
        return None
    subtotal = known + balance
    return _proof(result, "元", [[cost, difference], [f"{budget}-{known}-{balance}={result}"],
                                [f"{known}+{balance}={subtotal}", f"{budget}-{subtotal}={result}"]], methods)


def _length(stem: str, body: str, prompt: str, basis: str) -> dict | None:
    story, _, target = body.partition("。")
    standard, _, rest = basis.partition("。允许解法:")
    methods, _, note = rest.partition("。")
    if target != prompt or not methods or not note:
        return None
    clauses = story.split(",")
    if "一半" in story:
        if len(clauses) != 3 or stem and not re.fullmatch(r"可以先画一画图?,再计算哦?[!。]?", stem):
            return None
        start = re.fullmatch(rf"一({_WORD})先剪去一半(?:做{_WORD})?", clauses[0])
        cut = re.fullmatch(rf"又剪去({_N})({_LENGTH})(?:包装{_WORD})?", clauses[1])
        left = re.fullmatch(rf"最后还剩({_N})({_LENGTH})", clauses[2])
        if (not start or not cut or not left or cut[2] != left[2]
                or target != f"这{start[1]}原来有多长?"):
            return None
        a, b, unit = int(left[1]), int(cut[1]), left[2]
        half, total = a+b, 2*(a+b)
        if (standard != f"标准结果:{total}{unit}"
                or note.split(",") != [f"乘法表示2个{half}{unit}", f"应写{half}×2。"]):
            return None
        addition = f"{a}+{b}={half}"
        return _proof(total, unit, [[addition, f"{half}×2={total}"], [f"({a}+{b})×2={total}"],
                                    [addition, f"{half}+{half}={total}"]], methods)

    # The two cuts use one unit. The original length is an upper bound, not a third cut.
    if stem:
        return None
    facts = [s for s in clauses if not re.fullmatch(rf"用来{_WORD}", s)]
    if len(facts) != 3:
        return None
    length = re.fullmatch(rf"一({_WORD})长({_N})({_LENGTH})", facts[0])
    cuts = [re.fullmatch(rf"{prefix}剪下({_N})({_LENGTH})", s)
            for prefix, s in zip(("先", "再"), facts[1:], strict=True)]
    if not length or not all(cuts) or cuts[0][2] != cuts[1][2]:
        return None
    a, b, unit = int(cuts[0][1]), int(cuts[1][1]), cuts[0][2]
    initial, source_unit = int(length[2]), length[3]
    capacity, remainder = divmod(initial*_MM[source_unit], _MM[unit])
    total = a+b
    conversion = f"也可用{initial}{source_unit}={capacity}{unit},"
    if (remainder or capacity < total or capacity > 999_999 or methods.count(";"+conversion) != 1
            or prompt != f"这{length[1]}一共剪去多少{unit}?" or note != f"结果正确并注明“{unit}”即可。"
            or standard != f"标准结果:{total}{unit}"):
        return None
    paths = [[f"{a}+{b}={total}"], [f"{b}+{a}={total}"], [f"{capacity}-({capacity}-{a}-{b})={total}"]]
    return _proof(total, unit, paths, methods.replace(conversion, ""))


def _discount(title: str, stem: str, prompt: str, basis: str) -> dict | None:
    product = re.fullmatch(rf"买({_WORD})问题。", title)
    description, _, offer = stem.partition("。")
    price = re.fullmatch(rf"({_WORD})原价每({_ITEM})({_N})元", description)
    if not product or not price or price[1] != product[1]:
        return None
    name, measure, price_text = price.groups()
    discount = re.fullmatch(rf"(?:现在)?买({_N}){measure}及以上,每{measure}优惠({_N})元。", offer)
    purchase = re.fullmatch(rf"买({_N}){measure}{name}要多少元\?", prompt)
    if not discount or not purchase:
        return None
    count, threshold, each, reduction = map(int, (purchase[1], discount[1], price_text, discount[2]))
    if count < threshold or each <= reduction:
        return None
    rate = each - reduction
    total, subtotal, savings = rate*count, each*count, reduction*count
    net = f"{each}-{reduction}={rate}"
    simple = f"{rate}×{count}={total}"
    standard, _, section = basis.partition("。允许解法:")
    methods, _, note = section.partition("等,")
    first = f"买{count}{measure}" + ("正好满" if count == threshold else "超过") + f"{threshold}{measure}"
    if standard.split(",") != [first, "享受优惠", f"每{measure}{net}(元)", f"共{total}元"]:
        return None
    rates = (rate, reduction, each)
    allowed = "、".join(f"{p}×{count}" for p in rates)
    forbidden = "、".join(f"{count}×{p}" for p in rates)
    result, _, requirements = note.partition("。")
    if (count in rates or result != f"思路合理且结果{total}正确即可"
            or requirements.split(",") != [f"乘法必须每份数在前、份数在后(如{allowed}",
                                           f"不能写{forbidden})", "需带单位“元”。"]):
        return None
    return _proof(total, "元", [[simple], [f"({each}-{reduction})×{count}={total}"],
                               [f"{each}×{count}={subtotal}", f"{reduction}×{count}={savings}",
                                f"{subtotal}-{savings}={total}"]], methods, extra=[[net, simple]])


def _packages(title: str, prompt: str, body: str, basis: str, field_count: int) -> dict | None:
    """Bind each category to its own capacity, full package count and item unit."""
    parts = title.removesuffix("。").split(",")
    if len(parts) != 5:
        return None
    n = re.fullmatch(rf"{_WORD}({_N})名{_WORD}", parts[0])
    rates = [re.fullmatch(rf"([A-Z])种(盒|箱|袋)子?每\2能装({_N})({_ITEM})", s) for s in parts[-2:]]
    if not n or int(n[1]) != field_count or not all(rates):
        return None
    (one, box, first, unit), (two, other, second, item) = [m.groups() for m in rates]
    if (one == two or box != other or unit != item or parts[1] != f"有{one}"
            or parts[2] not in (f"{two}两种{box}", f"{two}两种{box}子")):
        return None
    label = re.fullmatch(rf"({_WORD})用{one}种({_N}){box}、{two}种1{box}", prompt)
    if not label:
        return None
    person, count = label[1], int(label[2])
    clauses = body.split(",")
    if (len(clauses) != 3 or clauses[2] != f"共装了多少{unit}?"
            or not re.fullmatch(rf"{person}用{one}种{box}子?装满了{count}{box}", clauses[0])
            or not re.fullmatch(rf"用{two}种{box}子?装满了1{box}", clauses[1])):
        return None
    product = int(first)*count
    total = product+int(second)
    first_step = f"{first}×{count}={product}"
    if basis.split(",") != [f"{one}种每{box}{first}{unit}", f"{count}{box}{first_step}{unit}",
                           f"再加{two}种1{box}{second}{unit}共{total}{unit}", "每份数在前。"]:
        return None
    return _proof(total, unit, [[first_step, f"{product}+{second}={total}"],
                                [f"{first}×{count}+{second}={total}"]], None)


def certify_story(rule: dict, question: dict, field: dict) -> dict | None:
    """Return a proof only when the field, question, conditions, methods and result agree."""
    if not all(isinstance(x, dict) for x in (rule, question, field)):
        return None
    fields = question.get("fields")
    if (rule.get("kind") != "open_question" or rule.get("requires_solution") is not True
            or rule.get("ordered_factors") is not True or rule.get("accepted") or rule.get("unit")
            or not field.get("field_id") or rule.get("field_ids") != [field["field_id"]]
            or field.get("slot_kind") != "open_question" or not isinstance(fields, list)
            or field not in fields or any(not isinstance(f, dict) for f in fields)
            or sum(f.get("field_id") == field["field_id"] for f in fields) != 1
            or field.get("response_mode", question.get("response_mode")) not in (None, "objective")):
        return None
    texts = (question.get("title"), question.get("stem", ""), field.get("question_text"),
             field.get("prompt_label"), field.get("display_template", ""), rule.get("basis"))
    if any(not isinstance(s, str) or len(s) > 1800 for s in texts):
        return None
    title, stem, body, prompt, template, basis = [normalize_text(s, math=False) for s in texts]
    title = re.sub(r"^[0-9]{1,3}[.、]", "", title)
    if (not title or not prompt or not body or not basis or _OTHER.search(title+body+prompt)
            or template not in ("", "{{slot}}", "列式:{{slot}}", body+"{{slot}}")):
        return None
    sub = _SUB.match(body)
    if sub:
        if not prompt.startswith(sub[0]) or fields.index(field)+1 != int(sub[1]):
            return None
        body, prompt = body[sub.end():], prompt[sub.end():]
    elif len(fields) != 1 or _SUB.match(prompt):
        return None
    if "装满" in body and not stem:
        return _packages(title, prompt, body, basis, len(fields))
    if not template:
        return None
    if "剪" in body and title == body:
        return _length(stem, body, prompt, basis)
    if body != prompt or _OTHER.search(stem):
        return None
    if "优惠" in stem:
        return _discount(title, stem, prompt, basis)
    return _purchase(title, stem, prompt, basis)

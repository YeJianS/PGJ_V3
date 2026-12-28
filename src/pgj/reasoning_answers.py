"""Prove complete short responses against explicit, teacher-reviewed conditions.

Each recognizer checks the question and its reviewed basis together. A proof covers
the entire transcription. Additional statements and unsupported methods stay open.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .canonical import normalize_text

KIND = "worked_solution"
_OK = ("correct", "reasoning_match")
_BAD = ("incorrect", "reasoning_mismatch")
_CHECK = ("uncertain", "check_solution")
_ORDER = ("incorrect", "factor_order")
_UNIT = ("uncertain", "check_unit")
_P = r"[1-9][0-9]{0,4}"
_N = rf"(?:0|{_P})"
_WORD = r"[\u4e00-\u9fff]{1,12}?"
_SLOT = "{{slot}}"
_COPY = "抄该作答区全部手写算式、单位、比较及结论，逐行保留原文，不补写、不改错。"


def _text(value: str) -> str:
    return normalize_text(value, math=False)


@dataclass(frozen=True)
class _Context:
    title: str
    stem: str
    label: str
    template: str
    text: str
    basis: str
    solution: bool
    ordered: bool


def _parts(literal: str) -> list[str]:
    """Preserve the boundaries between calculations, including a handwritten new line."""
    text = _text(";".join(literal.splitlines()))
    text = re.sub(r"(?<=[0-9])\s*[xX*]\s*(?=[0-9])", "×", text)
    text = re.sub(r"(?<=\))(?=[0-9])|(?=答:)|(?<=元)(?=[0-9]+[<>≤≥])", ";", text)
    text = re.sub(r"(?<=[0-9])\(([\u4e00-\u9fff]{1,3})\)", r"\1", text)
    return [s.removeprefix("答:") for s in re.split(r"[;,。!、]+", text) if s]


def _triangle(c: _Context) -> dict | None:
    if (c.solution or c.ordered or c.title != c.stem or c.text or c.label != "我的发现:()"
            or c.template != "(" + _SLOT + ")"
            or not re.fullmatch(r"量一量(?:左面|右面|下面)?三角形[三3]条边的长度,你发现了什么\?", c.title)):
        return None
    if not re.fullmatch(
        rf"本题是测量操作题,无唯一固定数值。用量尺量得三条边长度都相等\({_P}(?:厘米|毫米|分米),以实际测量为准\),"
        r"发现:这是一个等边三角形,三条边一样长。只要答出“三条边相等/这是等边三角形”即可,无需列式计算。", c.basis,
    ):
        return None
    return {"type": "triangle"}


def _judge_triangle(spec: dict, parts: list[str]) -> tuple[str, str]:
    sides = r"(?:(?:这个|该)?三角形的?)?[三3]条?边(?:的?长度)?(?:全都|都)?"
    shape = r"(?:(?:(?:这|那)个?|该)?三角形|这)?(?:是(?:一个)?)?(?:等边|正)三角形"
    equal = rf"{sides}(?:相等|等长|一样长|一样|相同)"
    positive = rf"(?:{equal}(?:(?:所以)?{shape})?|{shape}(?:的?{equal})?)"
    negative = rf"(?:{sides}(?:不相等|不一样长|不等长)|(?:这|这个三角形)?不是等边三角形)"
    facts = [re.sub(r"^(?:我的发现:?|我发现|所以)", "", part) for part in parts]
    if all(re.fullmatch(positive, fact) for fact in facts):
        return _OK
    if len(facts) == 1 and re.fullmatch(negative, facts[0]):
        return _BAD
    return _CHECK


_HEIGHT = r"[1-9]米(?:[1-9][0-9]?)厘米"
_VISIT = re.compile(
    rf"(?:周末,)?({_WORD})带({_WORD})\(身高({_HEIGHT})\)和({_WORD})\(身高({_HEIGHT})\)"
    rf"一起去{_WORD}玩。\1准备用({_P})元钱买门票,够吗\?"
)


def _cm(value: str) -> int:
    meters, centimeters = value.removesuffix("厘米").split("米")
    return int(meters) * 100 + int(centimeters)


def _tickets(c: _Context) -> dict | None:
    if (not c.solution or c.title != c.stem or c.text != c.stem or c.label != "解答:" or c.template != _SLOT
            or not (visit := _VISIT.fullmatch(c.title))):
        return None
    adult, free, short, paid, tall, budget = visit.groups()
    proof = re.fullmatch(
        rf"【标准结果】{free}身高{short}≤({_HEIGHT})免费,只需买成人票1张和{paid}儿童票1张:"
        rf"({_P})\+({_P})=({_P})\(元\),\4<{budget},{budget}元够。"
        rf"【多种允许的正确列式解法】\2\+\3=\4\(元\);或\2\+\3×1=\4\(元\)等,"
        rf"结果\4元且与{budget}元比较得出“够”即可。"
        rf"【关键要求】{free}\({short}\)免费,不能计入票价;单位为元,比较\4与{budget}说明够。", c.basis,
    )
    if not proof or len({adult, free, paid}) != 3 or not _cm(short) <= _cm(proof[1]) < _cm(tall):
        return None
    price, child, total = map(int, proof.groups()[1:])
    if price + child != total or total >= int(budget):
        return None
    return {"type": "tickets", "adult": adult, "free": free, "prices": [price, child],
            "total": total, "budget": int(budget)}


_TERM = rf"{_N}(?:×{_P})?"
_SUM = re.compile(rf"({_TERM}(?:\+{_TERM}){{1,2}})=({_N})(元)?(?:([<≤>≥])({_N})(元)?)?")
_COMPARE = re.compile(rf"({_N})(元)?([<≤>≥]|小于|大于)({_N})(元)?((?:不)?够了?)?")


def _judge_tickets(spec: dict, parts: list[str]) -> tuple[str, str]:
    total, budget = spec["total"], spec["budget"]
    cost = compared = unit = answer = wrong = False
    observed = None
    for part in parts:
        part = re.sub(r"^(?:因为|所以|答:?|一共需要|票价:?|一共)", "", part)
        if part in (spec["free"] + "免费", spec["free"] + "不用买票"):
            continue
        if not cost and (m := _SUM.fullmatch(part)):
            prices = []
            for term in m[1].split("+"):
                price, _, count = term.partition("×")
                if int(price) not in (0, *spec["prices"]) or count not in ("", "1", "2"):
                    return _CHECK
                prices.extend([int(price)] * int(count or 1))
            wrong |= sorted(prices) not in (sorted(spec["prices"]), sorted([0, *spec["prices"]]))
            cost = True
            unit = unit or bool(m[3])
            observed = int(m[2])
            wrong |= observed != total
            if m[4]:
                if compared or int(m[5]) != budget:
                    return _CHECK
                compared = True
                wrong |= m[4] not in ("<", "≤")
            continue
        if cost and not compared and (m := _COMPARE.fullmatch(part)):
            a, b = int(m[1]), int(m[4])
            if {a, b} != {observed, budget}:
                return _CHECK
            compared = True
            unit |= bool(m[2] if a == observed else m[5])
            wrong |= (a < b) != (m[3] in ("<", "≤", "小于"))
            if m[6]:
                if answer:
                    return _CHECK
                answer = True
                wrong |= "不" in m[6]
            continue
        conclusion = rf"(?:{spec['adult']}(?:带的)?钱|{budget}元钱?|钱)?(不?够)(?:用|买门?票)?了?"
        if not answer and (m := re.fullmatch(conclusion, part)):
            answer = True
            wrong |= m[1] != "够"
            continue
        return _CHECK
    if not cost or not compared:
        return _CHECK
    if not unit:
        return _UNIT
    return _BAD if wrong else _OK


_ROUTE = re.compile(
    rf"向([东西南北])({_P})米后再向([东西南北])({_P})米;或答向\3\4米后再向\1\2米均可。"
    rf"只要围绕向\1\2米与向\3\4米即可。还要回答一共走了({_P})米,或者列式\2\+\4=\5\(米\),只要算出\5米即可。"
)


def _route(c: _Context) -> dict | None:
    if (not c.solution or c.stem or c.template != _SLOT or not re.fullmatch(r"(?:找一找)?根据信息找位置。", c.title)
            or not (trip := re.fullmatch(rf"\({_P}\)({_WORD})从({_WORD})到({_WORD})应该怎么走\?走了多少米\?", c.text))
            or c.label != f"{trip[1]}从{trip[2]}到{trip[3]}的路线和路程" or not (basis := _ROUTE.fullmatch(c.basis))):
        return None
    d, a, e, b, total = basis.groups()
    if (d in "东西") == (e in "东西") or int(a) + int(b) != int(total):
        return None
    return {"type": "route", "traveler": trip[1], "start": trip[2], "end": trip[3],
            "directions": {d: int(a), e: int(b)}, "total": int(total)}


_STEP = rf"(?:先|接着|再|然后再?)?[往向朝]([东西南北])(?:面|方)?(?:走|行走)?({_P})米"


def _judge_route(spec: dict, parts: list[str]) -> tuple[str, str]:
    journey = re.sub(r"(?<=[0-9])m(?![a-zA-Z])", "米", ",".join(parts))
    route = re.fullmatch(
        rf"(?:{spec['traveler']})?(?:从{spec['start']}(?:出发)?,?)?{_STEP}后?,?{_STEP}"
        rf"(?:,?(?:就)?到达?{spec['end']})?,?(.+)", journey,
    )
    if not route:
        return _CHECK
    d, a, e, b, rest = route.groups()
    wrong = {d: int(a), e: int(b)} != spec["directions"]
    seen = set()
    for item in rest.split(","):
        item = re.sub(r"^(?:一共|总共|共|总路程是?)?(?:要?走了?|路程是?)?:?", "", item)
        if "equation" not in seen and (m := re.fullmatch(rf"({_N})米?\+({_N})米?=({_N})米", item)):
            seen.add("equation")
            wrong |= sorted(map(int, m.groups()[:2])) != sorted(spec["directions"].values())
            wrong |= int(m[3]) != spec["total"]
        elif "total" not in seen and (m := re.fullmatch(rf"({_N})米", item)):
            seen.add("total")
            wrong |= int(m[1]) != spec["total"]
        else:
            return _CHECK
    return _BAD if wrong else _OK


def _ice(c: _Context) -> dict | None:
    """Without a price list, only the specifically documented option can be proved."""
    if not c.solution or c.stem or c.template not in ("", _SLOT):
        return None
    q = re.fullmatch(
        rf"({_WORD})带的钱正好可以买({_P})支{_WORD}。"
        rf"(要把这些钱都用完,\1还可以选择买哪种({_WORD})\?可以买几支\?)", c.title,
    )
    if (not q or c.text != q[3] or not c.title.split("。")[0].endswith(q[4])
            or c.label != f"还可以选择买哪种{q[4]}、买几支"):
        return None
    proof = re.fullmatch(
        rf"{q[1]}有({_P})元\({q[2]}×({_P})\),选能正好用完的{q[4]}种类并列式算支数并答语;"
        rf"参考答案为([①-⑳])({_P})元/支买({_P})支,其他能整除的合理选择亦可。?", c.basis,
    )
    if not proof or int(proof[1]) != int(q[2]) * int(proof[2]) or int(proof[1]) != int(proof[4]) * int(proof[5]):
        return None
    return {"type": "choice_price", "item": q[4], "budget": proof[1], "unit_price": proof[2],
            "original_count": q[2], "option": proof[3], "price": proof[4], "count": proof[5]}


def _judge_ice(spec: dict, parts: list[str]) -> tuple[str, str]:
    price, budget, count = spec["price"], spec["budget"], spec["count"]
    initial = f"{spec['unit_price']}×{spec['original_count']}={budget}元"
    option = rf"(?:还)?(?:可以)?(?:选择|选)?买?(?:第)?{spec['option']}(?:号|种)?(?:{spec['item']})?"
    words = r"(?:还)?(?:可以|可|共)?(?:买了?)?"
    picked = computed = quantity = spent = False
    for s in parts:
        if s == initial and not spent:
            spent = True
            continue
        if not picked and (label := re.match(option + ":?", s)):
            picked = True
            s = s[label.end():]
            if not s:
                continue
        if not computed and s == f"{budget}÷{price}={count}支":
            computed = quantity = True
        elif not computed and s == f"{price}×{count}={budget}元":
            computed = True
        elif re.fullmatch(words + count + "支", s):
            quantity = True
        else:
            return _CHECK
    return _OK if picked and computed and quantity else _CHECK


def _ride(c: _Context) -> dict | None:
    if (not c.solution or not c.ordered or c.stem or c.template != _SLOT
            or not re.fullmatch(rf"{_WORD}购票。", c.title)
            or not re.fullmatch(rf"\({_P}\)" + re.escape(c.text), c.label)):
        return None
    story = re.fullmatch(
        rf"({_WORD})和({_WORD})花了同样多的钱玩了不同的项目,已知\1玩了({_P})次({_WORD}),\2玩了什么项目\?玩了几次\?", c.text,
    )
    if not story:
        return None
    a, b, count, known = story.groups()
    proof = re.fullmatch(
        rf"【标准结果】{a}{count}次{known}花({_P})×{count}=({_P})\(元\),{b}玩了({_WORD}),玩了({_P})次"
        rf"\(({_P})×\4=\2元,花钱同样多\2元\)。"
        rf"【允许解法】先求{a}花的钱:\1×{count}=\2\(元\);再验证{b}:\3\5元一次,\5×\4=\2\(元\);"
        rf"验证({_WORD})({_P})元:\2÷\7不能正好整除,排除;\6\7×({_P})=({_P})≠\2,排除。"
        rf"【关键要求】乘法列式必须每份数\(单价\)在前、次数\(份数\)在后,即只能写\1×{count}=\2、\5×\4=\2,"
        rf"严禁写{count}×\1、\4×\5;答案:{b}玩了\3,玩了\4次。", c.basis,
    )
    if not proof:
        return None
    p, total, ride, times, cost, other, price, trial, amount = proof.groups()
    if (a == b or len({ride, known, other}) != 3 or p == count or cost == times or {p, count} == {cost, times}
            or int(p) * int(count) != int(total)
            or int(cost) * int(times) != int(total) or int(total) % int(price) == 0
            or int(price) * int(trial) != int(amount)):
        return None
    return {"type": "ride", "first": a, "second": b, "known": known, "ride": ride, "other": other,
            "total": total, "price": p, "count": count, "cost": cost, "times": times,
            "elimination": f"{other}{price}×{trial}={amount}≠{total}"}


def _judge_ride(spec: dict, parts: list[str]) -> tuple[str, str]:
    p, count, cost, times, total = (spec[k] for k in ("price", "count", "cost", "times", "total"))
    a, b, ride = (spec[k] for k in ("first", "second", "ride"))
    first = second = named = how_many = reversed_order = False
    for s in parts:
        if s == spec["elimination"]:
            continue
        if (not first and (m := re.fullmatch(rf"(?:{a}|{spec['known']})?:?({_P})×({_P})={total}元", s))
                and sorted(m.groups()) == sorted((p, count))):
            first = True
            reversed_order |= m[1] != p
            continue
        s = re.sub(rf"^(?:所以)?(?:{b})?:?(?:玩了?)?", "", s)
        if s.startswith(ride):
            named = True
            s = s.removeprefix(ride).lstrip(":")
            if not s:
                continue
            s = re.sub(r"^(?:可以)?玩了?", "", s)
        if not second and (m := re.fullmatch(rf"({_P})×({_P})={total}元", s)):
            if sorted(m.groups()) != sorted((cost, times)):
                return _CHECK
            second = True
            reversed_order |= m[1] != cost
        elif not second and s == f"{total}÷{cost}={times}次":
            second = how_many = True
        elif s in (times + "次", times + "次" + ride):
            named |= s.endswith(ride)
            how_many = True
        else:
            return _CHECK
    if not (first and second and named and how_many):
        return _CHECK
    return _ORDER if reversed_order else _OK


def _packing(c: _Context) -> dict | None:
    title = re.fullmatch(rf"({_WORD})包装问题。", c.title)
    given = re.fullmatch(
        rf"一共有({_P})([块个支颗本件枚])({_WORD})、({_P})\2({_WORD}),"
        rf"(最多可以包装成多少个这样的({_WORD})\?)(每([盒袋包箱套])放({_P})\2\3、({_P})\2\5。)", c.stem,
    )
    if (not c.solution or not c.ordered or not title or not given or c.template != _SLOT
            or c.label != given[6] or c.text != c.stem.removesuffix(given[8]) + "(" + given[8] + ")"):
        return None
    _, unit, first, _, second, _, product, _, box, _, _ = given.groups()
    a, b, x, y = map(int, (given[1], given[4], given[10], given[11]))
    n, m = a // x, b // y
    colors = [name.removesuffix(title[1]) for name in (first, second)]
    if (not 0 < n < m or a % x or b % y or not product.endswith(box)
            or any(not name.endswith(title[1]) for name in (first, second))
            or not all(colors) or first == second):
        return None
    # Validate both the quotient proof and the independent witness that one more box fails.
    rows = [(x, n), (y, n), (x, n+1)]
    if len(set(rows)) != 3 or any((v, u) in rows for u, v in rows):
        return None
    allowed = "、".join(f"{u}×{v}" for u, v in rows)
    reversed_rows = "、".join(f"{v}×{u}" for u, v in rows)
    reviewed = (
        f"最多包装成{n}{box}。允许解法:①{a}÷{x}={n}({box}),{b}÷{y}={m}({box}),{n}<{m},"
        f"{first}只够装{n}{box},故最多{n}{box};②验证法:装{n}{box}需{colors[0]}{x}×{n}={a}({unit})正好用完,"
        f"需{colors[1]}{y}×{n}={y*n}({unit})<{b}({unit})够用;装{n+1}{box}需{colors[0]}{x}×{n+1}="
        f"{x*(n+1)}({unit})>{a}({unit})不够,故最多{n}{box}。关键:{first}是限制因素,单位为“{box}”,答案必须是{n}。"
        f"乘法列式必须每份数在前(如{allowed}),不得写成{reversed_rows}。"
    )
    if c.basis != reviewed:
        return None
    return {"type": "packing", "stocks": [a, b], "per_box": [x, y], "names": [first, second],
            "colors": colors, "unit": unit, "box": box, "product": product}


def _judge_packing(spec: dict, parts: list[str]) -> tuple[str, str]:
    a, b = spec["stocks"]
    x, y = spec["per_box"]
    box, unit = spec["box"], spec["unit"]
    n, m = a // x, b // y
    rows = [(x, n, 0), (y, n, 1), (x, n+1, 0)]
    divisions, products, comparisons = set(), set(), set()
    selected = wrong = reversed_order = False
    for s in parts:
        if answer := re.fullmatch(
                rf"(?:所以|故)?(?:最多)?(?:可以|能)?(?:包装成|装成|装|包装)?({_N})(?:{box}|个(?:这样的)?{spec['product']})", s):
            if selected:
                return _CHECK
            selected = True
            wrong |= int(answer[1]) != n
            continue
        if s in (f"{n}<{m}", f"{m}>{n}", f"{n}{box}<{m}{box}", f"{m}{box}>{n}{box}"):
            comparisons.add("capacity")
            continue
        for i, (stock, size) in enumerate(zip((a, b), (x, y))):
            label = rf"(?:{spec['names'][i]}|{spec['colors'][i]})?:?"
            if div := re.fullmatch(rf"{label}{stock}÷{size}=({_N}){box}", s):
                if i in divisions:
                    return _CHECK
                divisions.add(i)
                wrong |= int(div[1]) != stock // size
                break
        else:
            for j, (each, count, i) in enumerate(rows):
                stock = spec["stocks"][i]
                comparison = rf"{each*count}{unit}?{'<' if j == 1 else '>'}{stock}{unit}?"
                if j and re.fullmatch(comparison, s):
                    comparisons.add(j)
                    break
                label = rf"(?:{spec['names'][i]}|{spec['colors'][i]})?:?"
                tail = rf"({'<' if j == 1 else '>'}{stock}{unit}?)?" if j else ""
                mult = re.fullmatch(rf"{label}({each}×{count}|{count}×{each})={each*count}{unit}{tail}", s)
                if mult:
                    products.add(j)
                    reversed_order |= mult[1] != f"{each}×{count}"
                    if j and mult[2]:
                        comparisons.add(j)
                    break
            else:
                return _CHECK
    quotient_proof = divisions == {0, 1} and not products and not comparisons.difference({"capacity"})
    verification = products == {0, 1, 2} and not divisions and comparisons == {1, 2}
    if not selected or not (quotient_proof or verification):
        return _CHECK
    if reversed_order:
        return _ORDER
    return _BAD if wrong else _OK


_SHAPE = r"[☆★○●△▲□■◇◆]"


def _minimum(c: _Context) -> dict | None:
    pattern = re.fullmatch(
        rf"(({_SHAPE})\2*({_SHAPE})\3*)\1+……按这样的规律排列,(如果\2有({_P})个,那么\3最少有多少个\?)", c.stem,
    )
    if (not c.solution or not c.ordered or c.template != _SLOT or c.title != "按规律排列问题。"
            or c.text != c.stem or not pattern or c.label != pattern[4] or pattern[2] == pattern[3]):
        return None
    period, first, second, _, number = pattern.groups()
    n, x, y = int(number), period.count(first), period.count(second)
    groups, remainder = divmod(n, x)
    gaps = groups - 1
    if remainder or not 2 <= gaps <= 24 or y == gaps:
        return None
    total = y * gaps
    addition = "+".join([str(y)] * gaps)
    reviewed = (
        f"{second}最少有{total}个。允许解法:把{period}看作一组,{n}÷{x}={groups}(组{first});因为求“最少”,"
        f"最后一组{first*x}后面可以不再排{second},所以{second}只有{groups}-1={gaps}(组),列式{y}×{gaps}={total}(个);"
        f"也可用连加{addition}={total}(个)。关键要求:必须说明“最少”即末尾一组的{first*x}后面不排{second};"
        f"乘法只能写{y}×{gaps}={total}(每组{y}个在前、{gaps}组在后),写{gaps}×{y}={total}不得分。"
    )
    if c.basis != reviewed:
        return None
    return {"type": "minimum", "first": first, "second": second, "run": x, "size": y,
            "groups": groups, "addition": addition}


def _judge_minimum(spec: dict, parts: list[str]) -> tuple[str, str]:
    first, second, x, y, groups = (spec[k] for k in ("first", "second", "run", "size", "groups"))
    gaps, total = groups - 1, y * (groups - 1)
    names = {"☆": "星星|五角星", "○": "圆圈|圆形|圆"}
    tail = rf"(?:{first*x}|{first}|{names.get(first, first)})"
    missing = rf"(?:{second}|{names.get(second, second)})"
    explanation = (rf"(?:因为)?(?:最后|末尾)(?:一|1)组的?{tail}?(?:后面?)?(?:可以)?"
                   rf"(?:不(?:用|需要)?(?:再)?排|没有){missing}")
    explained = count = subtract = multiply = addition = reversed_order = False
    for s in parts:
        if re.fullmatch(explanation, s):
            explained = True
        elif s in (f"{groups*x}÷{x}={groups}组", f"{groups*x}÷{x}={groups}(组{first})"):
            count = True
        elif s == f"{groups}-1={gaps}组":
            subtract = True
        elif s in (f"{y}×{gaps}={total}个", f"{gaps}×{y}={total}个"):
            multiply = True
            reversed_order |= s.startswith(f"{gaps}×")
        elif s == f"{spec['addition']}={total}个":
            addition = True
        elif not re.fullmatch(rf"(?:所以)?{missing}?(?:最少)?有?{total}个", s):
            return _CHECK
    if not explained or not (addition or (multiply and count and subtract)):
        return _CHECK
    return _ORDER if reversed_order else _OK


def _classification(c: _Context) -> dict | None:
    if (c.solution or c.ordered or c.stem or c.template != c.text + _SLOT
            or not re.fullmatch(rf"将下面的{_WORD}分类。", c.title)):
        return None
    prompt = re.fullmatch(rf"\({_P}\)根据上面的分类结果,将“({_WORD})”继续分,你会怎样分\?", c.text)
    if not prompt or c.label != prompt[1] + "的进一步分类方法":
        return None
    group = rf"([\u4e00-\u9fff/]{{1,12}})({_P})个"
    proof = re.fullmatch(
        rf"{prompt[1]}共({_P})个:({_WORD}(?:、{_WORD})+)。可继续按材质分为{group}和{group};"
        rf"也可按形态分为{group}、{group}。其他分类只要类别清楚、每类数量与图中物品对应且总数为\1即可。", c.basis,
    )
    if not proof:
        return None
    total, items = int(proof[1]), proof[2].split("、")
    if len(items) != total or len(set(items)) != total:
        return None
    methods = {}
    for i, name in ((3, "材质"), (7, "形态")):
        a, n, b, m = proof.groups()[i-1:i+3]
        if a == b or int(n) + int(m) != total:
            return None
        methods[name] = {a: n, b: m}
    return {"type": "classification", "methods": methods}


def _judge_classification(spec: dict, parts: list[str]) -> tuple[str, str]:
    for method, counts in spec["methods"].items():
        text = re.sub(rf"^(?:可以)?按{method}分(?:为|成)?:?,?", "", ",".join(parts))
        entries = re.split("[,和]", text)
        if len(entries) != 2:
            continue
        matches = []
        for group, count in counts.items():
            term = re.escape(group)
            if group.endswith("制品") and len(group) > 2:
                term = re.escape(group[:-2]) + "(?:制品|类)?"
            for i, entry in enumerate(entries):
                if m := re.fullmatch(rf"{term}(?:有|:)?({_N})个", entry):
                    matches.append((i, group, m[1] == count))
        if len(matches) == 2 and matches[0][0] != matches[1][0] and matches[0][1] != matches[1][1]:
            return _OK if all(match[2] for match in matches) else _BAD
    return _CHECK


_CONTENTS = re.compile(
    rf"{_WORD}买了({_P})([盒袋包箱盘])({_WORD})和({_P})\2({_WORD}),\3每\2({_P})([个支只颗块枚本]),\5每\2({_P})\7。"
    rf"{_WORD}根据这些信息列出了下面两个算式,写一写这两个算式能解决的问题。"
)


def _question(c: _Context) -> dict | None:
    """Only prove questions for the stated quantities. Other valid stories remain possible."""
    if (c.solution or c.ordered or c.title != "写出算式能解决的问题" or c.template != c.label + _SLOT
            or not (contents := _CONTENTS.fullmatch(c.stem))):
        return None
    stock_a, pack, a, stock_b, b, price_a, unit, price_b = contents.groups()
    example = re.fullmatch(
        rf"开放提问,答案不唯一。((?:{_P}(?:×{_P})?)\+{_P}(?:×{_P})?)=({_P})\({unit}\)解决的问题应为:"
        rf"({_P}){pack}{a}和({_P}){pack}{b}一共有多少{unit}\?\(只要能用\1列式解决的合理问题均给分\)", c.basis,
    )
    if not example or a == b:
        return None
    work, total, x, y = example.groups()
    if int(x) > int(stock_a) or int(y) > int(stock_b):
        return None
    terms = [v if qty == "1" else f"{v}×{qty}" for v, qty in ((price_a, x), (price_b, y))]
    expression = f"{work}={total}({unit})"
    if ("+".join(terms) != work or int(x) * int(price_a) + int(y) * int(price_b) != int(total)
            or c.label != expression + "问题:" or c.text != expression + ",写一写这个算式能解决的问题。"):
        return None
    return {"type": "question", "pack": pack, "things": {a: x, b: y}, "unit": unit}


def _judge_question(spec: dict, parts: list[str]) -> tuple[str, str]:
    words = []
    for item, count in spec["things"].items():
        choice = {"1": "[一1]", "2": "[两二2]"}.get(count, count)
        words.append(choice + spec["pack"] + item)
    a, b = words
    pair = rf"(?:{a}(?:和|与|,){b}|{b}(?:和|与|,){a})"
    if re.fullmatch(rf"(?:问题:)?{pair},?(?:一共|总共|共)(?:有|是)?(?:多少|几){spec['unit']}\??", ",".join(parts)):
        return _OK
    return _CHECK


def _measurement_name(c: _Context) -> dict | None:
    """The reviewed examples prove names only. The actual measurement is independent."""
    if (c.solution or c.ordered or c.stem or c.title != "估一估,量一量。" or c.label != "测量的量"
            or c.text != "填写自己选择的测量对象" or c.template != "测量的量:(" + _SLOT + ")"):
        return None
    name = rf"{_WORD}[长宽高厚深]度?"
    proof = re.fullmatch(
        rf"开放填写。可选择({name}(?:、{name})+)等便于估计和测量的对象;例如填写“({name})”。", c.basis,
    )
    if not proof:
        return None
    examples = proof[1].split("、")
    if len(examples) != len(set(examples)) or proof[2] not in examples:
        return None
    return {"type": "measurement_name", "examples": examples}


_PROJECTORS = (
    (_triangle, "抄“我的发现”栏的全部手写原文，不根据图形补充。"),
    (_tickets, _COPY),
    (_route, "抄完整路线、方向、各段路程、单位与总路程原文，保留所有算式。"),
    (_ice, "抄实际选择的名称或圈号、算式、单位与答语，保留原顺序。"),
    (_ride, "保留项目名称及次数。" + _COPY),
    (_packing, _COPY),
    (_minimum, "保留手写图形符号及文字解释。" + _COPY),
    (_classification, "抄完整手写分类说明、类别名称和数量。"),
    (_question, "抄问题栏全部手写原文，不抄印刷算式，不补充问句。"),
    (_measurement_name, "自选测量行的“测量的量”一栏，只抄该格手写名称，不抄邻格数字，不补全。"),
)
_JUDGES = {"triangle": _judge_triangle, "tickets": _judge_tickets, "route": _judge_route,
           "choice_price": _judge_ice, "ride": _judge_ride, "packing": _judge_packing,
           "minimum": _judge_minimum, "classification": _judge_classification, "question": _judge_question}


def project_reasoning(rule: dict, question: dict) -> dict | None:
    """Caller checks teacher approval. Keep each original field, including its solution requirements."""
    ids = rule.get("field_ids")
    if (rule.get("kind") != "open_question" or not isinstance(ids, list) or len(ids) != 1
            or not isinstance(ids[0], str) or not ids[0] or rule.get("unit") or rule.get("accepted")
            or any(rule.get(k) is not None for k in ("expected", "expected_min", "expected_max"))
            or not isinstance(rule.get("basis"), str) or not isinstance(rule.get("requires_solution"), bool)
            or not isinstance(rule.get("ordered_factors"), bool)):
        return None
    fields = question.get("fields")
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields):
        return None
    matches = [f for f in fields if f.get("field_id") == ids[0]]
    if len(matches) != 1:
        return None
    field = matches[0]
    if (field.get("slot_kind") != "open_question"
            or field.get("response_mode", question.get("response_mode")) not in (None, "objective")):
        return None
    values = (question.get("title"), question.get("stem", ""), field.get("prompt_label"),
              field.get("display_template", ""), field.get("question_text", ""), rule["basis"])
    if not all(isinstance(x, str) for x in values):
        return None
    title, stem, label, template, text, basis = map(_text, values)
    c = _Context(re.sub(r"^\*?[0-9]+[.、]", "", title), stem, label, template, text, basis,
                 rule["requires_solution"], rule["ordered_factors"])
    for project, hint in _PROJECTORS:
        if spec := project(c):
            if spec["type"] == "measurement_name" and sum(
                    _text(str(f.get("prompt_label", ""))) == label for f in fields) != 1:
                return None
            index = re.match(r"\(([1-9][0-9]?)\)", label) or re.match(r"\(([1-9][0-9]?)\)", text)
            position = f"第({index[1]})小题，" if index else ""
            if spec["type"] == "question":
                position = f"按先行后列顺序第{fields.index(field)+1}个作答位置，"
            return {**rule, "kind": KIND, "reasoning": spec, "position_hint": position + hint}
    return None


def judge(rule: dict, literal: str) -> tuple[str, str]:
    if rule.get("kind") != KIND or not isinstance(literal, str) or len(literal) > 512:
        return _CHECK
    if not literal.strip():
        return "uncertain", "required_blank"
    spec = rule.get("reasoning") or {}
    if spec.get("type") == "measurement_name":
        return _OK if _text(literal) in spec["examples"] else _CHECK
    parts = _parts(literal)
    if not parts or any(not part for part in parts) or spec.get("type") not in _JUDGES:
        return _CHECK
    return _JUDGES[spec["type"]](spec, parts)

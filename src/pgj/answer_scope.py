"""Distinguish independent responses, ungraded actions and printed examples."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from .canonical import UnitSpec, normalize_text, resolve_unit_spec


def _text(s: str) -> str:
    return normalize_text((s or "").strip(), math=False)


def estimate_unit(rule: dict, field: dict) -> UnitSpec | None:
    """Only infer an optional unit from a length estimate with a reviewed integer range."""
    low, high = rule.get("expected_min"), rule.get("expected_max")
    if (rule.get("kind") != "integer" or rule.get("unit")
            or type(low) is not int or type(high) is not int or not 0 <= low <= high):
        return None
    label = _text(field.get("prompt_label"))
    if "估计" not in label or re.search(r"测量|实测|实际量", label):
        return None
    # A unit after the slot is explicit. For an unlabelled slot, require the
    # same endpoints as the approved rule, never just a nearby example.
    unit = r"\s*(毫米|厘米|分米|千米|米|[cmdk]?m)(?=$|[。,;、等或])"
    printed = [u for text in (label, _text(field.get("display_template")))
               for u in re.findall(r"\((?:\{\{slot\}\})?\)" + unit, text, re.I)]
    basis = _text(rule.get("basis"))
    ranges = re.findall(r"(?<![0-9.])([0-9]+)[~至到—-]([0-9]+)" + unit, basis, re.I)
    if not printed and (len(ranges) != 1 or ranges[0][:2] != (str(low), str(high))):
        return None
    specs = {resolve_unit_spec(u, allow_pinyin=False) for u in printed + [r[2] for r in ranges]}
    return specs.pop() if len(specs) == 1 else None


def estimate_number(text: str, unit: UnitSpec) -> str:
    """Keep the digits only for a complete, matching unit, optionally in one pair of brackets."""
    normalized = _text(text)
    if re.fullmatch(r"[0-9]{1,18}", normalized):
        return normalized
    match = re.fullmatch(r"([0-9]{1,18})\s*(?:\(([^()]+)\)|([^()]+))", normalized)
    if match:
        suffix = match[2] or match[3]
        if (re.fullmatch(r"[a-zāáǎàēéěèīíǐìōóǒòūúǔùüǖǘǚǜ\u4e00-\u9fff ]+", suffix.lower())
                and resolve_unit_spec(suffix, dimension="length") == unit):
            return match[1]
    return text


def disputed_estimate(rule: dict, field: dict, value: str) -> bool:
    """Defer a rejected estimate explicitly permitted by the same reviewed explanation."""
    label = _text(field.get("prompt_label"))
    basis = _text(rule.get("basis"))
    if (rule.get("kind") != "integer" or "估计" not in label or "无唯一固定数值" not in basis
            or not re.fullmatch(r"[0-9]{1,5}", value)):
        return False
    unit = re.search(r"(厘米|分米|毫米|米)$", label)
    if not unit:
        return False
    u = unit[1]
    if interval := re.search(rf"填写([0-9]{{1,5}})~([0-9]{{1,5}}){u}等[^。;]*合理估计均可", basis):
        return int(interval[1]) <= int(value) <= int(interval[2])
    choices = re.search(rf"填写((?:[0-9]{{1,5}}{u}、)+[0-9]{{1,5}}{u})等合理估计均可", basis)
    return bool(choices and value + u in choices[1].split("、"))


def printed_example(rule: dict, field: dict) -> bool:
    """Only exempt an explicit, already printed example confirmed by both label and skip."""
    if rule["kind"] != "skip" or len(rule["field_ids"]) != 1:
        return False
    example = re.fullmatch(
        r"底页已经印出乘法示例([0-9]{1,4}×[0-9]{1,4}),此处不计分。", _text(rule.get("basis"))
    )
    return bool(example and _text(field.get("prompt_label")) == f"乘法:___(示例已给出{example[1]})"
                and _text(field.get("display_template")) == "乘法:{{slot}}"
                and not field.get("question_text"))


_TICK_ONLY = re.compile(
    r"(?:[0-9]+[.、])?(?:(?:选一选|选择(?:合适|正确)的(?:结果|答案|选项))[,。])?"
    r"在(?:对应的|相应的|正确答案后面的)?(?:□|方框)[里内](?:画|打)[“\"「]?[√✓✔][”\"」]?。?"
)
_ADDITIONAL_ACTION = re.compile(
    r"填|写|补|圈|涂|连线|列出|记[入在]|标出|作答|必答|必做|必须|另需|均需|都要|括号|[计给扣得]分|不[可得能]留?空"
)


def _numeric_options(row: list[dict], rules: dict[str, dict]) -> bool:
    """Prove that the parenthesized number is exactly the choice made by the boxes."""
    field, *boxes = row
    label = _text(field.get("prompt_label"))
    template = _text(field.get("display_template"))
    printed = re.sub(r"^\([0-9]+\)", "", _text(field.get("question_text")))
    if (not re.fullmatch(r"[^(){}□]+\(\)[^(){}□]*", label)
            or _ADDITIONAL_ACTION.search(label) or "画" in label
            or template.replace("{{slot}}", "") != printed
            or not template.startswith(label.replace("()", "({{slot}})"))):
        return False
    suffix = printed[len(label):].lstrip("。")
    values = re.findall(r"([0-9]+)□", suffix)
    if (len(values) < 2 or len(values) != len(boxes) or len(set(values)) != len(values)
            or suffix != "".join(v + "□" for v in values)):
        return False
    selected = []
    for box, value in zip(boxes, values, strict=True):
        rule = rules[box["field_id"]]
        marks = rule.get("accepted")
        if (rule["kind"] != "choice" or not isinstance(marks, list)
                or any(m not in ("√", "✓", "✔") for m in marks)
                or _text(box.get("display_template")) != value + "{{slot}}"
                or _text(box.get("prompt_label")) != label + ",选项" + value):
            return False
        if marks:
            selected.append(value)
    rule = rules[field["field_id"]]
    if len(selected) != 1 or rule.get("unit") or "expected_min" in rule or "expected_max" in rule:
        return False
    if rule["kind"] == "integer" and type(rule.get("expected")) is int:
        return selected == [str(rule["expected"])]
    return rule["kind"] == "choice" and rule.get("accepted") == selected


def checkbox_stems(key: dict) -> dict[str, list[str]]:
    """Return only redundant numeric slots with a complete, independent set of tick boxes."""
    if key.get("status") != "teacher_approved":
        return {}
    questions = [q for q in key.get("questions", []) if not q.get("stem")
                 and q.get("response_mode") is None and _TICK_ONLY.fullmatch(_text(q.get("title")))]
    if not questions:
        return {}
    owners = Counter(fid for r in key["rules"] for fid in r["field_ids"])
    counts = Counter(f["field_id"] for q in key["questions"] for f in q["fields"])
    linked = {fid for group in key.get("answer_groups", []) for fid in group}
    rules = {r["field_ids"][0]: r for r in key["rules"] if len(r["field_ids"]) == 1}
    result = {}
    for question in questions:
        rows = defaultdict(list)
        for field in question["fields"]:
            rows[_text(field.get("question_text"))].append(field)
        for text, row in rows.items():
            ids = [f["field_id"] for f in row]
            if not text or len(ids) < 3 or linked.intersection(ids):
                continue
            if any(counts[fid] != 1 or owners[fid] != 1 or fid not in rules
                   or f.get("response_mode") is not None or f.get("slot_kind") != rules[fid]["kind"]
                   or _ADDITIONAL_ACTION.search(_text(rules[fid].get("basis")))
                   for fid, f in zip(ids, row, strict=True)):
                continue
            if _numeric_options(row, rules):
                result[ids[0]] = ids[1:]
    return result


def independent_number(rule: dict, question: dict, field: dict) -> dict | None:
    """A direction to circle items need not exclude a separate parenthesized count."""
    title = re.sub(r"^[0-9]+[.、]", "", _text(question.get("title")))
    template = _text(field.get("display_template"))
    label = _text(field.get("prompt_label"))
    if (title not in ("圈一圈,填一填。", "圈一圈,填一填")
            or rule["kind"] != "integer" or len(rule["field_ids"]) != 1
            or field.get("slot_kind") != "integer" or type(rule.get("expected")) is not int
            or rule.get("unit") or question.get("stem") or field.get("question_text")
            or field.get("response_mode", question.get("response_mode")) is not None
            or not re.fullmatch(r"[^(){}]*\(\{\{slot\}\}\)[^(){}]*", template)
            or re.search(r"圈|图|画|涂|线|标记|勾|划", label)
            or template.replace("{{slot}}", "") != label):
        return None
    return {**rule, "independent_number": True, "pending_action": "圈画"}


def drawing_count(rule: dict, question: dict, field: dict) -> dict | None:
    """A closed ring of equal intervals can have a separate multiplication answer."""
    if (rule["kind"] != "open_question" or len(rule["field_ids"]) != 1
            or rule.get("requires_solution") is not True or rule.get("ordered_factors") is not True
            or rule.get("unit") or len(question["fields"]) != 1 or question.get("stem")
            or field.get("slot_kind") != "open_question"
            or field.get("response_mode", question.get("response_mode")) is not None):
        return None
    basis = _text(rule.get("basis"))
    m = re.fullmatch(
        r"闭合圆圈上逐个核对为([1-9][0-9]?)个圆,形成\1个相邻间隔,每个间隔画([1-9])颗星,"
        r"按每份数×份数列\2×\1=([1-9][0-9]{0,2});画星操作仍待处理。", basis,
    )
    if not m or int(m[1]) < 3 or int(m[1]) * int(m[2]) != int(m[3]):
        return None
    title = re.sub(r"^[0-9]+[.、]", "", _text(question.get("title")))
    cn = "零一二三四五六七八九"[int(m[2])]
    stem = rf"在每两个○之间画[{cn}{m[2]}{'两' if m[2]=='2' else ''}]颗☆,共要画多少颗☆\?"
    if (not re.fullmatch(stem, title) or title != _text(field.get("question_text"))
            or _text(field.get("prompt_label")) != "共要画多少颗☆"):
        return None
    return {**rule, "kind": "written_equation", "equation_examples": [f"{m[2]}×{m[1]}={m[3]}"],
            "printed_unit": "", "result_unit": "颗", "pending_action": "画图",
            "position_hint": "本题求总数的手写算式"}


def not_required_fields(key: dict) -> list[str]:
    """Only internal projections of verified non-answer slots may exempt a field."""
    return [r["field_ids"][0] for r in key["rules"] if r.get("printed_example") or r.get("checkbox_stem")]


def annotate_scope(run: dict, key: dict) -> dict:
    """Keep non-answer and action metadata separate from per-field grading records."""
    ignored = not_required_fields(key)
    actions = {fid: r["pending_action"] for r in key["rules"] if r.get("pending_action")
               for fid in r["field_ids"] if fid in run["records"]}
    extra = []
    for q in key["questions"]:
        labels = dict.fromkeys(actions[f["field_id"]] for f in q["fields"] if f["field_id"] in actions)
        for label in labels:
            extra.append({"question_id": q["question_id"], "label": label})
    if ignored:
        run = {**run, "not_required_fields": ignored,
               "excluded_fields": [fid for fid in run["excluded_fields"] if fid not in ignored]}
    if extra:
        run = {**run, "ungraded_actions": extra}
    return run


def has_omissions(run: dict) -> bool:
    return bool(run.get("excluded_fields") or run.get("ungraded_actions"))


def uses_written_view(rule: dict) -> bool:
    """These rules share one independent, answer-free view per reader and photo."""
    return rule["kind"] in (
        "written_equation", "number_relation", "formula_pair", "worked_solution", "fact_family", "arithmetic_row",
    ) or bool(
        rule["kind"] != "skip" and (rule.get("extra_choice") or rule.get("independent_number"))
    )

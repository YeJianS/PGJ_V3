"""Answer-free transcription of objective tasks. Keep the original question and field IDs."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from .answer_key import build_transcription_checklist, is_grade_two
from .answer_scope import (
    checkbox_stems,
    drawing_count,
    independent_number,
    printed_example,
    uses_written_view,
)
from .arithmetic_rows import project_row
from .canonical import is_standard_unit_choice, normalize_text, normalize_unit_reading
from .compound_rows import project_compound
from .equation_rules import project_equation
from .extra_equations import normalize_extra_reading, project_extra, project_subtraction
from .fact_family import project_family
from .formula_pairs import project_formula, project_marked_axis
from .length_sum import length_rule, normalize_sum
from .multi_answers import project_multi
from .number_relations import project_product_pairs, project_relation
from .reasoning_answers import project_reasoning
from .worked_math import project_math

OBJECTIVE_VERSION = "objective-page-v1"
OBJECTIVE_SYSTEM = (
    "你是小学数学作业笔迹记录员，任务是从照片中提取真实手写内容，不是解题。"
    "先按印刷题号和行、列定位，在每个空找实际手写笔迹。只记录看得见的笔画，绝不能根据常识或算式补字、改错。"
    "学生经常答错或漏写，尤其注意少写的数字、前导零、淡铅笔和擦改。参照同一张纸上其他手写字的笔形区分相似数字。"
    "表格先找行名、列名，同一格内多个括号要按各自后面的单位区分。不要把上行或左边的数抄过来。"
    "只抄手写的答案，忽略印刷字、题号、预印的单位和括号。汉字、拼音、勾叉、运算符、编号和分隔符保留原样。"
    "有明确订正标记且初答和订正同时存在时，分别填 literal 和 correction，不能拼成一个答案。"
    "完全未写用 blank，涂改重叠、归属或字形无法确定用 unclear，两者 literal 均为空字符串。"
    '仅输出 JSON {"fields":{"空号":{"status":"written|blank|unclear","literal":"原文"}}}。每个所列空号恰好一次。'
)

# An older draft may have stored a line-matching action as a choice. Look for the
# instruction to draw, not an incidental reference to a diagram in the question.
_DRAW_ACTION = re.compile(
    r"连一连|连线|用线连|用直线连|用线段连|画一画|画出|画上|涂一涂|涂上|圈一圈|作图|"
    r"(?:在|到)图(?:中|上).{0,12}(?:标出|标记|画|涂)"
)
_CODE_LABEL = re.compile(r"编码|编号|门牌号|邮政编码|学号")
_DASHES = str.maketrans("—–－﹣‐‑", "------")
_EQUATION = re.compile(r"[0-9]+[×÷+\-][0-9]+=[0-9]+")


def _objective_rule(rule: dict, field: dict, *, approved: bool) -> dict:
    if rule["kind"] in ("integer", "choice"):
        return rule
    if approved and (projected := length_rule(rule, field)):
        return projected
    # Older drafts sometimes used a solution area for a single fixed identifier.
    # Only a separately stated literal is actionable. Never parse a worked solution.
    if (
        rule["kind"] == "open_question"
        and rule.get("requires_solution") is False
        and len(rule["field_ids"]) == 1
        and _CODE_LABEL.search(field.get("prompt_label") or "")
    ):
        basis = (rule.get("basis") or "").translate(_DASHES)
        code = re.match(r"^标准结果[：:]\s*([0-9]{4,}|[0-9]+(?:-[0-9]+)+)。(?:允许解法[：:]|$)", basis)
        if code and not re.search(r"均可|也可写|或写|不唯一|多种答案|可省略", basis):
            return {**rule, "kind": "choice", "accepted": [code[1]], "fixed_code": True}
    if (
        rule["kind"] == "open_question"
        and len(rule["field_ids"]) == 1
        and "完整算式" in (field.get("prompt_label") or "")
        and not rule.get("ordered_factors")
    ):
        options = re.match(r"^接受([^。]+)。", rule.get("basis") or "")
        if options:
            accepted = options[1].split("或")
            if all(_EQUATION.fullmatch(option) for option in accepted):
                return {**rule, "kind": "choice", "accepted": accepted, "fixed_equation": True}
    return {**rule, "kind": "skip"}


def _verified_numbers(rule: dict, numbers: dict[str, dict], excluded: set[str]) -> bool:
    """Check independent integer slots used by a table solution or a subtraction chain."""
    for i, (fid, expected) in enumerate(rule.get("required_numbers", {}).items()):
        number = numbers.get(fid, {})
        if (fid in excluded or number.get("unit") or number.get("expected") != expected
                or type(number.get("expected")) is not int):
            return False
        if rule.get("multi_answer"):
            step = rule["multi_answer"]["steps"][i]
            formulas = {f"{form}={expected}{step['unit']}" for form in step["forms"]}
        else:
            formulas = {expr + rule["answer_unit"] for expr in rule["review_equations"]}
        if normalize_text(number.get("basis") or "", math=False) not in formulas:
            return False
    return True


def objective_key(answer_key: dict[str, Any], *, checkbox_scope: bool = True) -> dict[str, Any]:
    """Project a key to objective fields without renumbering or editing the approved key."""
    excluded = set()
    fields = {}
    parents = {}
    for q in answer_key["questions"]:
        title = q.get("title") or ""
        for f in q["fields"]:
            fields[f["field_id"]] = f
            parents[f["field_id"]] = q
            action = f.get("response_mode", q.get("response_mode"))
            if action is not None:
                if action != "objective":
                    excluded.add(f["field_id"])
            elif _DRAW_ACTION.search(title) or _DRAW_ACTION.search(f.get("prompt_label") or ""):
                excluded.add(f["field_id"])
    approved = answer_key.get("status") == "teacher_approved"
    stems = checkbox_stems(answer_key) if checkbox_scope else {}
    # A box excluded by an explicit response mode or drawing instruction
    # cannot stand in for a numeric slot.
    stems = {fid: boxes for fid, boxes in stems.items() if not excluded.intersection([fid, *boxes])}
    book = answer_key.get("workbook_id", "")
    grade = answer_key.get("grade")
    curriculum = answer_key.get("curriculum_version") or ""
    second_grade = is_grade_two(book, curriculum, grade) or (
        grade is None and not curriculum and bool(re.match(r"^2[SX]-SX-", book))
    )
    pairs = {}
    owners = Counter(fid for rule in answer_key["rules"] for fid in rule["field_ids"])
    count_rules = {r["field_ids"][0]: r for r in answer_key["rules"]
                   if r["kind"] == "integer" and len(r["field_ids"]) == 1}
    if approved:
        for q in answer_key["questions"]:
            pairs.update(project_product_pairs(q, answer_key["rules"]))
            pairs.update(project_family(q, answer_key["rules"]))
            pairs.update(project_marked_axis(q, answer_key["rules"]))
    rules = []
    for r in answer_key["rules"]:
        # These flags are derived, never trusted from the editable source.
        if "printed_example" in r or "checkbox_stem" in r:
            r = {k: v for k, v in r.items() if k not in ("printed_example", "checkbox_stem")}
        first = r["field_ids"][0]
        question, field = parents[first], fields[first]
        if first in stems:
            rules.append({**r, "kind": "skip", "checkbox_stem": True})
            continue
        if approved and printed_example(r, field):
            rules.append({**r, "printed_example": True})
            continue
        if excluded.intersection(r["field_ids"]):
            mixed = None
            if approved:
                mixed = (independent_number(r, question, field) or drawing_count(r, question, field)
                         or project_formula(r, question))
            rules.append(mixed or {**r, "kind": "skip"})
            continue
        projected = _objective_rule(r, field, approved=approved)
        if approved and projected["kind"] == "skip" and r["kind"] == "open_question":
            projected = (pairs.get(r.get("rule_id")) or drawing_count(r, question, field)
                         or project_equation(r, question) or project_row(r, question, owners)
                         or project_extra(r, question) or project_relation(r, question)
                         or project_formula(r, question) or project_compound(r, question) or projected)
            if second_grade and projected.get("require_answer"):
                projected = {**projected, "require_answer": False}
            if second_grade and projected["kind"] == "skip":
                difference = project_subtraction(r, question)
                if difference:
                    projected = {**difference, "required_numbers": {
                        difference["count_field_id"]: difference["expected_count"],
                    }}
                else:
                    projected = (project_reasoning(r, question) or project_multi(r, question)
                                 or project_math(r, question) or projected)
                if not _verified_numbers(projected, count_rules, excluded):
                    projected = {**r, "kind": "skip"}
        rules.append(projected)
    codes = {r["field_ids"][0] for r in rules if r.get("fixed_code") or r.get("extra_choice")}
    boxes = {fid for row in stems.values() for fid in row}

    def projected_field(field: dict) -> dict:
        if field["field_id"] in boxes:
            return {**field, "prompt_label": field["prompt_label"] + " 后的方框（只抄手写标记，未写记 blank，勿抄印刷数字）"}
        return {**field, "slot_kind": "choice"} if field["field_id"] in codes else field

    questions = [
        {**q, "fields": [projected_field(f) for f in q["fields"]]}
        for q in answer_key["questions"]
    ]
    return {**answer_key, "questions": questions, "rules": rules}


def objective_ids(key: dict[str, Any]) -> list[str]:
    return [fid for r in key["rules"] if r["kind"] in ("integer", "choice") or uses_written_view(r)
            for fid in r["field_ids"]]


def page_prompt(key: dict[str, Any]) -> str:
    # Some keys have text labels, others have only legacy approximate row positions.
    rules = [{**r, "kind": "skip"} if r.get("fixed_equation") or r.get("length_terms")
             or uses_written_view(r) else r
             for r in key["rules"]]
    questions = [
        {
            **q,
            "fields": [
                f if "prompt_label" in f or f.get("rel_box") else {**f, "prompt_label": ""} for f in q["fields"]
            ],
        }
        for q in key["questions"]
    ]
    return build_transcription_checklist({**key, "rules": rules, "questions": questions})


def equation_prompt(key: dict[str, Any]) -> tuple[str, list[str]]:
    ids = [r["field_ids"][0] for r in key["rules"] if r.get("fixed_equation")]
    lines = [
        (
            "只抄指定行的等式。先逐位看等号右边的笔迹，再从左到右抄成完整等式，"
            "保留印刷的运算符和等号，去掉包住数字的印刷括号，不要代为计算或补全。"
            "同一栏各行相似，按行号逐一核实。漏写部分用问号占位，整行未填才是 blank。"
        )
    ]
    for n, q in enumerate(key["questions"], 1):
        for f in q["fields"]:
            if f["field_id"] in ids:
                lines.append(f"{f['field_id']}  第{n}大题 {q.get('title', '')} {f['prompt_label']}")
    return "\n".join(lines), ids


def read_fields(parsed: dict[str, Any], ids: list[str]) -> dict[str, dict[str, str]]:
    """Missing or malformed entries remain explicit unknowns."""
    raw = parsed.get("fields", parsed)
    out = {}
    for fid in ids:
        value = raw.get(fid) if isinstance(raw, dict) else None
        value = value if isinstance(value, dict) else {}
        status = value.get("status")
        text = value.get("literal")
        if status not in ("written", "blank", "unclear") or not isinstance(text, str):
            status, text = "unclear", ""
        text = text.strip()
        if (status == "written") != bool(text):
            status, text = "unclear", ""
        out[fid] = {"status": status, "literal": text}
        if value.get("correction"):
            out[fid]["correction"] = str(value["correction"])
    return out


def normalize_reading(tr: dict, rule: dict) -> str | None:
    """The empty string is an observed blank. None means there is no reliable reading."""
    if tr.get("correction") or tr.get("status") == "unclear":
        return None
    if tr["status"] == "blank":
        return ""
    text = tr["literal"].strip()
    if rule.get("extra_choice"):
        return normalize_extra_reading(text, rule)
    if rule["kind"] in ("number_relation", "formula_pair"):
        return normalize_text(text, math=False) or None
    if rule.get("length_terms"):
        return normalize_sum(text) or None
    if rule.get("fixed_equation"):
        text = re.sub(r"\s", "", unicodedata.normalize("NFKC", text))
        text = re.sub(r"\(([0-9]+)\)", r"\1", text)
        text = text.translate(str.maketrans("xX*/−", "×××÷-"))
        return text if _EQUATION.fullmatch(text) else None
    if rule.get("fixed_code"):
        text = unicodedata.normalize("NFKC", text).translate(_DASHES)
        # Keep zeros and separators, even when the student wrote a sentence.
        match = re.fullmatch(
            r"(?:答\s*[:;.]?\s*)?(?:[\u4e00-\u9fff]{1,30}(?:是|为|[:：]))?\s*"
            r"([0-9][0-9 \t-]*)[。.]?",
            text,
        )
        if not match:
            return None
        return re.sub(r"[ \t]", "", match[1])
    if rule["kind"] == "integer" and str(rule.get("unit") or "").strip():
        return normalize_unit_reading(text) or None
    if rule["kind"] == "choice":
        accepted = rule.get("accepted", [])
        if accepted and all(str(a) in "√✓✔×✗✘✕" for a in accepted):
            if text in ("√", "✓", "✔"):
                return "√"
            if text in ("×", "✗", "✘", "✕", "X", "x"):
                return "×"
            return None
        if accepted and all(re.fullmatch("[①-⑳]", str(a)) for a in accepted):
            match = re.fullmatch(r"([①-⑳])号?", text)
            if match:
                text = match[1]
            elif len(text) > 2:
                return None
        if accepted and is_standard_unit_choice([str(a) for a in accepted]):
            return normalize_unit_reading(text) or None
    return unicodedata.normalize("NFKC", text).strip() or None

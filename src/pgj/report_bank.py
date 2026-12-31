"""Read-only projection of approved workbook rules for reports and practice sheets.

One bank item represents one linked answer or an independent rule. A report
can safely join its fields by (workbook, page, answer_key_sha256, field_id).
The print checks below only control reflow. They never affect grading.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterator
from functools import cache
from typing import Any

from .answer_key import CURRICULUM_DIR, CurriculumCatalog, format_integer_expected
from .answer_scope import checkbox_stems
from .response_units import group_reference, unit_plan
from .storage import decode_answer_key


@cache
def _catalogs() -> dict[str, CurriculumCatalog]:
    # Only the package's own files may be opened, never a path from an upload.
    result = {}
    for path in CURRICULUM_DIR.glob("curriculum-*.json"):
        try:
            result[path.name] = CurriculumCatalog.load(path.name)
        except (OSError, ValueError, KeyError):
            # Unavailable catalog: preserve raw tag IDs rather than losing the report.
            continue
    return result


def report_catalog(filename: str, version: str = "") -> CurriculumCatalog:
    """Prefer the original curriculum when the workbook has been reassigned."""
    catalogs = _catalogs()
    if version:
        for catalog in catalogs.values():
            if catalog.version == version:
                return catalog
    return catalogs.get(filename, CurriculumCatalog("", {}, {}))


def approved_keys(conn: sqlite3.Connection, workbook_id: str) -> Iterator[dict]:
    """Use the same SQLite snapshot and version normalization as the report."""
    rows = conn.execute(
        "SELECT page, data_json FROM answer_keys"
        " WHERE workbook_id=? AND status='teacher_approved' ORDER BY page", (workbook_id,)
    )
    for page, raw in rows:
        key = decode_answer_key(raw)
        if (key.get("status") == "teacher_approved" and key.get("page") == page
                and key.get("workbook_id", workbook_id) == workbook_id):
            yield key


def rule_answer(rule: dict[str, Any]) -> str:
    """Display the approved reference without solving or exposing internal metadata."""
    kind = rule.get("kind")
    if kind == "integer":
        return format_integer_expected(rule)
    if kind == "choice":
        accepted = rule.get("accepted")
        if isinstance(accepted, list):
            if not accepted:
                return "留空"
            values = (str(a).strip() for a in accepted if a is not None)
            return " / ".join(dict.fromkeys(v for v in values if v))
    if kind == "open_question":
        return str(rule.get("basis") or "").strip()
    return ""


_BLANK = "（　　）"
_SLOT = re.compile(r"[（(]\s*(?:\{\{slot\}\}|_+)?\s*[)）]|\{\{slot\}\}|_+")
_NUMBERING = re.compile(r"^(?:[（(]\d+[)）]|\d+、|\d+[.．](?!\d)|[①-⑳])\s*")
_EXTERNAL = re.compile(
    r"看图|如图|图中|图上|上图|下图|右图|左图|插图|图示|数一数|量一量|画一画|连一连|"
    r"表格|下表|上表|表中|见表|根据表|下面的图|上一题|上题|前一题|第[（(]\d+[)）]题|"
    r"图里|示意图|图形|图案|上面|下面各图|下面每图|原图|所示|对照图"
)
_OP = r"[+×÷*/\-]"
_NUM = r"(?:[0-9]+|□)"
_EXPR = rf"{_NUM}(?:{_OP}{_NUM})*"
_EQUATION = re.compile(rf"{_EXPR}={_EXPR}")
_COMPARE = re.compile(rf"{_EXPR}□{_EXPR}")
_UNIT = r"(?:千米|米|分米|厘米|毫米|千克|克|吨|元|角|分|时|小时|分钟|秒|天|日|周|年|月|平方厘米|平方米|平方分米)"
_CONVERSION = re.compile(rf"(?:{_NUM}{_UNIT})+=(?:{_NUM}{_UNIT})+")


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _ids(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(v for v in values if _text(v)))


def _prompt(field: dict, kind: str) -> str:
    # Prefer the template the teacher can edit, not a solution reconstructed
    # from "basis". Open questions instead have a dedicated full-text field.
    question = _text(field.get("question_text"))
    label = _text(field.get("display_template"))
    # Older keys sometimes kept only a bare slot in the layout and the actual
    # question in prompt_label. Do not lose the latter when rendering a card.
    if not _SLOT.sub("", label).strip(" 。，."):
        label = _text(field.get("prompt_label")) or label
    if kind == "open_question" and question:
        label = question
    elif question and question not in label:
        label = question if label in question else f"{question} {label}"
    label = _SLOT.sub(_BLANK, label.strip())
    if _BLANK not in label and re.fullmatch(r"[\d\s+×÷*/−\-()（）=＝○□]+", label):
        label = re.sub("[○□]", _BLANK, label)
    if kind == "integer" and label.endswith(("=", "＝")) and _BLANK not in label:
        label += _BLANK
    return label


def _plain(prompt: str) -> str:
    plain = unicodedata.normalize("NFKC", _NUMBERING.sub("", prompt).replace(_BLANK, "□"))
    return re.sub(r"\s+", "", plain).replace("−", "-")


def _type(rule: dict, prompt: str, context: str) -> str:
    plain = _plain(prompt)
    if rule["kind"] == "integer":
        if _EQUATION.fullmatch(plain) and re.search(_OP, plain):
            return "口算" if plain.endswith("=□") else "等式填空"
        if _CONVERSION.fullmatch(plain):
            return "单位换算"
        return "填空"
    if rule["kind"] == "choice":
        accepted = _ids(rule.get("accepted"))
        if _COMPARE.fullmatch(plain) and accepted and set(accepted) <= {"<", ">", "=", "＜", "＞", "＝"}:
            return "比大小"
        if "口诀" in context:
            return "口诀"
        if "判断" in context or "对错" in context:
            return "判断"
        if "单位" in context and any(re.fullmatch(_UNIT, a) for a in accepted):
            return "单位填空"
        return "选择" if "选" in context else "文字或符号填空"
    return "应用题" if rule.get("requires_solution", True) else "开放填空"


def _print_reason(item: dict, question: dict, fields: list[dict]) -> str:
    """Only independent text problems may enter a paper without their source page."""
    stem, prompt = item["stem"], item["prompt"]
    context = " ".join((item["title"], stem, prompt))
    if not prompt or not item["answer"]:
        return "缺少独立题面或参考答案"
    if any(question.get(k) for k in ("figure_url", "figure_box", "figure_sha256")) or _EXTERNAL.search(context):
        return "需要原页图表或上下文"
    if len(fields) != 1 or _BLANK in stem or prompt.count(_BLANK) > 1:
        return "多空联动，请结合原页使用"
    if re.search(r"答案[：:为是]|参考解|标准结果|解法|解答：|答[:：]|[{}]", stem + prompt):
        return "题面需核对"
    if item["type"] in ("口算", "等式填空", "单位换算", "比大小") and _BLANK in prompt:
        return ""
    plain = _plain(prompt)
    if item["type"] == "口诀" and _BLANK in prompt and re.fullmatch(r"[一二三四五六七八九十得□]{3,8}", plain):
        return ""
    if item["type"] == "判断" and re.fullmatch(r"[√✓✔×✗✘✕对错 /]+", item["answer"]):
        if plain.endswith("□") and _EQUATION.fullmatch(plain[:-1]):
            return ""
    if item["type"] == "单位填空" and re.search(r"[\u4e00-\u9fff].*\d+\s*" + _BLANK, prompt):
        return ""
    if item["type"] == "应用题" and _text(fields[0].get("question_text")):
        # A short locator such as “一共多少？” cannot stand alone.
        text = _NUMBERING.sub("", stem) + " " + _NUMBERING.sub("", prompt)
        if len(re.findall(r"\d+", text)) >= 2 and re.search(r"[？?]|多少|几[个元本张支米]", prompt):
            return ""
    if item["type"] == "选择":
        # Only explicitly transcribed choices can travel with the question.
        choices = re.findall(r"([①-⑳])\s*[^①-⑳\s]", prompt)
        if (len(set(choices)) >= 2 and item["answer"] in choices
                and (_BLANK in prompt or re.search("[?？]", prompt))):
            return ""
        return "需核对完整选项"
    return "需核对题干和作答条件"


def page_items(ak: dict, workbook_id: str, catalog: CurriculumCatalog, digest: str) -> list[dict]:
    """Project a single approved key in its original question order."""
    questions = [q for q in ak.get("questions") or [] if isinstance(q, dict)]
    rules = [r for r in ak.get("rules") or [] if isinstance(r, dict)]
    # A duplicated field or overlapping rules cannot identify a unique question.
    coverage = Counter(fid for r in rules for fid in _ids(r.get("field_ids")))
    occurrences = Counter(
        _text(f.get("field_id")) for q in questions for f in q.get("fields") or [] if isinstance(f, dict)
    )
    by_field = {fid: r for r in rules for fid in _ids(r.get("field_ids"))}
    units = {fid: g for g in unit_plan(ak).groups for fid in g["field_ids"]}
    stems = checkbox_stems(ak)
    items = []
    for question in questions:
        fields = {
            f["field_id"]: f for f in question.get("fields") or []
            if isinstance(f, dict) and _text(f.get("field_id"))
        }
        sha = _text(question.get("figure_sha256"))
        figure = f"/api/answer-keys/figures/{sha}.jpg" if re.fullmatch("[a-f0-9]{64}", sha) else ""
        seen = set()
        for fid in fields:
            if fid in seen or fid not in by_field or fid in stems:
                continue
            rule = by_field[fid]
            unit = units.get(fid)
            kind = "open_question" if unit else rule.get("kind")
            fids = unit["field_ids"] if unit else [f for f in _ids(rule.get("field_ids")) if f not in units]
            seen.update(fids)
            if kind not in ("integer", "choice", "open_question"):
                continue
            if any(f not in fields or coverage[f] != 1 or occurrences[f] != 1 for f in fids):
                continue
            group = [fields[f] for f in fids]
            title = _text(question.get("title"))
            instruction = _NUMBERING.sub("", title)
            stem = _SLOT.sub(_BLANK, _text(question.get("stem")))
            prompt = unit["label"] if unit else "　".join(_prompt(f, kind) for f in group)
            if stem and stem in prompt:
                stem = ""
            form = _type(rule, prompt, title + stem + prompt)
            # The original heading can supply the only instruction or the
            # quantities for a word problem. Keep it on the student sheet.
            needs_title = form in ("口诀", "判断", "单位填空", "选择")
            if form == "应用题" and re.search(r"\d", instruction):
                needs_title = True
            if needs_title and instruction and instruction not in stem + prompt:
                stem = (instruction + " " + stem).strip()
            if form == "比大小" and not stem:
                stem = instruction if re.search(r"[大小<>＜＞]", instruction) else "填上“＞”“＜”或“＝”。"
            if form in ("口算", "等式填空", "单位换算", "比大小", "口诀", "判断"):
                prompt = _NUMBERING.sub("", prompt)
            kp = list(dict.fromkeys(k for f in fids for k in _ids(by_field[f].get("knowledge_ids"))))
            comp = list(dict.fromkeys(c for f in fids for c in _ids(by_field[f].get("competency_ids"))))
            item = {
                "id": f"p{ak['page']}-{digest[:16]}-{len(items) + 1}",
                "workbook_id": workbook_id, "page": ak["page"], "answer_key_sha256": digest,
                "question_id": _text(question.get("question_id")), "field_ids": fids,
                "title": title, "stem": stem, "prompt": prompt, "figure_url": figure,
                "kind": kind, "type": form,
                "answer": (group_reference(fids, unit["template"], by_field, rule_answer)
                           if unit else rule_answer(rule)),
                "knowledge_ids": kp, "knowledge": [catalog.knowledge.get(k, k) for k in kp],
                "competency_ids": comp, "competencies": [catalog.competencies.get(c, c) for c in comp],
            }
            item["reason"] = _print_reason(item, question, group)
            item["printable"] = not item["reason"]
            items.append(item)
    return items

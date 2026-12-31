"""Resolve one response per equation without rewriting the underlying answer key.

Field IDs remain stable for transcription, evidence and old graded submissions. A
stored answer_groups list is the teacher's complete selection (including []).
Only infer groups when an old key has no such selection, or when drafting.
"""

from __future__ import annotations

import re
from collections import Counter

from .canonical import normalize_text, parse_chinese_integer

_SLOT = "{{slot}}"
_HOLE = re.compile(r"\((?:\{\{slot\}\}|_+|[□○◯])?\)|\{\{slot\}\}|_+|[□○◯]")
_ORDINAL = r"[0-9一二三四五六七八九十]+"
_PART = re.compile(rf"^第?(?:\(({_ORDINAL})\)|({_ORDINAL})小?题|([①-⑳]))")
_ROW = re.compile(rf"第({_ORDINAL})(组|行)")
_EXPRESSION = re.compile(r"[0-9.□+×÷*/()=-]+(?:\([a-zA-Z\u4e00-\u9fff]{1,4}\))?")


def _text(value: object) -> str:
    return normalize_text(value, math=False) if isinstance(value, str) else ""


def _shape(raw: str) -> tuple[str, int] | None:
    """Replace each printed opening and the current field by the same placeholder."""
    text = _text(raw)
    text = re.sub(r"^\(\d+\)(?=[□○◯{(_\d])", "", text)
    text = re.sub(r"^(?:算式|加法|减法|乘法|除法|列式):", "", text)
    # A note describing another expression isn't part of the current row.
    text = re.sub(r"\([\u4e00-\u9fff][^()]{3,}\)(?:,.*)?$", "", text)
    holes = list(_HOLE.finditer(text))
    if len(holes) < 2:
        return None
    index = next((i for i, m in enumerate(holes) if _SLOT in m[0]), -1)
    shape = _HOLE.sub("□", text)
    if (shape.count("=") > 1 or not _EXPRESSION.fullmatch(shape)
            or not (re.search(r"[+×÷*/-]", shape) or "□□□" in shape and "=" in shape)):
        return None
    return shape, index


def _label_shape(field: dict) -> tuple[str, int] | None:
    label = _text(field.get("prompt_label"))
    if label.count("()") == 1 and _SLOT not in label:
        label = label.replace("()", _SLOT)
    return _shape(label)


def _marked(field: dict) -> tuple[str, int] | None:
    template = _text(field.get("display_template"))
    if not template:
        label = _label_shape(field)
        return label if label and label[1] >= 0 else None
    return _shape(template) if template.count(_SLOT) == 1 else None


def _same_part(fields: list[dict]) -> bool:
    def ordinal(text: str) -> str:
        if len(text) == 1 and "①" <= text <= "⑳":
            return str(ord(text) - ord("①") + 1)
        return str(parse_chinese_integer(text) or text)

    labels = [_text(f.get(attr)) for f in fields for attr in ("prompt_label", "question_text", "display_template")]
    parts = {ordinal(m[1] or m[2] or m[3]) for label in labels if (m := _PART.match(label))}
    rows = {"组": set(), "行": set()}
    for label in labels:
        for number, axis in _ROW.findall(label):
            rows[axis].add(ordinal(number))
    return len(parts) <= 1 and all(len(numbers) <= 1 for numbers in rows.values())


def group_template(fields: list[dict]) -> str | None:
    """One answer-free expression in physical order; one {{slot}} per field."""
    if len(fields) < 2 or not _same_part(fields):
        return None
    if any(_text(f.get("display_template")).count(_SLOT) > 1 for f in fields):
        # Older keys can already represent a whole equation in a single field.
        return None
    marks = [_marked(f) for f in fields]
    labels = [_label_shape(f) for f in fields]
    if any(m and m[1] not in (-1, i) for i, m in enumerate(labels)):
        return None
    descriptions = [[_shape(f.get("question_text", "")) for f in fields], labels]
    # Do not let one matching annotation override contrary evidence on another row.
    shapes = {m[0] for source in (marks, *descriptions) for m in source if m}
    if len(shapes) != 1:
        return None
    shape = shapes.pop()
    if shape.count("□") != len(fields):
        return None
    if any(marks):
        return shape.replace("□", _SLOT) if all(m == (shape, i) for i, m in enumerate(marks)) else None
    # Some already-linked legacy rules have fragmentary display templates.
    # Each field must independently name the very same complete expression.
    for source in descriptions:
        if all(m == (shape, -1) or m == (shape, i) for i, m in enumerate(source)):
            return shape.replace("□", _SLOT)
    return None


def group_label(fields: list[dict], template: str | None) -> str:
    """Preserve printed operator circles while leaving all values blank."""
    if not template or template.count(_SLOT) != len(fields):
        return "、".join(dict.fromkeys(f.get("prompt_label") or f["field_id"] for f in fields))
    glyphs = ["□"] * len(fields)
    for f in fields:
        holes = _HOLE.findall(_text(f.get("display_template")))
        if len(holes) == len(fields):
            for i, hole in enumerate(holes):
                if "○" in hole or "◯" in hole:
                    glyphs[i] = "○"
    pieces = template.split(_SLOT)
    return pieces[0] + "".join(a + b for a, b in zip(glyphs, pieces[1:], strict=True))


def _positions(key: dict) -> dict[str, tuple[int, int]]:
    """Only annotated fields with one owner can enter a group."""
    owners = Counter(fid for r in key.get("rules", []) for fid in r.get("field_ids") or [])
    skipped = {fid for r in key.get("rules", []) if r.get("kind") == "skip" for fid in r.get("field_ids") or []}
    return {fid: (qi, i) for qi, q in enumerate(key.get("questions", []))
            for i, f in enumerate(q.get("fields") or [])
            if (fid := f.get("field_id")) and owners[fid] == 1 and fid not in skipped}


def _valid(group: object, positions: dict, used: set) -> bool:
    if (not isinstance(group, list) or len(group) < 2
            or not all(isinstance(fid, str) and fid in positions and fid not in used for fid in group)):
        return False
    coords = [positions[fid] for fid in group]
    return all(q == coords[0][0] for q, _ in coords) and coords == sorted(set(coords))


def validate_answer_groups(key: dict) -> list[str]:
    if "answer_groups" not in key:
        return []
    groups = key["answer_groups"]
    if not isinstance(groups, list):
        return ["answer_groups 必须为解答位列表"]
    positions = _positions(key)
    used = set()
    for i, group in enumerate(groups, 1):
        if not _valid(group, positions, used):
            return [f"answer_groups 第 {i} 组需按同一大题的题面顺序选择至少两个可批空，不能重复或重叠"]
        used.update(group)
    return []


def _infer(key: dict, *, draft: bool = False, proposals: object = None) -> list[list[str]]:
    positions = _positions(key)
    groups: list[list[str]] = []
    used: set[str] = set()

    def add(ids: list[str]) -> None:
        if _valid(ids, positions, used):
            groups.append(list(ids))
            used.update(ids)

    fields = {f["field_id"]: f for q in key.get("questions", []) for f in q.get("fields", []) if f.get("field_id")}
    # Preserve explicit legacy teacher links even when their content is not arithmetic.
    for rule in key.get("rules", []):
        ids = rule.get("field_ids") or []
        if (not draft and len(ids) > 1 and all(isinstance(fid, str) for fid in ids)
                and _text(rule.get("basis")).startswith("条件联动空(" + "、".join(ids) + ")")):
            add(ids)
    # Independent rows often repeat the same printed equation. Start only at its
    # first opening and require each complementary template in order, exactly once.
    for q in key.get("questions", []):
        row = q.get("fields", [])
        for i, field in enumerate(row):
            first = _marked(field)
            if first is None or first[1] != 0:
                continue
            n = first[0].count("□")
            selected = row[i:i + n]
            if len(selected) == n and group_template(selected):
                add([f.get("field_id") for f in selected])
    # A common equation in the text can disambiguate a fragmented template,
    # but only for an existing joint rule or a fresh proposal from the drafter.
    candidates = [r.get("field_ids") for r in key.get("rules", [])]
    if isinstance(proposals, list):
        candidates.extend(proposals)
    for ids in candidates:
        if not _valid(ids, positions, used) or positions[ids[-1]][1] - positions[ids[0]][1] != len(ids) - 1:
            continue
        if group_template([fields[fid] for fid in ids]):
            add(ids)
    return sorted(groups, key=lambda row: positions[row[0]])


def draft_answer_groups(answer_key: dict, proposals: object) -> list[list[str]]:
    """Require structural evidence even for AI suggestions. Do not auto-approve."""
    return _infer(answer_key, draft=True, proposals=proposals)


def answer_groups(answer_key: dict) -> list[list[str]]:
    if "answer_groups" not in answer_key:
        return _infer(answer_key)
    if validate_answer_groups(answer_key):
        return []
    positions = _positions(answer_key)
    return sorted((list(group) for group in answer_key["answer_groups"]), key=lambda ids: positions[ids[0]])


def answer_group_templates(answer_key: dict) -> dict[str, str]:
    """Index unfilled equation templates by the first field of each answer."""
    fields = {f["field_id"]: f for q in answer_key.get("questions", [])
              for f in q.get("fields", []) if f.get("field_id")}
    return {group[0]: template for group in answer_groups(answer_key)
            if (template := group_template([fields[fid] for fid in group]))}

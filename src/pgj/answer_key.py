"""Coordinate-free Answer Key schema (pgj-v3-answer-key-v1), curriculum catalog, and teacher review rendering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .answer_groups import answer_groups, group_label, group_template, validate_answer_groups

SCHEMA_VERSION = "pgj-v3-answer-key-v1"
CURRICULUM_DIR = Path(__file__).parent / "curriculum"
_EMPTY_BLANK_RE = re.compile(r"[（(]\s*[)）]")


def is_grade_two(
    workbook_id: str = "",
    curriculum_version: str = "",
    grade: Any = None,
) -> bool:
    """Return True if the workbook/curriculum targets Grade 2 (二年级), else False."""
    if grade is not None:
        s = str(grade).strip().lower()
        return s in ("2", "g2", "g2a", "g2b", "二", "二年级", "二上", "二下")
    combined = f"{workbook_id} {curriculum_version}".lower()
    if "g2" in combined or "二年级" in combined or "二上" in combined or "二下" in combined:
        return True
    return False


def default_ordered_factors(answer_key: dict[str, Any], *, requires_solution: bool = True) -> bool:
    """Grade 2 requires ordered factors ('每份数在前') by default for solution questions; other grades do not."""
    if not requires_solution:
        return False
    return is_grade_two(
        workbook_id=str(answer_key.get("workbook_id", "")),
        curriculum_version=str(answer_key.get("curriculum_version", "")),
        grade=answer_key.get("grade"),
    )


@dataclass(frozen=True)
class CurriculumCatalog:
    version: str
    knowledge: dict[str, str]  # id -> title
    competencies: dict[str, str]  # id -> title

    @classmethod
    def load(cls, name: str = "curriculum-g2a.json") -> "CurriculumCatalog":
        path = CURRICULUM_DIR / name
        data = json.loads(path.read_text(encoding="utf-8"))
        knowledge = {
            n["id"]: n["title"] for n in data.get("nodes", []) if n.get("kind") == "knowledge"
        }
        competencies = {
            n["id"]: n["title"] for n in data.get("nodes", []) if n.get("kind") == "competency"
        }
        return cls(
            version=str(data.get("version", name)),
            knowledge=knowledge,
            competencies=competencies,
        )

    def prompt_summary(self) -> str:
        kp_lines = [f"- {k}: {v}" for k, v in self.knowledge.items()]
        comp_lines = [f"- {k}: {v}" for k, v in self.competencies.items()]
        return (
            "可用知识点（knowledge_ids）：\n"
            + "\n".join(kp_lines)
            + "\n\n可用核心素养（competency_ids）：\n"
            + "\n".join(comp_lines)
        )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def format_integer_expected(rule: dict[str, Any]) -> str:
    """Format an integer rule's expected value or inclusive [expected_min, expected_max] range (with optional unit)."""
    unit = str(rule.get("unit") or "").strip()
    emin = rule.get("expected_min")
    emax = rule.get("expected_max")
    if _is_strict_int(emin) and _is_strict_int(emax):
        base = str(emin) if emin == emax else f"{emin}-{emax}"
        return f"{base}{unit}"
    exp = rule.get("expected")
    if _is_strict_int(exp):
        return f"{exp}{unit}"
    return ""


def _disambiguate_prompt_label(
    label: str,
    prev_labels: list[str],
    display_template: str = "",
) -> str:
    """Keep only one empty blank placeholder in a single-slot prompt_label."""
    matches = list(_EMPTY_BLANK_RE.finditer(label))
    if len(matches) <= 1:
        return label
    lead = label[: matches[0].start()].strip()
    prior_same = 0
    for prev in prev_labels:
        if len(lead) >= 2 and prev.startswith(lead):
            prior_same += 1
        elif len(prev) >= 4 and len(label) >= 4 and prev[:4] == label[:4]:
            prior_same += 1
    if prior_same > 0:
        target_idx = min(prior_same, len(matches) - 1)
    elif display_template.strip().startswith("{{slot}}"):
        target_idx = len(matches) - 1
    else:
        target_idx = 0

    parts: list[str] = []
    pos = 0
    for idx, m in enumerate(matches):
        parts.append(label[pos : m.start()])
        parts.append(m.group(0) if idx == target_idx else "___")
        pos = m.end()
    parts.append(label[pos:])
    return "".join(parts)


def disambiguate_single_slot_labels(ak: dict[str, Any]) -> int:
    """Disambiguate single-slot integer/choice prompt_labels that contain multiple empty blanks."""
    single_slot_fids = {
        r["field_ids"][0]
        for r in ak.get("rules", [])
        if r.get("kind") in ("integer", "choice") and len(r.get("field_ids", [])) == 1
    }
    changed = 0
    for q in ak.get("questions", []):
        prev_labels: list[str] = []
        for f in q.get("fields", []):
            fid = f.get("field_id", "")
            raw_lbl = str(f.get("prompt_label", ""))
            if fid in single_slot_fids and raw_lbl:
                fixed = _disambiguate_prompt_label(
                    raw_lbl,
                    prev_labels,
                    str(f.get("display_template", "")),
                )
                if fixed != raw_lbl:
                    f["prompt_label"] = fixed
                    changed += 1
            if raw_lbl:
                prev_labels.append(raw_lbl)
    return changed


def validate_answer_key(
    ak: dict[str, Any],
    *,
    catalog: CurriculumCatalog | None = None,
) -> list[str]:
    """Return a list of validation errors; empty list means valid."""
    errors: list[str] = []
    if ak.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}, got {ak.get('schema')!r}")
    if not isinstance(ak.get("page"), int) or ak["page"] <= 0:
        errors.append("page must be a positive integer")
    if ak.get("status") not in ("draft", "teacher_approved"):
        errors.append(f"invalid status: {ak.get('status')!r}")

    questions = ak.get("questions")
    if not isinstance(questions, list) or not questions:
        errors.append("questions must be a non-empty list")
        return errors

    seen_fids: list[str] = []
    for q in questions:
        qid = q.get("question_id")
        if not qid:
            errors.append("question missing question_id")
        fields = q.get("fields")
        if not isinstance(fields, list) or not fields:
            errors.append(f"question {qid} has no fields")
            continue
        for f in fields:
            fid = f.get("field_id")
            if not fid:
                errors.append(f"field in {qid} missing field_id")
                continue
            if "box" in f or "rel_box" in f:
                errors.append(f"field {fid} must not store grading coordinates in answer key")
            seen_fids.append(fid)

    if len(seen_fids) != len(set(seen_fids)):
        errors.append("duplicate field_id found in questions")

    rules = ak.get("rules")
    if not isinstance(rules, list) or not rules:
        errors.append("rules must be a non-empty list")
        return errors

    covered_fids: list[str] = []
    for r in rules:
        rid = r.get("rule_id")
        kind = r.get("kind")
        fids = r.get("field_ids")
        if not rid or not isinstance(fids, list) or not fids:
            errors.append(f"rule {rid!r} missing rule_id or field_ids")
            continue
        covered_fids.extend(fids)

        if kind == "integer":
            has_single = _is_strict_int(r.get("expected"))
            has_range = (
                _is_strict_int(r.get("expected_min"))
                and _is_strict_int(r.get("expected_max"))
                and int(r["expected_min"]) <= int(r["expected_max"])
            )
            if len(fids) != 1 or not (has_single or has_range):
                errors.append(
                    f"integer rule {rid} must have 1 field_id and int expected or valid [expected_min, expected_max] range"
                )
            if "unit" in r and r["unit"] is not None:
                if not isinstance(r["unit"], str) or not r["unit"].strip() or re.search(r"[\d\r\n]", r["unit"]):
                    errors.append(f"integer rule {rid} unit must be a non-empty string without digits or newlines")
        elif kind == "choice":
            if len(fids) != 1 or not isinstance(r.get("accepted"), list):
                errors.append(f"choice rule {rid} must have 1 field_id and accepted list (empty list allowed for expected-blank checkboxes)")
        elif kind == "open_question":
            if not str(r.get("basis", "")).strip():
                errors.append(f"open_question rule {rid} must provide non-empty basis")
        elif kind == "skip":
            pass
        else:
            errors.append(f"rule {rid} has unsupported kind {kind!r}")

        if catalog is not None:
            for kp in r.get("knowledge_ids", []):
                if kp not in catalog.knowledge:
                    errors.append(f"rule {rid} references unknown knowledge_id {kp!r}")
            for comp in r.get("competency_ids", []):
                if comp not in catalog.competencies:
                    errors.append(f"rule {rid} references unknown competency_id {comp!r}")

    single_slot_fids = {
        r["field_ids"][0]
        for r in rules
        if r.get("kind") in ("integer", "choice") and len(r.get("field_ids", [])) == 1
    }
    for q in questions:
        for f in q.get("fields", []) or []:
            fid = f.get("field_id", "")
            if fid in single_slot_fids:
                lbl = str(f.get("prompt_label", ""))
                if len(_EMPTY_BLANK_RE.findall(lbl)) > 1:
                    errors.append(
                        f"field {fid} prompt_label contains multiple empty blanks; disambiguate to 1 blank"
                    )

    expected_set = set(seen_fids)
    covered_set = set(covered_fids)
    if expected_set != covered_set:
        missing = sorted(expected_set - covered_set)
        extra = sorted(covered_set - expected_set)
        errors.append(f"field coverage mismatch: missing_in_rules={missing}, extra_in_rules={extra}")

    errors.extend(validate_answer_groups(ak))
    return errors


def build_transcription_checklist(ak: dict[str, Any]) -> str:
    """Build an answer-free transcription checklist from a V3 AnswerKey (or legacy Phase 0 key)."""
    lines = [
        f"本页是小学数学作业本第 {ak['page']} 页，请逐空原样转写以下所有空号（不含任何答案，切勿漏空）："
    ]
    rule_by_fid = {fid: r for r in ak["rules"] for fid in r["field_ids"]}
    rule_kind_by_fid = {fid: r["kind"] for fid, r in rule_by_fid.items()}

    for q_idx, q in enumerate(ak["questions"], start=1):
        fids = [f for f in q["fields"] if rule_kind_by_fid.get(f["field_id"]) != "skip"]
        if not fids:
            continue
        title = q.get("title", "")
        layout_hint = q.get("layout_hint", "")
        header = f"\n大题 {q_idx}（{q['question_id']}，共 {len(fids)} 空）"
        if title:
            header += f"：{title}"
        if layout_hint:
            header += f"【排布：{layout_hint}】"
        lines.append(header)

        # If V3 answer key has prompt_label, use pure text checklist (zero coordinates)
        if any("prompt_label" in f for f in fids):
            prev_labels: list[str] = []
            for f in fids:
                fid = f["field_id"]
                kind = f.get("slot_kind") or rule_kind_by_fid.get(fid, "unknown")
                rule_unit = str((rule_by_fid.get(fid) or {}).get("unit") or "").strip()
                tag = (
                    "解答/开放区"
                    if kind == "open_question"
                    else (
                        "口诀/文字空"
                        if kind == "choice"
                        else ("数值+单位空，请连同手写单位原样抄录" if rule_unit else "数字空")
                    )
                )
                raw_label = str(f.get("prompt_label", ""))
                label = (
                    _disambiguate_prompt_label(
                        raw_label,
                        prev_labels,
                        str(f.get("display_template", "")),
                    )
                    if kind in ("integer", "choice") and raw_label
                    else raw_label
                )
                if raw_label:
                    prev_labels.append(raw_label)
                lines.append(f"  - {fid}（{tag}）：{label}" if label else f"  - {fid}（{tag}）")
        else:
            # Backward-compatible layout rows for Phase 0 extracted keys
            rows: list[list[dict[str, Any]]] = []
            for f in sorted(fids, key=lambda item: (item["rel_box"][1], item["rel_box"][0])):
                y_center = f["rel_box"][1] + f["rel_box"][3] / 2
                placed = False
                for row in rows:
                    ry = row[0]["rel_box"][1] + row[0]["rel_box"][3] / 2
                    if abs(y_center - ry) < 0.025:
                        row.append(f)
                        placed = True
                        break
                if not placed:
                    rows.append([f])
            for row in rows:
                row.sort(key=lambda item: item["rel_box"][0])
            for r_idx, row in enumerate(rows, start=1):
                desc = []
                for f in row:
                    fid = f["field_id"]
                    kind = rule_kind_by_fid.get(fid, "unknown")
                    tag = (
                        "解答/开放区"
                        if kind == "open_question"
                        else ("口诀/文字空" if kind == "choice" else "数字空")
                    )
                    x_pct = int(round((f["rel_box"][0] + f["rel_box"][2] / 2) * 100))
                    y_pct = int(round((f["rel_box"][1] + f["rel_box"][3] / 2) * 100))
                    desc.append(f"{fid}({tag}, 约横向{x_pct}%/纵向{y_pct}%)")
                lines.append(f"  第 {r_idx} 行（从左到右）：" + "， ".join(desc))

    lines.append("\n请输出包含以上全部空号的 JSON 对象。")
    return "\n".join(lines)


def render_teacher_review_markdown(
    ak: dict[str, Any],
    *,
    catalog: CurriculumCatalog | None = None,
) -> str:
    """Render a lightweight text-only review sheet for the teacher (no boxes)."""
    rule_by_fid: dict[str, dict[str, Any]] = {}
    for r in ak["rules"]:
        for fid in r["field_ids"]:
            rule_by_fid[fid] = r

    groups = answer_groups(ak)
    members = {fid: group for group in groups for fid in group}

    def standard(r: dict) -> str:
        if r.get("kind") == "integer":
            return f"`{format_integer_expected(r)}`（{r.get('basis', '')}）"
        if r.get("kind") == "choice":
            return f"`{' / '.join(str(x) for x in r.get('accepted', []))}`（{r.get('basis', '')}）"
        return str(r.get("basis", ""))

    lines = [
        f"# 第 {ak['page']} 页答案表核对稿（状态：{ak.get('status', 'draft')}）",
        "",
        f"- 作业本：`{ak.get('workbook_id', '')}`",
        f"- 大题数：{len(ak['questions'])}，总空数：{sum(len(q['fields']) for q in ak['questions'])}，规则数：{len(ak['rules'])}",
        "",
        "| 题号 | 空号 | 位置／题面 | 判法 | 标准答案／评分依据 | 知识点 | 核心素养 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for q in ak["questions"]:
        qid = q["question_id"]
        fields = {f["field_id"]: f for f in q["fields"]}
        for f in q["fields"]:
            fid = f["field_id"]
            row = members.get(fid, [fid])
            if row[0] != fid:
                continue
            rules = [rule_by_fid.get(i, {}) for i in row]
            rules = list({r.get("rule_id"): r for r in rules}.values())
            kind = " / ".join(dict.fromkeys(r.get("kind", "") for r in rules))
            ans = "、".join(standard(r) for r in rules)
            kps = ", ".join(
                f"{k}({catalog.knowledge[k]})" if catalog and k in catalog.knowledge else k
                for k in dict.fromkeys(k for r in rules for k in r.get("knowledge_ids", []))
            )
            comps = ", ".join(
                f"{c}({catalog.competencies[c]})" if catalog and c in catalog.competencies else c
                for c in dict.fromkeys(c for r in rules for c in r.get("competency_ids", []))
            )
            parts = [fields[i] for i in row]
            label = group_label(parts, group_template(parts)) if len(row) > 1 else f.get("prompt_label", "")
            lines.append(f"| {qid} | `{' + '.join(row)}` | {label} | `{kind}` | {ans} | {kps} | {comps} |")
    lines.append("")
    return "\n".join(lines)

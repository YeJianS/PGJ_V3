"""One grade, one teacher action and one mark per answer, with immutable source readings."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import NamedTuple

from .answer_groups import answer_groups, group_label, group_template


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class UnitPlan(NamedTuple):
    digest: str
    groups: list[dict]
    questions: list[dict]


def unit_plan(key: dict | None) -> UnitPlan:
    """Only derive legacy groups from the exact rubric frozen at capture time."""
    if not key:
        return UnitPlan("", [], [])
    fields = {f["field_id"]: (q.get("question_id", qi), f)
              for qi, q in enumerate(key.get("questions", [])) for f in q.get("fields", []) if f.get("field_id")}
    groups = []
    for ids in answer_groups(key):
        parts = [fields[f][1] for f in ids]
        template = group_template(parts)
        label = group_label(parts, template)
        groups.append({"field_ids": ids, "template": template, "label": label})
    # Count every linked answer in question order, including different printed units.
    counts = Counter(fields[g["field_ids"][0]][0] for g in groups)
    ordinal = Counter()
    for group in groups:
        qid = fields[group["field_ids"][0]][0]
        if counts[qid] > 1:
            ordinal[qid] += 1
            group["label"] = f"第{ordinal[qid]}组 · " + group["label"]
    return UnitPlan(_digest(key), groups, key.get("questions", []))


def freeze_units(run: dict, key: dict) -> dict:
    """Freeze boundaries, not answers. Component records stay available for exact replay."""
    units = unit_plan(key).groups
    return {**run, "answer_units": units} if units or "answer_groups" in key else run


def override_key(record: dict, fid: str = "") -> str:
    """A whole-response decision must not overwrite a component's earlier review."""
    ids = record.get("member_ids")
    return "unit:" + _digest(ids) if ids else (fid or record["field_id"])


def _verdict(values: list[str]) -> str:
    # Never let an incorrect operand make a pending answer batch-confirmable.
    if any(v not in ("correct", "incorrect") for v in values):
        return "uncertain"
    return "incorrect" if "incorrect" in values else "correct"


def _fill(template: str | None, readings: list[dict]) -> str:
    values = [str(r.get("literal") or ("空" if r.get("status") == "blank" else "？")) for r in readings]
    if not template or template.count("{{slot}}") != len(values):
        return "、".join(values)
    pieces = template.split("{{slot}}")
    return pieces[0] + "".join(a + b for a, b in zip(values, pieces[1:], strict=True))


def group_reference(ids: list[str], template: str | None, rules: dict, formatter) -> str:
    """Format approved material once. Keep restrictions such as non-unique solutions."""
    if any(fid not in rules for fid in ids):
        return ""
    row = [rules[fid] for fid in ids]
    if template and all(r.get("kind") in ("integer", "choice") and len(r["field_ids"]) == 1 for r in row):
        values = [formatter(r) for r in row]
        if all(values) and all("/" not in v for v in values):
            return _fill(template, [{"literal": v} for v in values])
    texts = []
    for rule in {id(r): r for r in row}.values():
        text = re.sub(r"^条件联动空[（(][^）)]*[）)][：:]\s*", "", formatter(rule))
        if template and rule.get("field_ids") == ids and text.startswith("参考值为"):
            values, separator, note = text.removeprefix("参考值为").strip().partition("，")
            parts = values.rstrip("。").split("、")
            if len(parts) == len(ids) and all(re.fullmatch(r"[0-9.×÷+*/-]+", s) for s in parts):
                text = "参考写法 " + _fill(template, [{"literal": s} for s in parts]) + separator + note
        if text:
            texts.append(text)
    return "、".join(texts)


def _record(group: dict, parts: list[dict]) -> dict:
    """Keep alternatives from each individual call together. Never splice competing readings."""
    ids = group["field_ids"]
    template = group.get("template")
    verdict = _verdict([r["verdict"] for r in parts])
    primary = next((r for r in parts if r["verdict"] == verdict), parts[0])
    by_call = defaultdict(dict)
    for fid, part in zip(ids, parts, strict=True):
        for read in part.get("readings") or []:
            if read.get("call") is not None:
                by_call[read["call"]][fid] = read
    alternatives = []
    for index, row in by_call.items():
        if not all(f in row for f in ids):
            continue
        values = [row[f] for f in ids]
        corrections = list(dict.fromkeys(v["correction"] for v in values if v.get("correction")))
        if any(v.get("literal") or v.get("status") == "blank" for v in values) or corrections:
            alternatives.append({"call": index, "literal": _fill(template, values),
                                 **({"correction": "、".join(corrections)} if corrections else {})})
    literal = _fill(template, parts) if any(r.get("literal") for r in parts) else ""
    assembled = bool(literal and by_call and not any(a["literal"] == literal for a in alternatives))
    statuses = {r.get("status") for r in parts}
    status = "blank" if statuses == {"blank"} else ("written" if statuses == {"written"} else "unclear")
    return {
        "field_id": ids[0], "member_ids": ids, "kind": "open_question",
        "source": primary.get("source"), "method": "answer_unit",
        "verdict": verdict, "status": status, "reason": primary.get("reason", ""),
        "literal": literal, "assembled": assembled,
        "review_note": "、".join(dict.fromkeys(r["review_note"] for r in parts if r.get("review_note"))),
        "readings": alternatives, "review_required": any(
            r["verdict"] != "correct" and r.get("review_required", True) for r in parts
        ),
        **{attr: list(dict.fromkeys(x for p in parts for x in p.get(attr) or []))
           for attr in ("knowledge_ids", "competency_ids")},
    }


def _value(override: dict | str) -> str:
    return override["teacher_verdict"] if isinstance(override, dict) else override


def project_units(run: dict, overrides: dict, plan: UnitPlan | None = None) -> tuple[dict, dict]:
    """Build a read-only view. Accept both store metadata and the report's verdict strings."""
    if run.get("_projected_units"):
        return run, overrides
    units = run.get("answer_units")
    matching = bool(plan and plan.digest and plan.digest == run.get("frozen_inputs", {}).get("answer_key_sha256"))
    if units is None and matching:
        units = plan.groups
    if not units:
        return run, overrides
    questions = run.get("display_questions", plan.questions if matching else []) or []
    owners = {f["field_id"]: i for i, q in enumerate(questions) for f in q["fields"]}
    records = run["records"].copy()
    effective = overrides.copy()
    excluded = list(run.get("excluded_fields") or [])
    labels, hidden = {}, set()
    for group in units:
        ids = group["field_ids"]
        first = ids[0]
        if first not in owners or any(owners.get(f) != owners[first] for f in ids):
            continue
        if all(f in excluded for f in ids):
            excluded = [f for f in excluded if f not in ids[1:]]
            for fid in ids:
                records.pop(fid, None)
                effective.pop(fid, None)
        elif all(f in records and f not in excluded for f in ids):
            parts = [records[f] for f in ids]
            if any(r.get("status") == "blank" and r.get("source") != "objective" for r in parts):
                # Legacy blanks weren't assessed. Do not turn them into grades.
                continue
            merged = _record(group, parts)
            # Older individually confirmed answers count only for those fields.
            # An override on one operand cannot decide an unreviewed sibling.
            previous = {f: effective.pop(f) for f in ids if f in effective}
            decision = effective.pop(override_key(merged), None)
            if previous:
                merged["prior_reviews"] = [
                    {"position": i, "verdict": _value(previous[f]),
                     "note": previous[f].get("teacher_note", "") if isinstance(previous[f], dict) else ""}
                    for i, f in enumerate(ids, 1) if f in previous
                ]
            if decision is not None:
                effective[first] = decision
            elif previous:
                values = [_value(previous[f]) if f in previous else records[f]["verdict"] for f in ids]
                remaining = any(f not in previous and records[f]["verdict"] != "correct"
                                and records[f].get("review_required", True) for f in ids)
                if len(previous) == len(ids):
                    # Every component has its own review, possibly from different teachers.
                    effective[first] = ({"teacher_verdict": _verdict(values), "teacher_note": ""}
                                        if isinstance(previous[first], dict) else _verdict(values))
                else:
                    # Keep a mixed result distinct from a teacher decision on the entire answer.
                    merged["machine_verdict"] = merged["verdict"]
                    merged["initial_review_required"] = merged["review_required"]
                    merged["verdict"] = "uncertain" if remaining else _verdict(values)
                    merged["review_required"] = remaining
            records[first] = merged
            for f in ids[1:]:
                del records[f]
        else:
            # An old partial supplement must not hide ungraded components.
            continue
        labels[first] = group
        hidden.update(ids[1:])
    if not labels:
        return run, overrides

    def field(f: dict) -> dict:
        group = labels.get(f["field_id"])
        return ({**f, "prompt_label": group["label"], "member_ids": group["field_ids"],
                 "answer_template": group.get("template")} if group else f)

    display = [{**q, "fields": [field(f) for f in q["fields"] if f["field_id"] not in hidden]}
               for q in questions]
    projected = {**run, "records": records, "display_questions": display, "_projected_units": True}
    if "excluded_fields" in run:
        projected["excluded_fields"] = excluded
    return projected, effective

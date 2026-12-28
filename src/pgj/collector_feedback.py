"""Student-facing projection of frozen grading records and teacher decisions."""

from __future__ import annotations

import re
from typing import Any


def display_questions(answer_key: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep the question order and locator inputs that belonged to this scan."""
    return [
        {
            "question_id": q["question_id"],
            "title": q.get("title", ""),
            "fields": [
                {"field_id": f["field_id"], "prompt_label": f.get("prompt_label", "")}
                for f in q["fields"]
            ],
        }
        for q in answer_key["questions"]
    ]


def student_verdicts(run: dict[str, Any], overrides: dict[str, str]) -> dict[str, str]:
    verdicts = {}
    for fid, record in run.get("records", {}).items():
        verdict = overrides.get(fid, record.get("verdict"))
        verdicts[fid] = verdict if verdict in ("correct", "incorrect") else "review"
    return verdicts


def _question_numbers(questions: list[dict]) -> list[str]:
    # Printed numbering often continues on the right page. A decimal is not a heading.
    sequential = [str(i) for i in range(1, len(questions) + 1)]
    printed = []
    for q in questions:
        heading = re.match(r"^\s*(?:第\s*([0-9]{1,3})\s*题|([0-9]{1,3})[.．、](?!\d))",
                           q.get("title") or "")
        if not heading:
            return sequential
        printed.append(str(int(heading[1] or heading[2])))
    return printed if len(set(printed)) == len(questions) else sequential


def question_numbers(questions: list[dict[str, Any]], verdicts: dict[str, str]) -> dict[str, str]:
    numbers = {
        f["field_id"]: number
        for number, question in zip(_question_numbers(questions), questions)
        for f in question["fields"]
    }
    for fid in verdicts:
        if fid in numbers:
            continue
        # Older runs can outlive their answer key. Only recover explicit qN identifiers.
        match = re.match(r"^q(\d+)(?:[_-]|$)", fid)
        numbers[fid] = match[1] if match else ""
    return numbers


def omitted_labels(run: dict) -> list[str]:
    excluded = set(run.get("excluded_fields") or [])
    questions = run.get("display_questions") or []
    labels = {f["field_id"]: f"第{n}题 " + (f.get("prompt_label") or f"第{i}空")
              for n, q in zip(_question_numbers(questions), questions)
              for i, f in enumerate(q["fields"], 1) if f["field_id"] in excluded}
    return [labels.get(fid, fid) for fid in run.get("excluded_fields") or []] + _action_labels(run, questions)


def _action_labels(run: dict, questions: list[dict]) -> list[str]:
    numbers = {q.get("question_id"): n for n, q in zip(_question_numbers(questions), questions)}
    return [f"第{numbers[a['question_id']]}题{a['label']}" if a["question_id"] in numbers else a["label"]
            for a in run.get("ungraded_actions", [])]


def omission_info(run: dict, questions: list[dict]) -> dict:
    """No rubric, prompt text or internal IDs in the student-facing notice."""
    excluded = set(run.get("excluded_fields") or [])
    actions = _action_labels(run, questions)
    if actions:
        other = _field_omissions(excluded, questions)
        note = "、".join(actions) + "未批"
        if other:
            note = other["note"] + "，" + note
        return {"short": f"未批{len(excluded) + len(actions)}处", "note": note}
    return _field_omissions(excluded, questions)


def _field_omissions(excluded: set, questions: list[dict]) -> dict:
    if not excluded:
        return {}
    numbers, covered = [], set()
    whole = True
    for number, question in zip(_question_numbers(questions), questions):
        fields = {f["field_id"] for f in question["fields"]}
        missing = excluded & fields
        if missing:
            numbers.append(number)
            covered.update(missing)
            whole &= fields == missing
    if covered != excluded or len(set(numbers)) != len(numbers):
        return {"short": f"未批{len(excluded)}处", "note": f"本页有{len(excluded)}处未批"}
    where = "第" + "、".join(numbers) + "题"
    if whole:
        return {"short": f"未批{len(numbers)}题", "note": where + "未批"}
    return {"short": f"未批{len(excluded)}处", "note": f"{where}有{len(excluded)}处未批"}


def needs_objective_notice(run: dict, questions: list[dict], verdicts: dict[str, str], omission: dict) -> bool:
    """An old objective run without an explicit coverage record cannot prove a complete page."""
    has_drawing = any(r.get("source") == "drawing" for r in run.get("records", {}).values())
    expected = {f["field_id"] for q in questions for f in q["fields"]} - set(run.get("not_required_fields", []))
    covered = run.get("excluded_fields") == [] and not omission and bool(verdicts) and set(verdicts) == expected
    return (run.get("scope") == "objective" and not has_drawing and not covered
            and not (omission and verdicts))


def device_summary(run: dict, questions: list[dict], verdicts: dict[str, str]) -> dict:
    """The device only needs question numbers, never answer-key text."""
    omission = omission_info(run, questions)
    result = grade_summary(verdicts, question_numbers(questions, verdicts),
                           objective_only=needs_objective_notice(run, questions, verdicts, omission))
    if omission:
        if result["grade"] == "全对":
            result["grade"] = "已批全对"
            result["summary"] = "已批部分均判对"
        result["summary"] += "；" + omission["note"]
        result["omission"] = omission
    return result


def grade_summary(verdicts: dict[str, str], numbers: dict[str, str], *, objective_only: bool = False,
                  omitted: list[str] | None = None) -> dict[str, Any]:
    wrong = list(dict.fromkeys(n for fid, n in numbers.items() if n and verdicts.get(fid) == "incorrect"))
    review = list(dict.fromkeys(n for fid, n in numbers.items() if n and verdicts.get(fid) == "review"))
    unknown_wrong = any(not numbers[fid] and v == "incorrect" for fid, v in verdicts.items())
    unknown_review = any(not numbers[fid] and v == "review" for fid, v in verdicts.items())
    parts = []
    if wrong:
        parts.append(f"有错：第{'、'.join(wrong)}题")
    if review:
        parts.append(f"待定：第{'、'.join(review)}题")
    if unknown_wrong or unknown_review:
        parts.append("部分作答的题号待核")
    pending = not verdicts or "review" in verdicts.values()
    grade = "待定" if pending else "全对"
    if unknown_wrong:
        grade = "错题待核"
    elif wrong:
        grade = f"错{len(wrong)}题"
    if objective_only:
        if not verdicts:
            return {"grade": "未评", "state": "ungraded", "summary": "本页暂无可自动批改的作答",
                    "incorrect_questions": [], "review_questions": []}
        parts.insert(0, "仅批客观题" if parts else "仅批客观题，均判对")
    if omitted:
        if grade == "全对":
            grade = "已批全对"
        parts.append("未批：" + "、".join(omitted))
    return {
        "grade": grade,
        "state": "review" if pending else "graded",
        "summary": "；".join(parts) or ("尚无逐格判定" if pending else "本页作答全部判对"),
        "incorrect_questions": wrong,
        "review_questions": review,
    }

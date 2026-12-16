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


def question_numbers(questions: list[dict[str, Any]], verdicts: dict[str, str]) -> dict[str, str]:
    numbers = {
        f["field_id"]: str(index)
        for index, question in enumerate(questions, 1)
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
    labels = {f["field_id"]: f"第{n}题 " + (f.get("prompt_label") or f"第{i}空")
              for n, q in enumerate(run.get("display_questions") or [], 1)
              for i, f in enumerate(q["fields"], 1) if f["field_id"] in excluded}
    return [labels.get(fid, fid) for fid in run.get("excluded_fields") or []]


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
            return {"grade": "未评", "state": "ungraded", "summary": "本页没有可判的客观题",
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

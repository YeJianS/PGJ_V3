"""Read-only, roster-complete evidence for one class and one workbook."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain
from typing import Any
from urllib.parse import quote

from .answer_key import CurriculumCatalog
from .collector_feedback import (
    needs_objective_notice,
    omission_info,
    question_numbers,
    student_verdicts,
)
from .report_bank import approved_keys, page_items, report_catalog, rule_answer
from .response_units import group_reference, override_key, project_units, unit_plan
from .service import _sha256_json, needs_teacher, visible_field
from .storage import (
    GRADED_SCAN_HISTORY,
    UNASSIGNED_WORKBOOK_ID,
    UNSCORED_SCAN_HISTORY,
    PGJStore,
    decode_submission,
    legacy_unit_plan,
)
from .time_utils import iso_to_epoch_seconds, to_beijing_iso

REPORT_SCAN_STATES = {
    "archived_marked": "archived",
    "awaiting_answer_key": "ungraded",
    "requeued": "grading",
    "processing": "grading",
    "failed": "error",
}


def _workbooks(
    conn: sqlite3.Connection, class_id: str, scans: Iterable[sqlite3.Row], requested: str | None,
) -> tuple[list[dict[str, str]], str | None, str]:
    """Offer bound books even before first use, plus this roster's historical books."""
    row = conn.execute("SELECT workbook_id FROM classes WHERE id=?", (class_id,)).fetchone()
    if not row:
        raise KeyError(class_id)
    catalog = {w["id"]: w for w in conn.execute("SELECT id, name, curriculum_file FROM workbooks")}
    bound = [w[0] for w in conn.execute(
        "SELECT workbook_id FROM class_workbooks WHERE class_id=? ORDER BY is_default DESC, workbook_id",
        (class_id,),
    )]
    if not bound and row[0] in catalog:
        bound = [row[0]]
    latest = {}
    for scan in scans:
        wb = scan["workbook_id"]
        if wb and wb != UNASSIGNED_WORKBOOK_ID:
            latest[wb] = max(latest.get(wb, 0), iso_to_epoch_seconds(scan["captured_at"]))
    ids = list(dict.fromkeys([*bound, *latest]))
    if requested is not None and requested not in ids:
        raise ValueError("该班级无此作业本")
    selected = requested or max(ids, key=lambda wb: latest.get(wb, 0), default=None)
    books = [{"id": wb, "name": catalog[wb]["name"] if wb in catalog else wb} for wb in ids]
    curriculum = catalog[selected]["curriculum_file"] if selected in catalog else ""
    return books, selected, curriculum


def _result(student_id: str) -> dict[str, Any]:
    return {
        "student_id": student_id, "state": "missing", "captured_at": None,
        "archived": False, "archive_url": None, "photo_url": None,
        "submission_id": None, "submissions": [], "fields": [],
        "objective_only": False, "excluded": 0,
        "answer_key_sha256": "", "key_status": "missing",
    }


def visible_scan_run(run: dict) -> dict:
    """Match the report and photo projections without changing the stored run or asserting unknown coverage."""
    excluded = set(run.get("excluded_fields") or [])
    records = run.get("records", {})
    excluded.update(fid for fid, record in records.items() if not visible_field(record))
    if not excluded:
        return run
    return {**run, "excluded_fields": sorted(excluded),
            "records": {fid: record for fid, record in records.items() if fid not in excluded}}


def _effective_verdicts(run: dict, overrides: dict[str, str]) -> tuple[dict[str, str], int]:
    """Use exactly the same eligible cells and teacher decisions in both projections."""
    visible = visible_scan_run(run)
    verdicts = {fid: "uncertain" if v == "review" else v for fid, v in student_verdicts(visible, overrides).items()}
    return verdicts, len(visible.get("excluded_fields") or []) + len(run.get("ungraded_actions", []))


def _graded_fields(
    result: dict, run: dict, overrides: dict[str, str], key: dict | None, catalog: CurriculumCatalog,
) -> None:
    """Use frozen wording and decisions. Never attach a newer key to an old field ID."""
    digest = run.get("frozen_inputs", {}).get("answer_key_sha256") or ""
    result["answer_key_sha256"] = digest
    if key is None:
        status = "missing"
    elif not digest:
        status = "unknown"
    else:
        status = "matched" if digest == key["digest"] else "changed"
    result["key_status"] = status
    matched = key if status == "matched" else {}
    run, overrides = project_units(run, overrides, matched.get("plan"))
    catalog = matched.get("catalog", catalog)
    questions = run.get("display_questions", matched.get("questions", []))
    labels = {f["field_id"]: (q, f, i) for q in questions for i, f in enumerate(q["fields"], 1)}
    verdicts, result["excluded"] = _effective_verdicts(run, overrides)
    if result["excluded"]:
        result["omission_note"] = omission_info(visible_scan_run(run), questions).get("note", "")
    elif verdicts and needs_objective_notice(run, questions, verdicts, {}):
        result["coverage_unknown"] = True
    fields = result["fields"]
    for fid, number in question_numbers(questions, verdicts).items():
        if fid not in verdicts:
            continue
        record = run["records"][fid]
        question, field, position = labels.get(fid, ({}, {}, None))
        rule = matched.get("rules", {}).get(fid, {})
        knowledge = list(dict.fromkeys(record.get("knowledge_ids") or rule.get("knowledge_ids") or []))
        competencies = list(dict.fromkeys(record.get("competency_ids") or rule.get("competency_ids") or []))
        fields.append({
            "field_id": fid, "number": number, "position": position, "question_id": question.get("question_id", ""),
            "title": question.get("title") or "", "prompt": field.get("prompt_label") or "",
            "kind": record.get("kind") or rule.get("kind") or "",
            "answer": (group_reference(record["member_ids"], field.get("answer_template"),
                                       matched.get("rules", {}), rule_answer)
                       if record.get("member_ids") else rule.get("answer", "")),
            **({"cell_id": override_key(record), "assembled": record["assembled"]} if record.get("member_ids") else {}),
            "literal": str(record["literal"]) if record.get("literal") is not None else "",
            "reviewed": fid in overrides,
            **({"partly_reviewed": True} if record.get("prior_reviews") and fid not in overrides else {}),
            "needs_review": fid not in overrides and needs_teacher({**record, "verdict": verdicts[fid]}),
            "verdict": verdicts[fid],
            "knowledge_ids": knowledge, "competency_ids": competencies,
            "knowledge": [catalog.knowledge.get(k, k) for k in knowledge],
            "competencies": [catalog.competencies.get(k, k) for k in competencies],
        })
    result["objective_only"] = run.get("scope") == "objective"
    result["state"] = "graded" if fields else "ungraded"
    if any(f["verdict"] == "uncertain" for f in fields):
        result["state"] = "review"


def _load_keys(
    conn: sqlite3.Connection, workbook: str | None, curriculum: str, include_bank: bool,
) -> tuple[dict, list[dict]]:
    if not workbook:
        return {}, []
    bank = []
    keys = {}
    for key in approved_keys(conn, workbook):
        digest = _sha256_json(key)
        catalog = report_catalog(curriculum, key.get("curriculum_version", ""))
        if include_bank:
            bank.extend(page_items(key, workbook, catalog, digest))
        rules = [{**r, "answer": rule_answer(r)} for r in key.get("rules") or [] if isinstance(r, dict)]
        covered = Counter(fid for rule in rules for fid in (rule.get("field_ids") or []))
        keys[key["page"]] = {
            "digest": digest, "plan": unit_plan(key), "catalog": catalog, "questions": key.get("questions") or [],
            "rules": {fid: r for r in rules for fid in (r.get("field_ids") or []) if covered[fid] == 1},
        }
    return keys, bank


def _runs(
    conn: sqlite3.Connection, class_id: str, workbook: str | None, first: dict[str, dict],
) -> Iterator[tuple[str, int, dict, dict[str, str]]]:
    if not first:
        return
    overrides = defaultdict(dict)
    for sid, fid, verdict in conn.execute("""
        SELECT o.submission_id, o.field_id, o.teacher_verdict
        FROM field_overrides o JOIN submissions s ON s.id=o.submission_id
        WHERE s.class_id=? AND s.workbook_id=?
    """, (class_id, workbook)):
        overrides[sid][fid] = verdict
    # Large model responses live in run_json. Stream only the first run per
    # student/page, and keep parameter batches under SQLite's variable limit.
    ids = list(first)
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        params = ",".join("?" for _ in batch)
        for sid, page, raw, snapshot in conn.execute(
            f"SELECT id, page, run_json, review_plan_json FROM submissions WHERE id IN ({params})", batch
        ):
            yield sid, page, decode_submission(raw, snapshot), overrides[sid]


def _comparison(runs: Iterable[tuple[str, int, dict, dict[str, str]]], conn: sqlite3.Connection,
                workbook: str | None) -> dict:
    """Only compare identical frozen fields. Do not disclose peer students or their answers."""
    counts = defaultdict(Counter)
    plans = {}
    for _, page, run, overrides in runs:
        sha = run.get("frozen_inputs", {}).get("answer_key_sha256")
        if not sha:
            continue
        if workbook and page not in plans and "answer_units" not in run and len(run["records"]) > 1:
            plans[page] = legacy_unit_plan(conn, workbook, page)
        run, overrides = project_units(run, overrides, plans.get(page))
        verdicts, _ = _effective_verdicts(run, overrides)
        for fid, verdict in verdicts.items():
            counts[page, sha, fid, override_key(run["records"][fid], fid)][verdict] += 1
    return {"cells": [
        {"page": page, "sha": sha, "field_id": fid, **({"cell_id": cell} if cell != fid else {}), **metrics}
        for (page, sha, fid, cell), metrics in counts.items()
    ]}


def class_report_data(
    store: PGJStore, class_id: str, workbook_id: str | None = None, *,
    include_bank: bool = False, comparison: bool = False,
) -> dict[str, Any]:
    """Caller authorizes the class. Read all projections from one consistent SQLite snapshot."""
    with store._conn() as conn:
        conn.execute("BEGIN")
        graded = conn.execute(
            f"SELECT * FROM ({GRADED_SCAN_HISTORY}) ORDER BY julianday(captured_at), id", (class_id,)
        ).fetchall()
        pending = conn.execute(UNSCORED_SCAN_HISTORY, (class_id,)).fetchall()
        books, workbook, curriculum = _workbooks(conn, class_id, chain(graded, pending), workbook_id)
        by_page = defaultdict(dict)
        first = {}
        seen_submissions = set()
        for scan in graded:
            # Multiple historical capture pages can reference the same graded copy.
            if scan["workbook_id"] != workbook or scan["id"] in seen_submissions:
                continue
            page, student, sid = scan["page"], scan["student_id"], scan["id"]
            seen_submissions.add(sid)
            result = by_page[page].setdefault(student, _result(student))
            if result["submission_id"] is None:
                first[sid] = result
                result["submission_id"] = sid
            if comparison:
                continue
            url = f"/api/submissions/{quote(sid, safe='')}/photo"
            if not result["submissions"]:
                result.update(photo_url=url, captured_at=iso_to_epoch_seconds(scan["captured_at"]))
            result["submissions"].append({
                "id": sid, "page": page, "created_at": to_beijing_iso(scan["captured_at"]), "photo_url": url,
            })
        runs = _runs(conn, class_id, workbook, first)
        if comparison:
            return _comparison(runs, conn, workbook)
        keys, bank = _load_keys(conn, workbook, curriculum, include_bank)
        students = [dict(r) for r in conn.execute(
            "SELECT id, seat_no AS number, name FROM students WHERE class_id=? AND active=1 ORDER BY seat_no,id",
            (class_id,),
        )]
        for scan in pending:
            if scan["workbook_id"] != workbook:
                continue
            student = scan["student_id"]
            result = by_page[scan["page"]].setdefault(student, _result(student))
            url = f"/api/capture-pages/{quote(scan['id'], safe='')}/photo"
            state = REPORT_SCAN_STATES[scan["status"]]
            if state == "archived":
                result.update(archived=True, archive_url=url)
            if result["submission_id"] or (state == "archived" and result["state"] not in ("missing", "archived")):
                continue
            result.update(state=state, photo_url=url)
            if result["captured_at"] is None:
                result["captured_at"] = iso_to_epoch_seconds(scan["captured_at"])
        fallback = report_catalog(curriculum)
        for sid, page, run, overrides in runs:
            _graded_fields(first[sid], run, overrides, keys.get(page), fallback)

    pages = []
    for page, rows in by_page.items():
        # A rescan or a late review must not move an older assignment to the end of a trend.
        captured_at = min(r["captured_at"] for r in rows.values())
        results = [rows.get(s["id"]) or _result(s["id"]) for s in students]
        pages.append({"page": page, "captured_at": captured_at, "results": results})
    return {
        "class_id": class_id, "workbooks": books, "workbook_id": workbook, "students": students,
        "pages": sorted(pages, key=lambda p: (p["captured_at"], p["page"])),
        **({"bank": bank} if include_bank else {}),
    }

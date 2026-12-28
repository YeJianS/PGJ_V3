"""Opt-in objective grading. No teacher decisions, no LLM judging and no request retries."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from . import written_equations as written
from .canonical import matches_with_pinyin, resolve_unit_spec
from .collector_feedback import display_questions
from .drawing_review import add_drawing_reviews, replay_drawing_reviews
from .grader import grade_deterministic
from .length_sum import SUM_VERSION, grade_length, sum_prompt
from .objective import (
    OBJECTIVE_SYSTEM,
    OBJECTIVE_VERSION,
    equation_prompt,
    objective_ids,
    objective_key,
    page_prompt,
    read_fields,
)
from .objective_conflicts import guard_conflicts
from .objective_consensus import observations, recover_readings
from .objective_ocr import LAYOUT_VERSION, OCR_VERSION, GLMDigitOCR
from .objective_views import (
    Evidence,
    contextual_digit,
    evidence_views,
    figure_crop,
    figure_targets,
    inspect_digit,
)
from .service import GRADING_RUN_SCHEMA, _sha256_json
from .time_utils import beijing_now_iso
from .vlm import GLM_CHAT_ENDPOINT, VLMClient

POLICY_VERSION = "objective-consensus-v7"


@dataclass(frozen=True)
class Readers:
    primary: VLMClient
    second: VLMClient
    third: VLMClient
    digit_ocr: GLMDigitOCR | None = None
    recheck_empty_page: bool = False

    def __post_init__(self) -> None:
        if len({r.model for r in self.clients}) != 3:
            raise ValueError("客观题试批需要三个不同的读图模型")
        if self.digit_ocr and self.digit_ocr.model in {r.model for r in self.clients}:
            raise ValueError("口算 OCR 不能与整页读图模型重复")

    @property
    def clients(self) -> tuple[VLMClient, ...]:
        return self.primary, self.second, self.third

    @classmethod
    def from_env(cls) -> Readers:
        load_dotenv()
        ocr_key = os.getenv("PGJ_GLM_API_KEY", "").strip()
        if not ocr_key:
            raise ValueError("口算和定位 OCR 需要配置 PGJ_GLM_API_KEY")

        def reader(model: str) -> VLMClient:
            return VLMClient(
                endpoint=GLM_CHAT_ENDPOINT,
                key_env="PGJ_GLM_API_KEY",
                model=model,
            )

        return cls(
            reader("glm-4.6v"),
            reader("glm-5.3-flash"),
            reader("glm-4.6v-flashx"),
            digit_ocr=GLMDigitOCR(ocr_key),
            recheck_empty_page=True,
        )


def _read(
    reader: VLMClient | GLMDigitOCR,
    view: Evidence,
    ids: list[str],
    *,
    thinking: bool = False,
) -> dict:
    """Keep readings even when some entries are malformed. Never log endpoint, keys or tracebacks."""
    meta = {
        "model": reader.model,
        "view": view.kind,
        "field_ids": ids,
        "prompt_version": {"sum": SUM_VERSION, written.KIND: written.VERSION}.get(view.kind, OBJECTIVE_VERSION),
        "image_sha256": hashlib.sha256(view.image).hexdigest(),
        "prompt_sha256": _sha256_json([OBJECTIVE_SYSTEM, view.prompt]),
    }
    if thinking:
        meta["thinking"] = True
    try:
        if isinstance(reader, GLMDigitOCR):
            if view.kind not in ("digits", "layout"):
                raise ValueError("Unsupported OCR view")
            layout = view.kind == "layout"
            meta["prompt_version"] = LAYOUT_VERSION if layout else OCR_VERSION
            meta["prompt_sha256"] = _sha256_json([meta["prompt_version"], ids])
            resp = (
                reader.read_layout(view.image)
                if layout
                else reader.read_digits(view.image, ids)
            )
        else:
            resp = reader.call_json(
                system_prompt=OBJECTIVE_SYSTEM,
                user_text=view.prompt,
                image_bytes=view.image,
                temperature=0.0,
                max_tokens=8192 if thinking else 4096,
                **({"enable_thinking": True} if thinking else {}),
            )
    except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError) as exc:
        return {**meta, "error": type(exc).__name__, "readings": {}}
    readings = {} if view.kind == "layout" else read_fields(resp.parsed_json, ids)
    return {
        **meta,
        "returned_model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
        "readings": readings,
        "output": resp.parsed_json,
    }


def read_written_equations(reader: VLMClient, photo: bytes, key: dict) -> dict:
    """One answer-free pass over the original photo for all supported equation rows."""
    prompt, ids = written.written_prompt(key)
    if not ids:
        raise ValueError("没有可转写的列式")
    call = _read(reader, Evidence(written.KIND, photo, prompt, {}), ids)
    return written.expand_call(call, written.equation_rules(key))


def _winner(values: list[str | None]) -> str | None:
    counts = Counter(v for v in values if v is not None)
    if not counts:
        return None
    candidate, n = counts.most_common(1)[0]
    return candidate if n >= 2 and 2 * n > counts.total() else None


def _decide(
    page: list, table: list, digits: list, detail: list, check: list, context: list
) -> tuple[str | None, str]:
    """Require independent readings of the same literal before looking at any rubric."""
    whole = _winner(page)
    if digits:
        local = _winner(digits)
        if local is not None and local == whole:
            return local, "page_and_digits"
        if local == "" and ("" in page or _winner(detail) == ""):
            return "", "verified_blank"
        if local is not None and local == _winner(detail):
            if local in page and (whole is None or local == page[0]):
                return local, "verified_digits"
            # With competing readouts, require agreement on the position of at least one
            # digit. A completely different glyph could be a neighboring answer.
            aligned = (
                whole
                and len(whole) == len(local)
                and any(a == b for a, b in zip(whole, local))
            )
            if aligned and local in page:
                return local, "verified_digits"
            if aligned and digits.count(local) == 3:
                if not context:
                    return None, "check_context"
                if _winner(context) == local:
                    return local, "verified_context"
        if whole is not None and whole in digits and _winner(detail) == whole:
            return whole, "verified_page"
        return None, "digit_conflict"
    if table:
        row = _winner(table)
        if (
            row
            and row.isdigit()
            and any(v and v.isdigit() and len(v) != len(row) for v in page)
        ):
            return None, "table_conflict"
        if row is not None and row == whole:
            return whole, "page_and_table"
        if row is not None and row == page[0] and table.count(row) == 3:
            return row, "unanimous_table"
        if whole is not None and whole == page[0] and whole in table:
            return whole, "page_with_table_support"
        return None, "table_conflict"
    verified = _winner(check)
    if verified is not None and whole is not None and verified != whole:
        return None, "focused_conflict"
    if (
        verified is not None
        and verified in page
        and (verified == whole or verified == page[0] or whole is None)
    ):
        return verified, "focused_consensus"
    if whole is not None:
        # Losing a digit, especially a leading or trailing zero, can change an answer's
        # meaning. A majority read from the same page cannot settle this on its own.
        if whole.isdigit() and any(
            v and v.isdigit() and len(v) != len(whole) for v in page
        ):
            return None, "page_conflict"
        conflict = any(v not in (None, "", whole) for v in page)
        if not conflict or whole == page[0]:
            return whole, "page_consensus"
    return None, "page_conflict"


_SLOT_UNIT_RE = re.compile(r"[)）]\s*([厘毫千分]?米|[cmdk]?m)(?![a-z])", re.I)
_INT_WITH_UNIT_RE = re.compile(r"^([0-9]+)\s*([a-zA-Z\u4e00-\u9fff]+)$")


def _strip_redundant_slot_unit(votes: dict[str, list], rule: dict, field: dict) -> None:
    """When an integer slot already prints its length unit (e.g. '( )厘米'), normalize
    readings that repeat the exact same unit (e.g. '3cm' or '3厘米') to the bare integer.
    Mismatched or partial units (e.g. '3米', '3厘') are never stripped."""
    if rule["kind"] != "integer":
        return
    label = f"{field.get('prompt_label') or ''} {field.get('display_template') or ''}"
    m = _SLOT_UNIT_RE.search(label)
    if not m:
        return
    expected_spec = resolve_unit_spec(m.group(1), allow_pinyin=False)
    if not expected_spec:
        return
    for readings in votes.values():
        for i, value in enumerate(readings):
            if not isinstance(value, str) or not value:
                continue
            qm = _INT_WITH_UNIT_RE.fullmatch(value.strip())
            if not qm:
                continue
            if resolve_unit_spec(qm.group(2), allow_pinyin=False) == expected_spec:
                readings[i] = qm.group(1)


def _equivalent_spellings(votes: dict[str, list], rule: dict) -> None:
    """Use the existing pinyin convention only when another reader actually saw those characters."""
    if rule["kind"] != "choice":
        return
    literals = {v for group in votes.values() for v in group if v}
    words = [w for w in literals if re.fullmatch(r"[\u4e00-\u9fff]+", w)]
    for readings in votes.values():
        for i, value in enumerate(readings):
            if value and value not in words:
                matches = [w for w in words if matches_with_pinyin(value, w)]
                if len(matches) == 1:
                    readings[i] = matches[0]


def _check_view(photo: bytes, key: dict, targets: list[str]) -> Evidence:
    lines = []
    for n, question in enumerate(key["questions"], 1):
        for f in question["fields"]:
            if f["field_id"] not in targets:
                continue
            lines.append(
                f"{f['field_id']}，第{n}大题，{question.get('title', '')} "
                f"{f.get('prompt_label', '')} {f.get('display_template', '')}"
            )
    prompt = (
        "本次只核对下列位置的真实笔迹。逐笔抄录，不推理。只写对应空的部分，不抄答句或题目。"
        "编号或门牌号保留所有数字、前导零和连字符。数一数写了几位。选项只抄所选序号。"
        "若方向空里实际写了字母，也必须抄字母。拼音要按原样保留。多处擦改无法确定时写 unclear。\n"
        + "\n".join(lines)
    )
    return Evidence("check", photo, prompt, {fid: [] for fid in targets})


def _confirms_option(text: str, number: str) -> bool:
    marks = re.findall("[①-⑳]", text)
    return (
        len(marks) == 1
        and unicodedata.normalize("NFKC", marks[0]) == number
        and not re.search(r"不|非|错|排除|没有|否|未|[0-9０-９]", text)
    )


def _grade_fields(
    key: dict, calls: list[dict], views: list[Evidence], *, final: bool = True
) -> dict:
    records = written.grade_rows(key, calls) if final else {}
    # Reconciliation of single-slot responses must not mix in evidence for
    # whole equations or mistake the first box for an entire linked rule.
    key = _ordinary_key(key)
    metadata = {f["field_id"]: (q, f) for q in key["questions"] for f in q["fields"]}
    evidence = observations(key, calls, final=final)
    # Collect all requested evidence before reconsidering an unresolved reading.
    # This keeps a provisional majority from suppressing detail and focused checks.
    recovered = recover_readings(key, evidence) if final else {}
    for rule in key["rules"]:
        if rule["kind"] == "skip":
            continue
        fid = rule["field_ids"][0]
        _, field = metadata[fid]
        votes: dict[str, list] = {
            v: [] for v in ("page", "table", "digits", "detail", "check", "context")
        }
        rows = evidence[fid]
        for row in rows:
            if row.view in votes:
                votes[row.view].append(row.value)
        _equivalent_spellings(votes, rule)
        _strip_redundant_slot_unit(votes, rule, field)
        if rule.get("length_terms"):
            sum_votes = [r.value for r in rows if r.view == "sum"]
            value = _winner(sum_votes)
            if len(sum_votes) != 3 or any(v is not None and v != value for v in sum_votes):
                value = None
            method = "sum_consensus" if value is not None else "equation_conflict"
            if value is None and sum_votes.count("") >= 2:
                method = "possible_blank"
        elif rule.get("fixed_equation"):
            value = _winner(votes["page"])
            # Do not vote on individual parts of an equation. Only a proven shift
            # of unchanged complete rows can be reconciled below.
            if any(v is not None and v != value for v in votes["page"]):
                value = None
            method = "equation_consensus" if value is not None else "equation_conflict"
        else:
            value, method = _decide(**votes)
        if (
            value is None
            and rule["kind"] == "choice"
            and rule.get("accepted")
            and all(re.fullmatch("[①-⑳]", str(a)) for a in rule["accepted"])
        ):
            # A full sentence can accompany an ordinal. Only use its token after two
            # independent, answer-free checks saw that same isolated option.
            number = _winner(votes["check"])
            originals = [r.raw["literal"] for r in rows if r.raw and r.view == "page"]
            if (
                number
                and len(originals) >= 2
                and all(_confirms_option(text, number) for text in originals)
            ):
                value, method = number, "verified_option"
        if rule["kind"] == "choice":
            symbols = set(votes["page"] + votes["check"])
            if {"√", "×"} <= symbols:
                value, method = None, "mark_conflict"
            elif (
                method == "page_consensus"
                and any(re.fullmatch("[A-Za-z]", t or "") for t in symbols)
                and any(re.fullmatch(r"[\u4e00-\u9fff]+", t or "") for t in symbols)
            ):
                value, method = None, "letter_conflict"
        if any(r.raw and r.raw.get("correction") for r in rows):
            value, method = None, "correction"
        if fid in recovered and (
            value is None or recovered[fid][1] == "grouped_identifier"
        ):
            value, method = recovered[fid]
        if len({(r.model, r.view) for r in rows}) != len(rows):
            value, method = None, "duplicate_reader"
        if (rule["kind"] == "integer"
                and re.search(r"(?:边|底|腰|高)长", field.get("prompt_label") or "")
                and len({v for v in votes["page"] if v is not None}) > 1
                and method in ("page_consensus", "page_alignment")):
            value, method = None, "dimension_conflict"
        if final:
            value, method = guard_conflicts(rule, field, rows, value, method)
        reading = {
            "status": "unclear"
            if value is None
            else ("blank" if value == "" else "written"),
            "literal": value or "",
        }
        selected = next(
            (r.call for r in rows if r.value == value and value is not None), None
        )
        if method == "grouped_identifier":
            selected = rows[0].call
        basis = calls[selected] if selected is not None else {}
        # Apply exactly the approved integer/range/choice rule, after visual reconciliation.
        judgment = (grade_length(rule, value) if rule.get("length_terms")
                    else grade_deterministic({"rules": [rule]}, {fid: reading})[0][fid])
        verdict = judgment.verdict
        reason = judgment.reason
        if value is None:
            reason = method
        elif value == "" and verdict == "uncertain":
            reason = "required_blank"
        elif verdict == "incorrect":
            measured = re.search(r"实测|测量|实际量", field.get("prompt_label") or "")
            if rule.get("length_terms") and sum_votes.count(value) != 3:
                verdict, reason = "uncertain", "equation_conflict"
            elif measured:
                verdict, reason = "uncertain", "measurement_policy"
            elif votes["table"] and any(
                v not in (None, value) for v in votes["page"] + votes["table"]
            ):
                verdict, reason = "uncertain", "table_conflict"
            elif (
                method in ("page_consensus", "page_alignment")
                and votes["page"].count(value) < 3
            ) or (
                len(value) >= 4
                and value.isdigit()
                and method != "grouped_identifier"
                and any(v not in (None, value) for v in votes["page"])
            ):
                verdict, reason = "uncertain", "wrong_needs_confirmation"
        records[fid] = {
            "field_id": fid,
            "rule_id": rule["rule_id"],
            "kind": judgment.kind,
            **reading,
            "canonical_value": judgment.canonical_value,
            "verdict": verdict,
            "reason": reason,
            "source": "objective",
            "method": method,
            "review_required": verdict == "uncertain",
            "required_blank": reason == "required_blank",
            "model": basis.get("model"),
            "input_sha256": basis.get("input_sha256"),
            "knowledge_ids": rule.get("knowledge_ids", []),
            "competency_ids": rule.get("competency_ids", []),
            "error_category": None,
            "readings": [{"call": r.call, **r.raw} for r in rows if r.raw],
        }
        for view in views:
            if fid in view.boxes:
                records[fid]["evidence_box"] = view.boxes[fid]
                records[fid]["evidence_kind"] = view.kind
    if final:
        for fid in figure_targets(key, records):
            rec = records[fid]
            local = [r.value for r in evidence[fid] if r.view == "figure"]
            if len(local) == 2 and all(t == rec["literal"] for t in local):
                rec["method"] = "page_and_figure"
            else:
                rec.update(
                    verdict="uncertain",
                    reason="figure_unconfirmed",
                    review_required=True,
                )
    return records


def _ordinary_key(key: dict) -> dict:
    return {**key, "rules": [{**r, "kind": "skip"} if r["kind"] == written.KIND else r
                             for r in key["rules"]]}


def _validate_written_calls(key: dict, calls: list[dict], frozen: dict) -> None:
    rules = written.equation_rules(key)
    reads = [c for c in calls if c["view"] == written.KIND]
    if not rules and not reads:
        return
    fields = [fid for r in rules for fid in r["field_ids"]]
    prompt, row_ids = written.written_prompt(key)
    digest = _sha256_json([OBJECTIVE_SYSTEM, prompt])
    if (not fields or len(reads) != 3 or [c["model"] for c in reads] != frozen.get("model")
            or any(set(fields).intersection(c["field_ids"]) for c in calls if c["view"] != written.KIND)):
        raise ValueError("列式读数缺失或来源不符")
    for call in reads:
        if (call.get("prompt_version") != written.VERSION or call.get("prompt_sha256") != digest
                or call.get("image_sha256") != frozen["photo_sha256"] or call["field_ids"] != fields
                or call.get("superseded")):
            raise ValueError("列式题位、提示词或图片不符")
        raw = {} if "error" in call else read_fields(call["output"], row_ids)
        rebuilt = written.expand_call({"readings": raw}, rules)
        if raw != call.get("row_readings") or rebuilt["readings"] != call.get("readings"):
            raise ValueError("列式证据与原响应不一致")


def supplement_written_equations(run: dict, answer_key: dict, calls: list[dict]) -> dict:
    """Append only omitted equations to a frozen run, without changing earlier decisions."""
    frozen = run["frozen_inputs"]
    key = objective_key(answer_key)
    fields = [fid for r in written.equation_rules(key) for fid in r["field_ids"]]
    expected = {f["field_id"] for q in answer_key["questions"] for f in q["fields"]}
    omitted = run.get("excluded_fields") or []
    if (run.get("scope") != "objective" or frozen.get("answer_key_sha256") != _sha256_json(answer_key)
            or not frozen.get("photo_sha256") or not fields
            or not set(fields).issubset(omitted) or len(set(omitted)) != len(omitted)
            or set(omitted).intersection(run["records"])
            or (set(omitted) | set(run["records"])) != expected or len(calls) != 3
            or any(c.get("view") != written.KIND for c in calls)):
        raise ValueError("只能补入同一已审答案表中尚未批改的列式")
    previous = run["calls"]["objective"]
    combined = [*previous, *calls]
    _validate_written_calls(key, combined, frozen)
    additions = written.grade_rows(key, combined)
    if set(additions) != set(fields):
        raise ValueError("列式补批范围不完整")
    totals = run["totals"].copy()
    for name in ("estimated_cost_cny", "latency_ms"):
        totals[name] = round(totals[name] + sum(c.get("usage", {}).get(name, 0) for c in calls), 8)
    totals["failed_calls"] += sum("error" in c for c in calls)
    supplement = {
        "created_at": beijing_now_iso(), "policy_version": POLICY_VERSION,
        "prompt_version": written.VERSION, "field_ids": fields,
        "call_indices": list(range(len(previous), len(combined))), "previous_digest": _sha256_json(run),
    }
    updated = {
        **run, "records": {**run["records"], **additions},
        "excluded_fields": [fid for fid in run["excluded_fields"] if fid not in additions],
        "calls": {**run["calls"], "objective": combined}, "totals": totals,
        "supplements": [*run.get("supplements", []), supplement],
    }
    replay_objective_records(updated, answer_key)
    return updated


_AUDIT_REASONS = {"photo_blank", "photo_symbol", "photo_unit", "photo_digits", "photo_equation"}


def request_photo_review(run: dict, reasons: dict[str, str]) -> dict:
    """Preserve the original machine records. An audit can defer a grade, never decide it."""
    audit = dict(run.get("photo_review") or {})
    for fid, reason in reasons.items():
        if fid in audit or fid not in run["records"] or reason not in _AUDIT_REASONS:
            raise ValueError("原图复核请求无效")
        audit[fid] = {"original": run["records"][fid], "reason": reason}
    return {**run, "photo_review": audit, "records": _defer_for_review(run["records"], audit)}


def _defer_for_review(records: dict, audit: dict) -> dict:
    records = records.copy()
    for fid, item in audit.items():
        if fid not in records or item.get("reason") not in _AUDIT_REASONS:
            raise ValueError("原图复核题位或原因无效")
        records[fid] = {**records[fid], "verdict": "uncertain", "reason": item["reason"],
                        "review_required": True}
    return records


def replay_objective_records(run: dict, answer_key: dict) -> dict:
    """Reconcile a saved objective run in memory, without images, model calls or overrides."""
    frozen = run.get("frozen_inputs", {})
    if (
        run.get("scope") != "objective"
        or frozen.get("answer_key_sha256") != _sha256_json(answer_key)
        or not frozen.get("photo_sha256")
    ):
        raise ValueError("需要同一份客观题试批记录和当次答案表")
    key = objective_key(answer_key)
    # Old captures have no readings for newly supported solution areas.
    excluded = set(run.get("excluded_fields") or [])
    for rule in key["rules"]:
        if (rule.get("length_terms") or rule["kind"] == written.KIND) and set(rule["field_ids"]) <= excluded:
            rule["kind"] = "skip"
    ids = set(objective_ids(key))
    calls = run["calls"]["objective"]
    drawing = replay_drawing_reviews(run, answer_key)
    if ids.intersection(drawing) or set(run["records"]) != ids | set(drawing) or any(
        not ids.issuperset(c["field_ids"])
        or (
            c["view"] in ("page", "equation", "sum", "check", "layout", written.KIND)
            and c["image_sha256"] != frozen["photo_sha256"]
        )
        for c in calls
    ):
        raise ValueError("试批记录中的作答位或原图摘要不匹配")
    _validate_written_calls(key, calls, frozen)
    records = _grade_fields(key, calls, [])
    for fid, rec in records.items():
        for attr in ("evidence_kind", "evidence_box"):
            if attr in run["records"][fid]:
                rec[attr] = run["records"][fid][attr]
    return _defer_for_review({**records, **drawing}, run.get("photo_review") or {})


def grade_objective_submission(
    readers: Readers,
    *,
    submission_id: str,
    image_path: Path,
    answer_key: dict[str, Any],
    blank_photo: bytes | None = None,
) -> dict[str, Any]:
    key = objective_key(answer_key)
    ordinary = _ordinary_key(key)
    written_rules = written.equation_rules(key)
    equation_text, equations = equation_prompt(key)
    sum_text, sums = sum_prompt(key)
    all_ids = objective_ids(key)
    ids = [fid for fid in objective_ids(ordinary) if fid not in equations and fid not in sums]
    photo = image_path.read_bytes()
    excluded = [
        f["field_id"]
        for q in key["questions"]
        for f in q["fields"]
        if f["field_id"] not in all_ids
    ]
    calls: list[dict] = []
    views = []
    if all_ids:
        page = Evidence("page", photo, page_prompt(key), {})
        views = evidence_views(photo, ordinary) if ids else []
        with ThreadPoolExecutor(max_workers=3) as pool:

            def collect(clients: tuple, view: Evidence) -> None:
                fields = ids if view.kind == "page" else list(view.boxes)
                jobs = [pool.submit(_read, client, view, fields) for client in clients]
                result = [job.result() for job in jobs]
                calls.extend(result)
                # A completed page with no usable field can be re-read with reasoning.
                # Retain the first response for audit and billing, never for a second vote.
                if view.kind == "page" and readers.recheck_empty_page:
                    prior = result[-1]
                    readings = prior["readings"]
                    if (
                        "error" not in prior
                        and readings
                        and all(
                            r["status"] == "unclear" and not r.get("correction")
                            for r in readings.values()
                        )
                    ):
                        prior["superseded"] = True
                        calls.append(_read(readers.third, view, fields, thinking=True))

            if written_rules:
                futures = [pool.submit(read_written_equations, reader, photo, key) for reader in readers.clients]
                calls.extend(future.result() for future in futures)
            if sums:
                collect(readers.clients, Evidence("sum", photo, sum_text, {fid: [] for fid in sums}))
            if equations:
                collect(
                    readers.clients,
                    Evidence(
                        "equation", photo, equation_text, {fid: [] for fid in equations}
                    ),
                )
            if ids:
                collect(readers.clients, page)
            for view in views:
                if view.kind == "table":
                    collect(readers.clients, view)
                elif view.kind == "digits":
                    collect(
                        (
                            readers.primary,
                            readers.second,
                            readers.digit_ocr or readers.third,
                        ),
                        view,
                    )
                    preliminary = _grade_fields(key, calls, views, final=False)
                    for fid in view.boxes:
                        if preliminary[fid]["method"] == "digit_conflict" and any(
                            r["status"] != "unclear"
                            for r in preliminary[fid]["readings"]
                        ):
                            collect(
                                (readers.primary, readers.second),
                                inspect_digit(photo, view, fid),
                            )
                    detailed = _grade_fields(key, calls, views, final=False)
                    for fid in view.boxes:
                        if detailed[fid]["method"] == "check_context":
                            collect(
                                (readers.primary, readers.second),
                                contextual_digit(photo, view, fid),
                            )
            preliminary = _grade_fields(key, calls, views, final=False)
            labels = {
                f["field_id"]
                for q in key["questions"]
                for f in q["fields"]
                if f.get("prompt_label")
            }
            targets = [
                fid
                for fid, rec in preliminary.items()
                if fid in labels
                and rec["reason"] in ("page_conflict", "wrong_needs_confirmation")
                and any(r["status"] == "written" for r in rec["readings"])
            ]
            if targets:
                collect(
                    (readers.primary, readers.second), _check_view(photo, key, targets)
                )
            figures = figure_targets(key, preliminary)
            if readers.digit_ocr and any(figures.values()):
                # One location request per page. A missing or ambiguous match stays
                # in review. Never retry and never submit the key or the prior answer.
                layout = _read(
                    readers.digit_ocr, Evidence("layout", photo, "", {}), list(figures)
                )
                calls.append(layout)
                for fid, number in figures.items():
                    crop = figure_crop(photo, layout.get("output", {}), number)
                    if crop:
                        image, box = crop
                        prompt = _check_view(image, key, [fid]).prompt
                        view = Evidence("figure", image, prompt, {fid: box})
                        views.append(view)
                        collect((readers.primary, readers.second), view)

    records = _grade_fields(key, calls, views)
    run = {
        "schema": GRADING_RUN_SCHEMA,
        "scope": "objective",
        "excluded_fields": excluded,
        "display_questions": display_questions(answer_key),
        "submission_id": submission_id,
        "page": key["page"],
        "workbook_id": key.get("workbook_id", ""),
        "created_at": beijing_now_iso(),
        "frozen_inputs": {
            "photo_sha256": hashlib.sha256(photo).hexdigest(),
            "answer_key_sha256": _sha256_json(answer_key),
            "model": [r.model for r in readers.clients],
            "prompt_versions": {"objective": OBJECTIVE_VERSION, **({"sum": SUM_VERSION} if sums else {}),
                                **({written.KIND: written.VERSION} if written_rules else {})},
            **(
                {"digit_ocr": [readers.digit_ocr.model, OCR_VERSION]}
                if readers.digit_ocr
                else {}
            ),
            **({"recheck_empty_page": True} if readers.recheck_empty_page else {}),
            "policy_version": POLICY_VERSION,
        },
        "calls": {"objective": calls},
        "totals": {
            "estimated_cost_cny": round(
                sum(c.get("usage", {}).get("estimated_cost_cny", 0) for c in calls), 8
            ),
            "latency_ms": sum(c.get("usage", {}).get("latency_ms", 0) for c in calls),
            "failed_calls": sum("error" in c for c in calls),
        },
        "records": records,
    }
    add_drawing_reviews(run, photo, answer_key, blank_photo=blank_photo)
    return run

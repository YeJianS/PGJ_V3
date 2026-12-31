"""Evidence-based grading with optional independent text review and no request retries."""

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

from . import independent_review as review
from . import structured_answers as structured
from . import written_equations as written
from .answer_scope import (
    annotate_scope,
    disputed_estimate,
    estimate_number,
    estimate_unit,
    not_required_fields,
    uses_written_view,
)
from .canonical import UnitSpec, matches_with_pinyin, resolve_unit_spec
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
from .objective_consensus import Observation, observations, recover_readings
from .objective_ocr import LAYOUT_VERSION, OCR_VERSION, GLMDigitOCR
from .objective_views import (
    Evidence,
    contextual_digit,
    evidence_views,
    figure_crop,
    figure_targets,
    inspect_digit,
    table_fields,
    unsafe_digit_fields,
)
from .service import GRADING_RUN_SCHEMA, _sha256_json
from .time_utils import beijing_now_iso
from .vlm import GLM_CHAT_ENDPOINT, VLMClient

POLICY_VERSION = "objective-consensus-v13"


@dataclass(frozen=True)
class Readers:
    primary: VLMClient
    second: VLMClient
    third: VLMClient
    digit_ocr: GLMDigitOCR | None = None
    recheck_empty_page: bool = False
    independent_review: bool = False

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
            independent_review=True,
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
    except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError, KeyError, IndexError, TypeError) as exc:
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
    """One answer-free pass for all equation rows and other structured responses."""
    prompt, ids = structured.prompt(key)
    if not ids:
        raise ValueError("没有可转写的列式")
    call = _read(reader, Evidence(written.KIND, photo, prompt, {}), ids)
    if structured.version(key) in structured.VERSIONS and "error" not in call:
        expected = hashlib.sha256((reader.model + OBJECTIVE_SYSTEM + prompt).encode())
        expected.update(photo)
        if call["input_sha256"] != expected.hexdigest() or call["returned_model"] != reader.model:
            call = {**call, "error": "EvidenceMismatch", "readings": {}}
    return structured.expand_call({**call, "prompt_version": structured.version(key)}, key)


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


def _merge_estimate_spellings(votes: dict[str, list], rows: list[Observation], unit: UnitSpec) -> bool:
    """Merge equivalent votes without inventing a spelling or erasing competing units."""
    written = [r for r in rows if r.view in votes and r.value and r.raw]
    if all(r.value.isdecimal() for r in written):
        return True
    # Check raw handwriting too. NFKC alone would turn e.g. ⑤cm into 5cm.
    numbers = {estimate_number(r.raw["literal"], unit) for r in written}
    if len(numbers) != 1:
        return False
    representative = Counter(r.value for r in written).most_common(1)[0][0]
    if estimate_number(representative, unit) not in numbers:
        return False
    for view, group in votes.items():
        votes[view] = [representative if v else v for v in group]
    return True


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
    option = ("勾选框只抄框内手写标记，未写记 blank。填序号的题只抄所选序号。"
              if any(r.get("checkbox_stem") for r in key["rules"]) else "选项只抄所选序号。")
    prompt = (
        "本次只核对下列位置的真实笔迹。逐笔抄录，不推理。只写对应空的部分，不抄答句或题目。"
        f"编号或门牌号保留所有数字、前导零和连字符。数一数写了几位。{option}"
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
    key: dict, calls: list[dict], views: list[Evidence], *, final: bool = True,
    check_estimates: bool = True, optional_estimate_units: bool = True,
) -> dict:
    records = {}
    original = key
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
        unit = (estimate_unit(rule, field)
                if optional_estimate_units and key.get("status") == "teacher_approved" else None)
        estimate_conflict = unit and not _merge_estimate_spellings(votes, rows, unit)
        if not unit:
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
        if estimate_conflict and method != "correction":
            value, method = None, "estimate_conflict"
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
        number = estimate_number(value, unit) if unit and value else value
        scoring = {**reading, "literal": number} if number != value else reading
        judgment = (grade_length(rule, value) if rule.get("length_terms")
                    else grade_deterministic({"rules": [rule]}, {fid: scoring})[0][fid])
        verdict = judgment.verdict
        reason = judgment.reason
        if value is None:
            reason = method
        elif value == "" and verdict == "uncertain":
            reason = "required_blank"
        elif verdict == "incorrect":
            label = field.get("prompt_label") or ""
            measured = re.search(r"实测|测量|实际量", label) or (
                check_estimates and disputed_estimate(rule, field, number)
            )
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
        records.update(structured.grade(original, calls, records))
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
    return {**key, "rules": [{**r, "kind": "skip"} if uses_written_view(r) else r
                             for r in key["rules"]]}


def _validate_written_calls(key: dict, calls: list[dict], frozen: dict) -> None:
    rules = structured.rules(key)
    reads = [c for c in calls if c["view"] == written.KIND]
    if not rules and not reads:
        return
    fields = [fid for r in rules for fid in r["field_ids"]]
    if (not fields or len(reads) != 3 or [c["model"] for c in reads] != frozen.get("model")
            or any(set(fields).intersection(c["field_ids"]) for c in calls if c["view"] != written.KIND)):
        raise ValueError("列式读数缺失或来源不符")
    # A complete earlier batch can be replayed, never mixed with newer hints.
    version = structured.version(key)
    legacy = version == structured.ROW_VERSION and reads[0].get("prompt_version") == structured.VERSION
    if legacy:
        version = structured.VERSION
    if frozen.get("prompt_versions", {}).get(written.KIND, version) != version:
        raise ValueError("列式提示词版本与原始记录不符")
    prompt, row_ids = structured.prompt(key, legacy=legacy)
    digest = _sha256_json([OBJECTIVE_SYSTEM, prompt])
    for call in reads:
        if (call.get("prompt_version") != version or call.get("prompt_sha256") != digest
                or call.get("image_sha256") != frozen["photo_sha256"] or call["field_ids"] != fields
                or call.get("superseded")):
            raise ValueError("列式题位、提示词或图片不符")
        raw = {} if "error" in call else read_fields(call["output"], row_ids)
        rebuilt = structured.expand_call({"readings": raw}, key)
        if raw != call.get("row_readings") or rebuilt["readings"] != call.get("readings"):
            raise ValueError("列式证据与原响应不一致")


def _policy_number(frozen: dict) -> int:
    policy = re.fullmatch(r"objective-consensus-v([0-9]+)", frozen.get("policy_version") or "")
    return int(policy[1]) if policy else 8


def supplement_written_equations(run: dict, answer_key: dict, calls: list[dict]) -> dict:
    """Append only omitted structured responses, without changing earlier decisions."""
    frozen = run["frozen_inputs"]
    key = objective_key(answer_key, checkbox_scope=_policy_number(frozen) >= 13 or "checkbox_correction" in run)
    fields = structured.field_ids(key)
    expected = {f["field_id"] for q in answer_key["questions"] for f in q["fields"]}
    omitted = run.get("excluded_fields") or []
    ignored = run.get("not_required_fields") or []
    verified = set(not_required_fields(key))
    if (run.get("scope") != "objective" or frozen.get("answer_key_sha256") != _sha256_json(answer_key)
            or not frozen.get("photo_sha256") or not fields
            or not set(fields).issubset(omitted) or len(set(omitted)) != len(omitted)
            or len(set(ignored)) != len(ignored) or not set(ignored) <= verified
            or set(ignored).intersection(run["records"]) or set(ignored).intersection(omitted)
            or set(omitted).intersection(run["records"])
            or (set(omitted) | set(run["records"]) | set(ignored)) != expected or len(calls) != 3
            or any(c.get("view") != written.KIND for c in calls)):
        raise ValueError("只能补入同一已审答案表中尚未批改的列式")
    previous = run["calls"]["objective"]
    combined = [*previous, *calls]
    _validate_written_calls(key, combined, frozen)
    additions = structured.grade(key, combined, run["records"])
    if set(additions) != set(fields):
        raise ValueError("列式补批范围不完整")
    totals = run["totals"].copy()
    for name in ("estimated_cost_cny", "latency_ms"):
        totals[name] = round(totals[name] + sum(c.get("usage", {}).get(name, 0) for c in calls), 8)
    totals["failed_calls"] += sum("error" in c for c in calls)
    supplement = {
        "created_at": beijing_now_iso(), "policy_version": POLICY_VERSION,
        "prompt_version": calls[0]["prompt_version"], "field_ids": fields,
        "call_indices": list(range(len(previous), len(combined))), "previous_digest": _sha256_json(run),
    }
    updated = {
        **run, "records": _defer_for_review({**run["records"], **additions}, run.get("photo_review") or {}),
        "excluded_fields": [fid for fid in run["excluded_fields"] if fid not in additions],
        "calls": {**run["calls"], "objective": combined}, "totals": totals,
        "supplements": [*run.get("supplements", []), supplement],
    }
    updated = annotate_scope(updated, key)
    if structured.version(key) in structured.VERSIONS:
        updated["frozen_inputs"] = {**frozen, "structured_evidence_sha256": _sha256_json(updated["calls"])}
    if unpriced := sum(not c.get("usage", {}).get("total_tokens") for c in calls):
        totals["unpriced_calls"] = totals.get("unpriced_calls", 0) + unpriced
    replayed = replay_objective_records(updated, answer_key)
    if any(replayed[f] != updated["records"][f] for f in additions):
        raise ValueError("新增判定与冻结证据回放不符")
    from .response_units import freeze_units

    return freeze_units(updated, answer_key)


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
    for fid, record in records.items():
        if fid not in audit and audit.keys() & set(record.get("linked_fields", [])):
            records[fid] = {**record, "verdict": "uncertain", "reason": "relation_incomplete",
                            "review_required": True}
    return records


def _replay_digit_calls(key: dict, calls: list[dict], records: dict) -> tuple[list[dict], set[str]]:
    """A detail or context enlargement inherits the original grid's location."""
    grids = [c for c in calls if c["view"] == "digits"]
    stored = {fid for fid, rec in records.items() if rec.get("evidence_kind") == "digits"}
    # The grid readers share one image; its tile order is the question's field
    # order, not the (potentially re-sorted) order of the records dictionary.
    ordered = [f["field_id"] for q in key["questions"] for f in q["fields"] if f["field_id"] in stored]
    if (bool(grids) != bool(stored) or len(ordered) != len(stored)
            or any(c["field_ids"] != ordered or c.get("image_sha256") != grids[0].get("image_sha256") for c in grids)
            or any(len(c["field_ids"]) != 1 or c["field_ids"][0] not in stored
                   for c in calls if c["view"] in ("detail", "context"))):
        raise ValueError("口算复读的作答位与原始拼图不符")
    if not stored or not unsafe_digit_fields(key["questions"], records):
        return calls, set()
    # Leave the frozen responses and billing intact. Keep their indices stable
    # for unrelated evidence; none of the views derived from this grid can vote.
    return [
        {**c, "superseded": True} if c["view"] in ("digits", "detail", "context") else c
        for c in calls
    ], stored


def correct_checkbox_scope(run: dict, answer_key: dict) -> dict:
    """Retire redundant prompts from a verified legacy run, preserving all calls and decisions."""
    if _policy_number(run["frozen_inputs"]) >= 13 or "checkbox_correction" in run:
        raise ValueError("已使用新版勾选题范围")
    if run.get("not_required_fields", []) != not_required_fields(objective_key(answer_key, checkbox_scope=False)):
        raise ValueError("原始免答范围不符")
    key = objective_key(answer_key)
    retired = {r["field_ids"][0] for r in key["rules"] if r.get("checkbox_stem")}
    records = run["records"]
    if (not retired or not retired <= records.keys() or retired.intersection(run.get("photo_review", {}))
            or set(records).intersection(run.get("excluded_fields", []))
            or any(retired.intersection(g["field_ids"]) for g in run.get("answer_units", []))
            or any(retired.intersection(r.get("linked_fields", [])) for r in records.values())
            or replay_objective_records(run, answer_key) != records):
        raise ValueError("勾选题原判、审核或范围不符")
    updated = {
        **run,
        "records": {fid: rec for fid, rec in records.items() if fid not in retired},
        "not_required_fields": not_required_fields(key),
        "checkbox_correction": {
            "previous_digest": _sha256_json(run),
            "removed_records": {fid: rec for fid, rec in records.items() if fid in retired},
        },
    }
    if replay_objective_records(updated, answer_key) != updated["records"]:
        raise ValueError("勾选题修正改变了其他判定")
    return updated


def replay_objective_records(run: dict, answer_key: dict) -> dict:
    """Reconcile a saved objective run in memory, without images, model calls or overrides."""
    frozen = run.get("frozen_inputs", {})
    if (
        run.get("scope") != "objective"
        or frozen.get("answer_key_sha256") != _sha256_json(answer_key)
        or not frozen.get("photo_sha256")
    ):
        raise ValueError("需要同一份客观题试批记录和当次答案表")
    version_number = _policy_number(frozen)
    # Legacy requests included the stem. Replay all of their original evidence
    # before applying a separately recorded, strictly scoped correction.
    key = objective_key(answer_key, checkbox_scope=version_number >= 13)
    retired = {}
    if "checkbox_correction" in run or version_number >= 13:
        active = key if version_number >= 13 else objective_key(answer_key)
        stems = {r["field_ids"][0] for r in active["rules"] if r.get("checkbox_stem")}
        ignored = not_required_fields(active)
        omitted = set(run.get("excluded_fields", []))
        if (run.get("not_required_fields", []) != ignored or omitted.intersection(run["records"])
                or set(ignored).intersection(run["records"]) or omitted.intersection(ignored)):
            raise ValueError("无需作答的范围与答案表不符")
        if "checkbox_correction" in run:
            correction = run["checkbox_correction"]
            if (not isinstance(correction, dict) or not isinstance(correction.get("removed_records"), dict)
                    or not re.fullmatch("[a-f0-9]{64}", str(correction.get("previous_digest", "")))):
                raise ValueError("勾选题修正记录不完整")
            retired = correction["removed_records"]
            if (version_number >= 13 or not stems or set(retired) != stems
                    or any(not isinstance(rec, dict) or "evidence_box" in rec or "evidence_kind" in rec
                           for rec in retired.values())):
                raise ValueError("勾选题修正范围不符")
    original = {**run["records"], **retired}
    # Old captures have no readings for newly supported solution areas.
    excluded = set(run.get("excluded_fields") or [])
    for rule in key["rules"]:
        if (rule.get("length_terms") or uses_written_view(rule)) and set(rule["field_ids"]) <= excluded:
            rule["kind"] = "skip"
    ids = set(objective_ids(key))
    calls = run["calls"]["objective"]
    drawing = replay_drawing_reviews(run, answer_key)
    if ids.intersection(drawing) or set(original) != ids | set(drawing) or any(
        not ids.issuperset(c["field_ids"])
        or (
            c["view"] in ("page", "equation", "sum", "check", "layout", written.KIND)
            and c["image_sha256"] != frozen["photo_sha256"]
        )
        for c in calls
    ):
        raise ValueError("试批记录中的作答位或原图摘要不匹配")
    _validate_written_calls(key, calls, frozen)
    evidence_digest = frozen.get("structured_evidence_sha256")
    indices = [i for i, c in enumerate(calls) if c["view"] == written.KIND]
    prompt_version = calls[indices[0]]["prompt_version"] if indices else None
    typed = (frozen.get("prompt_versions", {}).get(written.KIND) in structured.VERSIONS
             or prompt_version in structured.VERSIONS)
    for batch in run.get("supplements", []):
        # A previous batch can cover a different view (e.g. measured lengths).
        if batch.get("prompt_version") in structured.VERSIONS or (
            typed and set(indices).intersection(batch.get("call_indices", []))
        ):
            if (batch.get("call_indices") != indices or batch.get("field_ids") != structured.field_ids(key)
                    or not indices or prompt_version != batch.get("prompt_version")):
                raise ValueError("补批题位、调用或提示词版本不符")
    if (evidence_digest or typed) and evidence_digest != _sha256_json(run["calls"]):
        raise ValueError("结构化转写或独立复核记录与冻结证据不符")
    # v8 added the estimate/range conflict guard. Optional estimate units start at v9.
    # When explicitly replaying old evidence under v10, enforce the same
    # ownership check as acquisition. Keep the raw calls, hashes and indices
    # intact, including references to later independent checks.
    ignore_table = False
    if version_number >= 10 and any(c["view"] == "table" for c in calls):
        fields = {f["field_id"] for f in table_fields(_ordinary_key(key))}
        if not fields:
            ignore_table = True
            calls = [{**c, "superseded": True} if c["view"] == "table" else c for c in calls]
        elif any(set(c["field_ids"]) != fields for c in calls if c["view"] == "table"):
            raise ValueError("表格复读的作答位与题目不符")
    ignored_digits = set()
    if version_number >= 12:
        calls, ignored_digits = _replay_digit_calls(key, calls, original)
    records = _grade_fields(key, calls, [], check_estimates=version_number >= 8,
                            optional_estimate_units=version_number >= 9)
    version = frozen.get("prompt_versions", {}).get("text_review")
    if version is not None or "text_review" in run["calls"]:
        if version != review.VERSION or not isinstance(run["calls"].get("text_review"), list):
            raise ValueError("独立复核版本不符")
        records = review.reconcile(review.pending(key, records), records,
                                   run["calls"]["text_review"], frozen["model"][:2])
    for fid, rec in records.items():
        if fid in ignored_digits or (ignore_table and original[fid].get("evidence_kind") == "table"):
            continue
        for attr in ("evidence_kind", "evidence_box"):
            if attr in original[fid]:
                rec[attr] = original[fid][attr]
    for fid, previous in retired.items():
        if records.pop(fid) != previous:
            raise ValueError("勾选题修正前的记录与原始回执不符")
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
    written_rules = structured.rules(key)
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
    pending = review.pending(key, records) if readers.independent_review else []
    text_calls = review.collect(readers.clients[:2], pending)
    if text_calls:
        records = review.reconcile(pending, records, text_calls, [r.model for r in readers.clients[:2]])
    all_calls = [*calls, *text_calls]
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
                                **({written.KIND: structured.version(key)} if written_rules else {}),
                                **({"text_review": review.VERSION} if text_calls else {})},
            **(
                {"digit_ocr": [readers.digit_ocr.model, OCR_VERSION]}
                if readers.digit_ocr
                else {}
            ),
            **({"recheck_empty_page": True} if readers.recheck_empty_page else {}),
            "policy_version": POLICY_VERSION,
        },
        "calls": {"objective": calls, **({"text_review": text_calls} if text_calls else {})},
        "totals": {
            "estimated_cost_cny": round(
                sum(c.get("usage", {}).get("estimated_cost_cny", 0) for c in all_calls), 8
            ),
            "latency_ms": sum(c.get("usage", {}).get("latency_ms", 0) for c in all_calls),
            "failed_calls": sum("error" in c for c in all_calls),
        },
        "records": records,
    }
    run = annotate_scope(run, key)
    if written_rules and structured.version(key) in structured.VERSIONS:
        run["frozen_inputs"]["structured_evidence_sha256"] = _sha256_json(run["calls"])
    if unpriced := sum(not c.get("usage", {}).get("total_tokens") for c in all_calls):
        run["totals"]["unpriced_calls"] = unpriced
    add_drawing_reviews(run, photo, answer_key, blank_photo=blank_photo)
    from .response_units import freeze_units

    return freeze_units(run, answer_key)

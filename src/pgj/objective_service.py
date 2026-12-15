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

from .canonical import matches_with_pinyin
from .collector_feedback import display_questions
from .grader import grade_deterministic
from .objective import (
    OBJECTIVE_SYSTEM,
    OBJECTIVE_VERSION,
    equation_prompt,
    normalize_reading,
    objective_ids,
    objective_key,
    page_prompt,
    read_fields,
)
from .objective_ocr import OCR_VERSION, GLMDigitOCR
from .objective_views import Evidence, contextual_digit, evidence_views, inspect_digit
from .service import GRADING_RUN_SCHEMA, _sha256_json
from .time_utils import beijing_now_iso
from .vlm import VLMClient

POLICY_VERSION = "objective-consensus-v2"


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
        glm = os.getenv("PGJ_GLM_API_KEY", "").strip()
        if not glm:
            raise ValueError("客观题试批需要配置 PGJ_GLM_API_KEY")

        def reader(model: str) -> VLMClient:
            return VLMClient(
                endpoint="https://open.bigmodel.cn/api/paas/v4/chat/completions",
                api_key=glm,
                model=model,
            )

        return cls(
            reader("glm-4.6v"),
            reader("glm-5.3-flash"),
            reader("glm-4.6v-flashx"),
            digit_ocr=GLMDigitOCR(glm),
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
        "prompt_version": OBJECTIVE_VERSION,
        "image_sha256": hashlib.sha256(view.image).hexdigest(),
        "prompt_sha256": _sha256_json([OBJECTIVE_SYSTEM, view.prompt]),
    }
    if thinking:
        meta["thinking"] = True
    try:
        if isinstance(reader, GLMDigitOCR):
            if view.kind != "digits":
                raise ValueError("GLM-OCR only supports the equals-sign grid")
            meta["prompt_version"] = OCR_VERSION
            meta["prompt_sha256"] = _sha256_json([OCR_VERSION, ids])
            resp = reader.read_digits(view.image, ids)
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
    readings = read_fields(resp.parsed_json, ids)
    return {
        **meta,
        "returned_model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
        "readings": readings,
        "output": resp.parsed_json,
    }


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


def _grade_fields(key: dict, calls: list[dict], views: list[Evidence]) -> dict:
    records = {}
    metadata = {f["field_id"]: (q, f) for q in key["questions"] for f in q["fields"]}
    for rule in key["rules"]:
        if rule["kind"] == "skip":
            continue
        fid = rule["field_ids"][0]
        _, field = metadata[fid]
        votes: dict[str, list] = {
            v: [] for v in ("page", "table", "digits", "detail", "check", "context")
        }
        evidence = []
        correction = False
        for i, call in enumerate(calls):
            if call.get("superseded") or fid not in call["field_ids"]:
                continue
            raw = call["readings"].get(fid)
            value = normalize_reading(raw, rule) if raw else None
            correction |= bool(raw and raw.get("correction"))
            group = "page" if call["view"] == "equation" else call["view"]
            votes[group].append(value)
            if raw:
                evidence.append((i, value, raw))
        _equivalent_spellings(votes, rule)
        if rule.get("fixed_equation"):
            value = _winner(votes["page"])
            # All three positions belong to one answer. A competing transcription of
            # even one operand or result makes the full expression unsafe to grade.
            if any(v is not None and v != value for v in votes["page"]):
                value = None
            method = "equation_consensus" if value is not None else "equation_conflict"
        else:
            value, method = _decide(**votes)
        if rule["kind"] == "choice" and "√" in votes["page"] and "×" in votes["page"]:
            value, method = None, "mark_conflict"
        if (
            value is None
            and rule["kind"] == "choice"
            and rule.get("accepted")
            and all(re.fullmatch("[①-⑳]", str(a)) for a in rule["accepted"])
        ):
            # A full sentence can accompany an ordinal. Only use its token after two
            # independent, answer-free checks saw that same isolated option.
            number = _winner(votes["check"])
            originals = [
                raw["literal"] for i, _, raw in evidence if calls[i]["view"] == "page"
            ]
            if (
                number
                and len(originals) >= 2
                and all(_confirms_option(text, number) for text in originals)
            ):
                value, method = number, "verified_option"
        if correction:
            value, method = None, "correction"
        reading = {
            "status": "unclear"
            if value is None
            else ("blank" if value == "" else "written"),
            "literal": value or "",
        }
        selected = next(
            (i for i, t, _ in evidence if t == value and value is not None), None
        )
        basis = calls[selected] if selected is not None else {}
        # Apply exactly the approved integer/range/choice rule, after visual reconciliation.
        judgment = grade_deterministic({"rules": [rule]}, {fid: reading})[0][fid]
        verdict = judgment.verdict
        reason = judgment.reason
        if value is None:
            reason = method
        elif value == "" and verdict == "uncertain":
            reason = "required_blank"
        elif verdict == "incorrect":
            measured = re.search(r"实测|测量|实际量", field.get("prompt_label", ""))
            if measured:
                verdict, reason = "uncertain", "measurement_policy"
            elif votes["table"] and any(
                v not in (None, value) for v in votes["page"] + votes["table"]
            ):
                verdict, reason = "uncertain", "table_conflict"
            elif (method == "page_consensus" and votes["page"].count(value) < 3) or (
                len(value) >= 4
                and value.isdigit()
                and any(v not in (None, value) for v in votes["page"])
            ):
                verdict, reason = "uncertain", "wrong_needs_confirmation"
        records[fid] = {
            "field_id": fid,
            "rule_id": rule["rule_id"],
            "kind": rule["kind"],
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
            "readings": [{"call": i, **raw} for i, _, raw in evidence],
        }
        for view in views:
            if fid in view.boxes:
                records[fid]["evidence_box"] = view.boxes[fid]
                records[fid]["evidence_kind"] = view.kind
    return records


def grade_objective_submission(
    readers: Readers,
    *,
    submission_id: str,
    image_path: Path,
    answer_key: dict[str, Any],
) -> dict[str, Any]:
    key = objective_key(answer_key)
    equation_text, equations = equation_prompt(key)
    all_ids = objective_ids(key)
    ids = [fid for fid in all_ids if fid not in equations]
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
        views = evidence_views(photo, key)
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
                    preliminary = _grade_fields(key, calls, views)
                    for fid in view.boxes:
                        if preliminary[fid]["method"] == "digit_conflict" and any(
                            r["status"] != "unclear"
                            for r in preliminary[fid]["readings"]
                        ):
                            collect(
                                (readers.primary, readers.second),
                                inspect_digit(photo, view, fid),
                            )
                    detailed = _grade_fields(key, calls, views)
                    for fid in view.boxes:
                        if detailed[fid]["method"] == "check_context":
                            collect(
                                (readers.primary, readers.second),
                                contextual_digit(photo, view, fid),
                            )
            preliminary = _grade_fields(key, calls, views)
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

    records = _grade_fields(key, calls, views)
    return {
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
            "prompt_versions": {"objective": OBJECTIVE_VERSION},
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

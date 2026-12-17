"""Reconcile objective readings without consulting expected values or scoring candidates."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from .canonical import parse_chinese_integer
from .objective import normalize_reading

_TWO_STEP = re.compile(r"([0-9]{1,6})([×÷])([0-9]{1,6})[+−-][0-9]+=\{\{slot\}\}")
_IDENTIFIER = re.compile(r"(?:编号|编码|门牌号|学号)\s*(?:[（(]\s*[）)])?\s*$")


@dataclass(frozen=True)
class Observation:
    call: int
    view: str
    model: str
    raw: dict | None
    value: str | None


def observations(
    key: dict, calls: list[dict], *, final: bool
) -> dict[str, list[Observation]]:
    rules = {r["field_ids"][0]: r for r in key["rules"] if r["kind"] != "skip"}
    result: dict[str, list[Observation]] = {fid: [] for fid in rules}
    for i, call in enumerate(calls):
        if call.get("superseded") or call["view"] == "layout":
            continue
        view = "page" if call["view"] == "equation" else call["view"]
        for fid in call["field_ids"]:
            if fid not in rules:
                continue
            raw = call["readings"].get(fid)
            rule = rules[fid]
            value = normalize_reading(raw, rule) if raw else None
            if final and raw and raw["status"] == "written" and value is None:
                # A single printed pair of parentheses can surround a judgement mark.
                # Keep other brackets, incomplete marks and ordinary letter choices intact.
                text = unicodedata.normalize("NFKC", raw["literal"])
                mark = re.fullmatch(r"\(\s*([√✓✔×✗✘✕Xx])\s*\)", text)
                if mark and rule["kind"] == "choice" and not rule.get("fixed_equation"):
                    value = normalize_reading({**raw, "literal": mark[1]}, rule)
            model = call.get("returned_model") or call["model"]
            result[fid].append(Observation(i, view, model, raw, value))
    return result


def _values(rows: list[Observation], view: str) -> dict[str, str | None]:
    return {r.model: r.value for r in rows if r.view == view}


def _intermediate(field: dict, rows: list[Observation]) -> tuple[str, str] | None:
    """Recognize a first-step annotation, never calculate the answer after the equals sign."""
    flags = [r for r in rows if r.raw and r.raw.get("correction")]
    if len(flags) != 1 or flags[0].view != "page":
        return None
    flag = flags[0]
    raw = flag.raw
    if not raw or raw["status"] != "written":
        return None
    template = unicodedata.normalize("NFKC", field.get("display_template") or "")
    match = _TWO_STEP.fullmatch(template.replace(" ", ""))
    if not match:
        return None
    a, op, b = int(match[1]), match[2], int(match[3])
    if op == "÷" and (not b or a % b):
        return None
    first = a * b if op == "×" else a // b
    if raw["correction"].strip() != str(first):
        return None
    literal = raw["literal"]
    if not re.fullmatch("[0-9]+", literal) or literal == str(first):
        return None
    page = _values(rows, "page")
    digits = _values(rows, "digits")
    if (
        len(page) == 3
        and list(page.values()).count(literal) == 2
        and list(digits.values()).count(literal) >= 2
        and digits.get(flag.model) == literal
        and all(r.value in (None, literal) for r in rows)
    ):
        return flag.model, literal
    return None


def _misaligned(
    fid: str,
    model: str,
    candidate: str,
    siblings: list[str],
    evidence: dict[str, list[Observation]],
    integers: set[str],
) -> bool:
    """Corroborate a misplaced read using *other* fields in the same question."""
    grid_errors = 0
    displaced = False
    position = siblings.index(fid)
    for index, other in enumerate(siblings):
        if other == fid or other not in evidence:
            continue
        rows = evidence[other]
        if len({(r.model, r.view) for r in rows}) != len(rows):
            continue
        page = _values(rows, "page")
        peers = [v for m, v in page.items() if m != model]
        if (
            len(peers) != 2
            or not peers[0]
            or peers[0] != peers[1]
            or page.get(model) == peers[0]
        ):
            continue
        outlier = next((r for r in rows if r.view == "page" and r.model == model), None)
        if (
            not outlier
            or not outlier.raw
            or outlier.raw["status"] != "written"
            or any(r.raw and r.raw.get("correction") for r in rows)
        ):
            continue
        # A stray word can corroborate a slip into an adjacent slot. A word elsewhere
        # in a long question, or another way of writing a number or a mark, cannot.
        text = outlier.raw["literal"]
        if (
            abs(index - position) == 1
            and re.fullmatch(r"[\u4e00-\u9fff]+", text)
            and parse_chinese_integer(text) is None
            and text not in ("对", "错", "是", "否", "正确", "错误")
            and (
                (other in integers and peers[0].isdigit())
                or (outlier.value is None and peers[0] in ("√", "×"))
            )
        ):
            return True
        # Require evidence of this particular candidate being assigned to another
        # slot, as well as repeated errors independently visible on the grid.
        grid = _values(rows, "digits")
        if list(grid.values()).count(peers[0]) >= 2 and not set(grid.values()) - {
            None,
            peers[0],
        }:
            grid_errors += 1
            displaced |= outlier.value == candidate
    return grid_errors >= 2 and displaced


def _grid_reading(rows: list[Observation]) -> tuple[str, str] | None:
    page = _values(rows, "page")
    grid = _values(rows, "digits")
    detail = _values(rows, "detail")
    if (
        len(page) != 3
        or len(grid) != 3
        or len(detail) != 2
        or not detail.keys() <= (page.keys() & grid.keys())
    ):
        return None
    if not all(r.value and r.value.isdigit() for r in rows) or any(
        r.view not in ("page", "digits", "detail") for r in rows
    ):
        return None
    # The enlarged grid is the same handwriting and the same two models. Only a
    # separate reader of the masked grid can supply a fourth independent reading.
    independent = set(grid) - set(page)
    if len(independent) != 1:
        return None
    candidate = grid[independent.pop()]
    if not candidate or candidate not in page.values():
        return None
    if all(v == candidate for v in page.values()):
        return candidate, "page_with_independent_digit"
    if all(v == candidate for v in (*grid.values(), *detail.values())) and any(
        page.get(model) == candidate for model in detail
    ):
        return candidate, "grid_with_page_support"
    return None


def _repeated_operators(expressions: tuple[str, ...]) -> bool:
    """A repeated sequence of printed operators is an answer-free ordering constraint."""
    ops = tuple(re.search(r"[×÷+\-]", text)[0] for text in expressions)
    return len(set(ops)) > 1 and any(
        ops == ops[:size] * (len(ops) // size)
        for size in range(2, len(ops) // 2 + 1)
        if len(ops) % size == 0
    )


def _equation_alignment(
    ids: list[str], evidence: dict[str, list[Observation]]
) -> dict[str, tuple[str, str]]:
    """Recover a closed one-row shift. Never alter an operand, result or operator."""
    if len(ids) < 4:
        return {}
    readers: dict[str, list[str]] = defaultdict(list)
    for fid in ids:
        rows = evidence[fid]
        if len(rows) != 3 or len({r.model for r in rows}) != 3:
            return {}
        for row in rows:
            if row.view != "page" or not row.value:
                return {}
            readers[row.model].append(row.value)
    sequences = Counter(tuple(values) for values in readers.values())
    if len(readers) != 3 or len(sequences) != 2:
        return {}
    (agreed, _), (other, _) = sequences.most_common()
    if (
        len(set(agreed)) != len(ids)
        or sorted(agreed) != sorted(other)
        or not _repeated_operators(agreed)
        or _repeated_operators(other)
    ):
        return {}
    changed = [i for i in range(len(ids)) if agreed[i] != other[i]]
    start, end = changed[0], changed[-1] + 1
    if len(changed) < 3 or end - start != len(changed):
        return {}
    block = agreed[start:end]
    if other[start:end] not in (block[1:] + block[:1], block[-1:] + block[:-1]):
        return {}
    return {ids[i]: (agreed[i], "equation_alignment") for i in changed}


def recover_readings(
    key: dict, evidence: dict[str, list[Observation]]
) -> dict[str, tuple[str, str]]:
    """Additional evidence for unresolved readings. No inferred or completed digits."""
    integers = {r["field_ids"][0] for r in key["rules"] if r["kind"] == "integer" and not str(r.get("unit") or "").strip()}
    equations = {r["field_ids"][0] for r in key["rules"] if r.get("fixed_equation")}
    recovered: dict[str, tuple[str, str]] = {}
    for question in key["questions"]:
        fields = {
            f["field_id"]: f for f in question["fields"] if f["field_id"] in evidence
        }
        ids = [fid for fid in fields if fid in equations]
        recovered.update(_equation_alignment(ids, evidence))
        notes: dict[str, dict[str, str]] = defaultdict(dict)
        for fid, field in fields.items():
            if fid not in integers:
                continue
            rows = evidence[fid]
            if len({(r.model, r.view) for r in rows}) != len(rows):
                continue
            if any(r.raw and r.raw.get("correction") for r in rows):
                note = _intermediate(field, rows)
                if note:
                    model, literal = note
                    notes[model][fid] = literal
                continue
            if any(r.view == "digits" for r in rows):
                reading = _grid_reading(rows)
                if reading:
                    recovered[fid] = reading
                continue
            page = _values(rows, "page")
            if len(page) != 3 or not all(r.value for r in rows):
                continue
            if _IDENTIFIER.search(field.get("prompt_label") or ""):
                # Legacy integer rules can also represent a grouped identifier. Do not
                # remove dashes, zeros, punctuation, line breaks or a competing digit.
                texts = [r.value for r in rows if r.value]
                compact = {text.replace(" ", "") for text in texts}
                if (
                    {r.view for r in rows} <= {"page", "check"}
                    and len(compact) == 1
                    and any(" " in text for text in texts)
                    and re.fullmatch("[1-9][0-9]{3,17}", next(iter(compact)))
                ):
                    recovered[fid] = compact.pop(), "grouped_identifier"
                continue
            if len(rows) != 3 or not all(
                v and re.fullmatch("[1-9][0-9]{0,2}", v) for v in page.values()
            ):
                continue
            value, count = Counter(page.values()).most_common(1)[0]
            if count == 2 and value:
                other = next(m for m, v in page.items() if v != value)
                if value.rstrip("0") == page[other].rstrip("0"):
                    continue
                if _misaligned(
                    fid,
                    other,
                    value,
                    [f["field_id"] for f in question["fields"]],
                    evidence,
                    integers,
                ):
                    recovered[fid] = value, "page_alignment"
        # An isolated correction might be genuine, even if numerically plausible.
        for group in notes.values():
            if len(group) >= 2:
                for fid, literal in group.items():
                    recovered[fid] = literal, "intermediate_work"
    return recovered

"""Require matched, complete readers across separately transcribed dependent fields."""

from __future__ import annotations

import re
from collections.abc import Callable

from .canonical import normalize_text


def digit_reading(raw: dict | None) -> str | None:
    """None abstains. A blank, correction or malformed entry vetoes the group."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("correction"):
        return ""
    if raw.get("status") == "unclear" and not raw.get("literal"):
        return None
    literal = raw.get("literal")
    text = normalize_text(literal, math=False) if isinstance(literal, str) else ""
    return text if raw.get("status") == "written" and re.fullmatch(r"[1-9][0-9]{0,5}", text) else ""


def verified_links(required: dict[str, int], written: set[str], calls: list[dict], records: dict,
                   read_response: Callable = digit_reading) -> bool:
    """Check actual readings, not only the final majority on the independent integers."""
    if not required or not written or written.intersection(required):
        return False
    for fid, value in required.items():
        anchor = records.get(fid)
        if (not isinstance(anchor, dict) or anchor.get("field_id") != fid or anchor.get("verdict") != "correct"
                or anchor.get("review_required") or anchor.get("required_blank") or digit_reading(anchor) != str(value)):
            return False
    ids = written.union(required)
    targets = {"page": set(required), "written_equation": written}
    readers = {view: set() for view in targets}
    complete = {view: set() for view in targets}
    seen = {}
    for call in calls:
        view = call["view"]
        if call.get("superseded") or view == "layout":
            continue
        fields = set(ids).intersection(call["field_ids"])
        if not fields:
            continue
        raw = call.get("output")
        if isinstance(raw, dict):
            raw = raw.get("fields", raw)
        readings = call.get("readings", {})
        if not isinstance(readings, dict) or ("output" in call and not isinstance(raw, dict)):
            return False
        full = "error" not in call
        for fid in fields:
            parse = digit_reading if fid in required else read_response
            value = parse(readings.get(fid))
            if isinstance(raw, dict) and parse(raw.get(fid)) != value:
                return False
            if value is None:
                full = False
                continue
            if not value or (fid in seen and seen[fid] != value):
                return False
            seen[fid] = value
        if view in targets:
            if fields != targets[view]:
                return False
            reader = (call["model"], call.get("returned_model") or call["model"])
            if reader in readers[view]:
                return False
            readers[view].add(reader)
            if full:
                complete[view].add(reader)
    for group in readers.values():
        if len(group) != 3 or len({name for name, _ in group}) != 3 or len({actual for _, actual in group}) != 3:
            return False
    if len(complete["page"] & complete["written_equation"]) < 2:
        return False
    return all(seen.get(fid) == str(value) for fid, value in required.items())

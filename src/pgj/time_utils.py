"""Beijing Time (UTC+08:00) helpers for all PGJ V3 timestamps."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

BEIJING_TZ = timezone(timedelta(hours=8))


def beijing_now() -> datetime:
    """Return current timezone-aware datetime in Beijing Time (+08:00)."""
    return datetime.now(BEIJING_TZ)


def beijing_now_iso() -> str:
    """Return current Beijing Time as an ISO-8601 string with +08:00 offset."""
    return beijing_now().isoformat()


def beijing_today_iso() -> str:
    """Return current Beijing calendar date as YYYY-MM-DD."""
    return beijing_now().date().isoformat()


def to_beijing_iso(value: str | None) -> str:
    """Normalize an ISO-8601 timestamp string to Beijing Time (+08:00).

    - Aware timestamps (e.g. 'Z', '+00:00', '-05:00') are converted to +08:00.
    - Naive datetime timestamps (no tzinfo) are treated as Beijing Time and tagged +08:00.
    - Date-only strings, empty values, or unparseable values are returned as-is.
    """
    if value is None:
        return ""
    raw = str(value).strip()
    if not raw:
        return ""
    if "T" not in raw and "t" not in raw and " " not in raw:
        return raw
    candidate = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return raw
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=BEIJING_TZ)
    else:
        parsed = parsed.astimezone(BEIJING_TZ)
    return parsed.isoformat()


def iso_to_epoch_seconds(value: str | float | int | None) -> float:
    """Convert an ISO-8601 timestamp (or numeric epoch) to Unix epoch float seconds."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    norm = to_beijing_iso(str(value))
    try:
        parsed = datetime.fromisoformat(norm)
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=BEIJING_TZ)
    return parsed.timestamp()

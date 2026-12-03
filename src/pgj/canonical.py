"""Answer normalization and canonical comparison helpers (answer-free)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_CALCULATION_RE = re.compile(r"([0-9]{1,6})([+×÷-])([0-9]{1,6})=([0-9]{1,6})")
_INT_RE = re.compile(r"^[+-]?[0-9]{1,6}$")
_CN_NUM_RE = re.compile(r"^[零〇一二两三四五六七八九十百]+$")


@dataclass(frozen=True)
class CanonicalNumber:
    state: str  # "integer" | "blank" | "unclear" | "unparsed"
    value: int | None
    normalized_text: str


def normalize_text(text: str, *, math: bool = True) -> str:
    """Normalize full-width ASCII, math operators, and LaTeX wrappers."""
    text = "".join(
        chr(ord(c) - 0xFEE0) if "\uff01" <= c <= "\uff5e" else c
        for c in unicodedata.normalize("NFC", text)
    )
    text = text.translate(str.maketrans({"−": "-", "﹣": "-", "－": "-", "✕": "×", "＝": "="}))
    if math:
        text = re.sub(r"\$([^$\n]+)\$", r"\1", text)
        text = re.sub(r"\\\((.+?)\\\)", r"\1", text)
        text = re.sub(r"\\(?:text|mathrm)\{([\u3400-\u9fff]+)\}", r"\1", text)
        text = re.sub(r"\\frac\{([0-9]+)\}\{([0-9]+)\}(?=\s*=)", r"\1÷\2", text)
        text = re.sub(r"\\(?:times|cdot)(?![a-zA-Z])", "×", text)
        text = re.sub(r"\\div(?![a-zA-Z])", "÷", text)
        text = re.sub(r"(?<=[0-9)])\s*[xX*·]\s*(?=[0-9(])", "×", text)
        text = re.sub(r"(?<=[0-9])\s*/\s*(?=[0-9]+\s*=)", "÷", text)
    return re.sub(
        r"\s+",
        lambda m: (
            " "
            if m.start()
            and m.end() < len(text)
            and text[m.start() - 1].isascii()
            and text[m.start() - 1].isalnum()
            and text[m.end()].isascii()
            and text[m.end()].isalnum()
            else ""
        ),
        text.strip(),
    )


def spelling(text: str) -> str:
    """Canonical spelling comparison aligned with legacy benchmark.py."""
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("−", "-")


def parse_chinese_integer(text: str) -> int | None:
    """Parse simple Chinese numerals (0..999) used in primary-school math."""
    if not _CN_NUM_RE.fullmatch(text):
        return None
    if len(text) == 1 and text in _CHINESE_DIGITS:
        return _CHINESE_DIGITS[text]
    if text == "十":
        return 10

    total = 0
    current = 0
    for ch in text:
        if ch in _CHINESE_DIGITS:
            current = _CHINESE_DIGITS[ch]
        elif ch == "百":
            if current == 0:
                return None
            total += current * 100
            current = 0
        elif ch == "十":
            total += (current if current > 0 else 1) * 10
            current = 0
        else:
            return None
    return total + current


def _valid_calculation_result(line: str) -> int | None:
    match = _CALCULATION_RE.fullmatch(line)
    if not match:
        return None
    a, op, b, res = match.groups()
    left, right, val = int(a), int(b), int(res)
    if op == "+" and left + right == val:
        return val
    if op == "-" and left - right == val:
        return val
    if op == "×" and left * right == val:
        return val
    if op == "÷" and right != 0 and left == val * right:
        return val
    return None


def parse_integer_answer(status: str, literal: str) -> CanonicalNumber:
    """Parse a transcribed single-number field into an integer without guessing."""
    if status == "blank":
        return CanonicalNumber("blank", None, "")
    if status == "unclear" or "?" in literal or "？" in literal:
        return CanonicalNumber("unclear", None, literal.strip())

    raw = literal.strip()
    if not raw:
        return CanonicalNumber("blank", None, "")

    lines = [normalize_text(line, math=True) for line in raw.splitlines() if line.strip()]
    if not lines:
        return CanonicalNumber("blank", None, "")

    joined = lines[0] if len(lines) == 1 else "\n".join(lines)

    # Strip leading '=' if model echoed printed '=' before the written integer
    if len(lines) == 1 and joined.startswith("=") and _INT_RE.fullmatch(joined[1:]):
        joined = joined[1:]

    if _INT_RE.fullmatch(joined):
        return CanonicalNumber("integer", int(joined), str(int(joined)))

    cn = parse_chinese_integer(joined)
    if cn is not None:
        return CanonicalNumber("integer", cn, str(cn))

    # If the student wrote a valid single calculation (e.g. "4×8=32") in an integer slot,
    # only accept its result when the calculation itself is mathematically valid.
    if 1 <= len(lines) <= 2:
        calcs = [line for line in lines if _CALCULATION_RE.fullmatch(line)]
        if len(calcs) == 1:
            res = _valid_calculation_result(calcs[0])
            if res is not None and all(line in (str(res), calcs[0]) for line in lines):
                return CanonicalNumber("integer", res, str(res))

    return CanonicalNumber("unparsed", None, joined)


def normalize_choice_answer(status: str, literal: str) -> tuple[str, str]:
    """Normalize a choice/fill-in text answer (e.g. multiplication table phrases)."""
    if status == "blank":
        return "blank", ""
    if status == "unclear" or "?" in literal or "？" in literal:
        return "unclear", literal.strip()
    cleaned = normalize_text(literal, math=False)
    if not cleaned:
        return "blank", ""
    return "text", cleaned

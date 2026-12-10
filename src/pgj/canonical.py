"""Answer normalization and canonical comparison helpers (answer-free)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from pypinyin import Style, pinyin as _pypinyin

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
_INT_RE = re.compile(r"^[+-]?[0-9]{1,18}$")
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


_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_LATIN_RE = re.compile(r"[a-zA-Z\u00c0-\u024f\u1e00-\u1eff]")
_PAREN_STRIP_RE = re.compile(r"[()（）]")
_CROSS_MARKS = frozenset({"×", "✗", "✘", "✕"})
_CROSS_EQUIV = _CROSS_MARKS | frozenset({"X", "x"})
_TICK_MARKS = frozenset({"√", "✓", "✔"})


def matches_choice_symbol(student_text: str, accepted_spellings: set[str]) -> bool:
    """Match equivalent judgement marks (e.g. ASCII 'X'/'x' for '×'/'✗', '✔' for '√'/'✓').

    Only activates when the rule's accepted set explicitly contains a judgement cross or tick
    symbol, so letter choices ('A'-'D') or ID check digits are never affected.
    """
    sp = spelling(student_text)
    if not sp:
        return False
    if (accepted_spellings & _CROSS_MARKS) and sp in _CROSS_EQUIV:
        return True
    if (accepted_spellings & _TICK_MARKS) and sp in _TICK_MARKS:
        return True
    return False


def _strip_pinyin_tones(text: str) -> str:
    """Convert accented pinyin vowels (e.g. ǎ, ē, ǖ) to plain ASCII lowercase."""
    out: list[str] = []
    for ch in text:
        if ch in "üǖǘǚǜÜǕǗǙǛ":
            out.append("v")
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        base = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
        out.append(base.lower() if base.isascii() else base)
    return "".join(out)


def _hanzi_pinyin_variants(ch: str) -> set[str]:
    """Return normalized toneless pinyin variants for a single CJK character."""
    raw = _pypinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore")
    variants: set[str] = set()
    if raw and raw[0]:
        for py in raw[0]:
            norm = _strip_pinyin_tones(py)
            if norm:
                variants.add(norm)
                if "v" in norm:
                    variants.add(norm.replace("v", "u"))
    return variants


def matches_with_pinyin(student_text: str, expected_text: str) -> bool:
    """Match primary-school Chinese answers allowing pinyin substitution for unknown Hanzi.

    Strict safety guarantees:
    - Any Hanzi actually written by the student must match the exact expected Hanzi
      (wrong homophone Hanzi like '瞬时针' for '顺时针' is rejected).
    - Pinyin matching only activates when expected contains CJK and student contains
      Latin/pinyin letters (never affects pure letter/digit choices like 'A' vs 'D').
    - Also tolerates stray parentheses (e.g. '(科技)城' -> '科技城') when expected has none.
    """
    exp = spelling(expected_text)
    stu = spelling(student_text)
    if not exp or not stu:
        return False
    if not _PAREN_STRIP_RE.search(exp):
        stu = _PAREN_STRIP_RE.sub("", stu)
    if stu == exp:
        return True
    if not (_CJK_RE.search(exp) and _LATIN_RE.search(stu)):
        return False

    stu_norm = re.sub(r"[^a-z\u3400-\u9fff0-9]", "", _strip_pinyin_tones(stu))
    if not stu_norm:
        return False

    # DP over expected characters: each expected CJK char matches either itself or its pinyin
    reachable: set[int] = {0}
    n = len(stu_norm)
    for ch in exp:
        if _CJK_RE.fullmatch(ch):
            tokens = {ch} | _hanzi_pinyin_variants(ch)
        else:
            tokens = {_strip_pinyin_tones(ch)}
        nxt: set[int] = set()
        for pos in reachable:
            for tok in tokens:
                if tok and stu_norm.startswith(tok, pos):
                    nxt.add(pos + len(tok))
        if not nxt:
            return False
        reachable = nxt
    return n in reachable

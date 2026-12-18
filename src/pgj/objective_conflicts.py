"""Check unresolved unit and digit disagreements after all requested reads."""

from __future__ import annotations

import re

from .canonical import normalize_unit_reading, resolve_unit_spec
from .objective_consensus import Observation

_LENGTH_SLOT = re.compile(r"[)）]\s*(?:[厘毫千分]?米|[cmdk]?m)(?![a-z])", re.I)
_CALCULATION = re.compile(r"[+＋−－×÷=＝*/-]")
_QUANTITY = re.compile(r"[0-9]+(?:\.[0-9]+)?([a-z\u4e00-\u9fff]+)")


def _quantity_choice(accepted: list[str]) -> bool:
    """Legacy quantity choices must explicitly permit a standard abbreviation."""
    abbreviation = False
    for item in accepted:
        match = _QUANTITY.fullmatch("".join(item.split()))
        if not match or not resolve_unit_spec(match[1], allow_pinyin=False):
            return False
        abbreviation |= match[1].isascii()
    return abbreviation


def _unit_spelling(
    rule: dict, rows: list[Observation], value: str | None, method: str
) -> tuple[str | None, str]:
    texts = {row.value for row in rows if row.value}
    if len(texts) < 2:
        return value, method
    accepted = [str(a) for a in rule.get("accepted", [])]
    if not accepted:
        return value, method
    if all(resolve_unit_spec(a, allow_pinyin=False) for a in accepted):
        if all(re.fullmatch("[A-Za-z]", a) for a in accepted):
            return value, method
        # A partial unit may be the actual handwriting. Do not append a
        # missing character merely because two readers completed the word.
        specs = {text: resolve_unit_spec(text) for text in texts}
        if any(
            full.startswith(part)
            for full, spec in specs.items() if spec
            for part, other in specs.items() if not other
        ):
            return None, "check_unit"
        # Preserve a directly observed majority spelling when all forms
        # denote the same unit. Ordinary letters/directions stay separate.
        if method == "letter_conflict" and all(specs.values()) and len(set(specs.values())) == 1:
            for text in texts:
                if sum(r.view == "page" and r.value == text for r in rows) >= 2:
                    return text, "unit_spelling"
    elif method == "page_conflict" and all(r.value for r in rows) and _quantity_choice(accepted):
        # Recover casing/space variants only, never a changed number or unit.
        forms = {normalize_unit_reading(text) for text in texts}
        if len(forms) == 1:
            literal = forms.pop()
            match = _QUANTITY.fullmatch(literal)
            if (
                match
                and resolve_unit_spec(match[1], allow_pinyin=False)
                and sum(r.view == "page" and r.value == literal for r in rows) >= 2
            ):
                return literal, "unit_spelling"
    return value, method


def guard_conflicts(
    rule: dict, field: dict, rows: list[Observation], value: str | None, method: str
) -> tuple[str | None, str]:
    """Run on final readings only. Do not trigger or skip evidence requests."""
    if method not in ("page_consensus", "focused_consensus", "letter_conflict", "page_conflict"):
        return value, method
    if rule["kind"] == "choice":
        return _unit_spelling(rule, rows, value, method)
    if not value or not value.isdecimal() or rule["kind"] != "integer":
        return value, method
    page = {r.model: r.value for r in rows if r.view == "page"}
    if not any(v and v.isdecimal() and len(v) == len(value) and v != value for v in page.values()):
        return value, method
    if method == "focused_consensus":
        # Repeating both agreeing reads of the same full page cannot resolve
        # the third reader's competing digit. A changed vote can.
        checks = [r for r in rows if r.view == "check"]
        if checks and all(page.get(r.model) == value == r.value for r in checks):
            return None, "handwriting_conflict"
    label = field.get("prompt_label") or ""
    if (
        method == "page_consensus"
        and len(value) > 1
        and _LENGTH_SLOT.search(label)
        and not _CALCULATION.search(label)
    ):
        return None, "handwriting_conflict"
    return value, method

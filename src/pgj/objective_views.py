"""Independent visual evidence for objective questions, without using answer values."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from .objective import objective_ids

# Coordinates in the detector only. All crops use the original pixels.
_WIDTH = 1200
DIGIT_COLUMNS = 4


@dataclass(frozen=True)
class Evidence:
    kind: str
    image: bytes
    prompt: str
    boxes: dict[str, list[float]]


def _encode(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=96)
    return buf.getvalue()


def _number(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    match = re.fullmatch(r"\s*([0-9]+)[.、]\s*", unicodedata.normalize("NFKC", text))
    return match[1] if match else None


def figure_targets(key: dict, records: dict) -> dict[str, str]:
    """A single integer inside an illustration can fool all readers of the full page."""
    targets = {}
    numbers = [_number(q.get("title")) for q in key["questions"]]
    for q, number in zip(key["questions"], numbers, strict=True):
        if not number or not q.get("figure_sha256") or len(q["fields"]) != 1:
            continue
        fid = q["fields"][0]["field_id"]
        rec = records.get(fid, {})
        if (
            rec.get("kind") == "integer"
            and rec["method"] == "page_consensus"
            and rec["verdict"] == "incorrect"
        ):
            targets[fid] = number if numbers.count(number) == 1 else ""
    return targets


def figure_crop(
    photo: bytes, layout: dict, number: str
) -> tuple[bytes, list[float]] | None:
    """Require one distinct question number immediately beside a single image."""
    pages = layout.get("layout_details")
    if not number or not isinstance(pages, list) or len(pages) != 1:
        return None
    items = pages[0]
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return None
    indices = [
        i
        for i, item in enumerate(items)
        if item.get("label") == "text" and _number(item.get("content")) == number
    ]
    if len(indices) != 1 or indices[0] + 1 >= len(items):
        return None
    label, figure = items[indices[0] : indices[0] + 2]
    if figure.get("label") != "image" or (
        indices[0] + 2 < len(items) and items[indices[0] + 2].get("label") == "image"
    ):
        return None
    with Image.open(io.BytesIO(photo)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    w, h = image.size
    for item in (label, figure):
        box = item.get("bbox_2d")
        if (
            (item.get("width"), item.get("height")) != (w, h)
            or not isinstance(box, list)
            or len(box) != 4
            or not all(type(v) is int for v in box)
        ):
            return None
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return None
    _, top, right, bottom = label["bbox_2d"]
    x1, y1, x2, y2 = figure["bbox_2d"]
    if x1 < right or y1 >= bottom or y2 <= top:
        return None
    return _encode(image.crop((x1, y1, x2, y2))), [x1 / w, y1 / h, x2 / w, y2 / h]


def _ink(image: Image.Image) -> np.ndarray:
    small = image.convert("L").resize((_WIDTH, round(image.height * _WIDTH / image.width)))
    return cv.adaptiveThreshold(
        np.asarray(small), 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 10
    )


def _table_rect(ink: np.ndarray) -> tuple[int, int, int, int] | None:
    """Require a large quadrilateral with internal rules in both directions."""
    closed = cv.morphologyEx(ink, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours, key=cv.contourArea, reverse=True):
        frac = cv.contourArea(c) / ink.size
        if frac < 0.025:
            break
        if frac > 0.85:
            continue
        poly = cv.approxPolyDP(c, 0.018 * cv.arcLength(c, True), True)
        if len(poly) != 4 or not cv.isContourConvex(poly):
            continue
        x, y, w, h = cv.boundingRect(poly)
        if min(w, h) < 90:
            continue
        points = sorted(poly.reshape(4, 2).tolist(), key=lambda p: p[1])
        corners = sorted(points[:2]) + sorted(points[2:], reverse=True)
        dest = [[0, 0], [w, 0], [w, h], [0, h]]
        matrix = cv.getPerspectiveTransform(np.float32(corners), np.float32(dest))
        grid = cv.warpPerspective(ink, matrix, (w, h))
        # Reject framed illustrations. Tolerate a slight bend in a book near the spine.
        for rows in (grid, grid.T):
            length = rows.shape[1]
            interior = rows[len(rows) // 10 : -len(rows) // 10, :]
            line = cv.morphologyEx(interior, cv.MORPH_OPEN, np.ones((1, max(10, length // 10)), np.uint8))
            if np.mean(line, axis=1).max() < 255 * 0.25:
                break
        else:
            return x, y, w, h
    return None


def _table(image: Image.Image, ink: np.ndarray, fields: list[dict]) -> Evidence | None:
    rect = _table_rect(ink)
    if not rect:
        return None
    x, y, w, h = rect
    bounds = [
        max(0, x - 18) / _WIDTH,
        max(0, y - 18) / len(ink),
        min(_WIDTH, x + w + 18) / _WIDTH,
        min(len(ink), y + h + 18) / len(ink),
    ]
    tile = image.crop(tuple(round(f * size) for f, size in zip(bounds, image.size * 2)))
    labels = "\n".join(f"{f['field_id']}  {f['prompt_label']}" for f in fields)
    prompt = (
        "核对表头、行名和每个空右边的印刷单位，逐行从左到右读，每个括号单独抄。"
        "仅抄以下空号，表里没有对应位置就用 unclear。仔细看数字的起笔、转折和收笔，注意手写3、7、1的区别。\n"
        + labels
    )
    return Evidence("table", _encode(tile), prompt, {f["field_id"]: bounds for f in fields})


_TABLE = re.compile(r"表格|填表|统计表")
_PRINTED_UNIT = re.compile(r"[)）]\s*([厘毫千分]?米|[cmdk]?m)\s*$", re.I)


def _measurement_grid(q: dict, fields: list[dict]) -> bool:
    """Older measurement tables have repeated rows of printed unit columns."""
    cols = q.get("layout_cols")
    if type(cols) is not int or cols < 2 or len(fields) < 2 * cols or len(fields) % cols:
        return False
    units = []
    for field in fields:
        match = _PRINTED_UNIT.search(field["prompt_label"])
        if not match:
            return False
        units.append(match[1].lower())
    return len(set(units[:cols])) > 1 and units[cols:] == units[:-cols]


def table_fields(key: dict) -> list[dict]:
    """A page-wide grid detector can serve only one unambiguous table task."""
    ids = set(objective_ids(key))
    groups = []
    for q in key["questions"]:
        fields = [f for f in q["fields"] if f["field_id"] in ids and f.get("prompt_label")]
        title = q.get("title") or ""
        if q.get("layout_kind") == "table" or _TABLE.search(title):
            groups.append(fields)
        elif fields and re.search(r"量一量|测量", title):
            # A possible second grid must still veto using the largest one
            # for a different question, even when its columns are unknown.
            if not _measurement_grid(q, fields):
                return []
            groups.append(fields)
        elif _TABLE.search(q.get("stem") or "") or any(
            _TABLE.search(f.get(attr) or "")
            for f in q["fields"] for attr in ("question_text", "prompt_label", "display_template")
        ):
            # A table in a subquestion (even an ungraded one) can be the
            # largest grid on the sheet. Never assign it to another task.
            return []
    return groups[0] if len(groups) == 1 else []


def evidence_views(image_bytes: bytes, key: dict[str, Any]) -> list[Evidence]:
    fields = table_fields(key)
    views = []
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    ink = _ink(image)
    if fields:
        table = _table(image, ink, fields)
        if table:
            views.append(table)
    positions = _results(key, ink)
    if positions:
        views.append(_digits(image, ink, positions))
    return views


def _equals(ink: np.ndarray) -> list[tuple[int, int]]:
    """Find pairs of short parallel strokes. A lone match is never enough."""
    lines = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((1, 16), np.uint8))
    contours = cv.findContours(lines, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    bars = [cv.boundingRect(c) for c in contours]
    bars = sorted((y, x, w, h) for x, y, w, h in bars if 16 <= w <= 43 and h <= 6)
    signs = []
    for i, (y, x, w, h) in enumerate(bars):
        for y2, x2, w2, _ in bars[i + 1 :]:
            if y2 - y > 13:
                break
            if abs(x2 - x) <= 7 and abs(w2 - w) <= 9 and 0.18 < (y2 - y) / w < 0.51 and y2 - y >= 5:
                signs.append((x + w // 2, (y + y2 + h) // 2))
    return signs


def _legacy_rows(fields: list[dict], signs: list[tuple[int, int]], height: int) -> dict[str, tuple[int, int]]:
    # Approximate field starts in old keys identify which side of '=' is handwritten.
    # Each retained row must have a full set of signs with a consistent translation.
    rows: list[list] = []
    for f in fields:
        x, y, _w, h = f["rel_box"]
        cy = (y + h / 2) * height
        if not rows or abs(rows[-1][0][2] - cy) > 0.018 * height:
            rows.append([])
        rows[-1].append((f["field_id"], x * _WIDTH, cy))
    out = {}
    for row in rows:
        if len(row) < 2:
            continue
        shifts = []
        located = {}
        for fid, x, y in row:
            near = [(u, v) for u, v in signs if -24 <= x - u <= 105 and abs(y - v) <= 0.019 * height]
            if not near:
                break
            u, v = min(near, key=lambda p: (x - 36 - p[0]) ** 2 + 4 * (y - p[1]) ** 2)
            shifts.append((x - u, y - v))
            located[fid] = (u, v)
        if len(set(located.values())) != len(row):
            continue
        # Page margins and scale can vary. Require a nearly linear horizontal offset.
        dx, dy = np.array(shifts).T
        xs = np.array([x for x, _ in located.values()])
        if np.any(np.diff(xs) < 140):
            continue
        slope = (dx[-1] - dx[0]) / (xs[-1] - xs[0])
        residual = dx - dx[0] - slope * (xs - xs[0])
        if abs(slope) < 0.2 and np.max(np.abs(residual)) <= 28 and np.ptp(dy) <= 32:
            out.update(located)
    return out if len(out) >= 4 else {}


_RESULT_TEMPLATE = re.compile(r"[\d×÷+\-−＋－*/\s]+[=＝]\s*\{\{slot\}\}")
_LEFT_BLANK = re.compile(r"(?:\{\{slot\}\}|[□☐_＿]|[(（]\s*[)）])[^=＝\n]*[=＝]")
_FIELD_TEXT = ("display_template", "question_text", "prompt_label")


def _equal_count(fields: list[dict]) -> int:
    """Count printed equalities, not the number of fields in a multi-blank equation."""
    total = 0
    previous = ""
    seen = set()
    for field in fields:
        texts = ((field.get(k) or "").replace("＝", "=") for k in _FIELD_TEXT)
        text = next((s for s in texts if "=" in s), "")
        shape = text.replace("{{slot}}", "□")
        if shape != previous or text in seen or "{{slot}}" not in text:
            total += text.count("=")
            seen.clear()
        previous = shape
        seen.add(text)
    return total


def _ambiguous_grid(questions: list[dict], q: dict, ids: set[str]) -> bool:
    """Consider the whole printed layout, even fields excluded from grading."""
    fields = q["fields"]
    if any(_LEFT_BLANK.search(f.get(k) or "") for f in fields for k in _FIELD_TEXT):
        return True
    cols = q.get("layout_cols")
    if type(cols) is not int or cols < 2:
        return False
    # Even one other complete row could replace a missed row of results.
    if _equal_count([f for f in fields if f["field_id"] not in ids]) >= cols:
        return True
    for sibling in questions:
        width = sibling.get("layout_cols")
        if sibling is q or (type(width) is int and 0 < width < cols):
            continue
        if _equal_count(sibling["fields"]) >= cols:
            return True
    return False


def unsafe_digit_fields(questions: list[dict], records: dict) -> set[str]:
    """Identify stored page-wide '=' grids with ambiguous rows or answer sides.

    Old display snapshots may have only prompt labels, which can still reveal
    blanks on the left when the original answer key is no longer available.
    Legacy rel_box grids are anchored per field rather than matched page-wide.
    """
    digit_ids = {fid for fid, rec in records.items() if rec.get("evidence_kind") == "digits"}
    if not digit_ids:
        return set()
    for q in questions:
        fields = q["fields"]
        targets = [f for f in fields if f["field_id"] in digit_ids]
        if targets and not all(f.get("rel_box") for f in targets) and _ambiguous_grid(questions, q, digit_ids):
            return digit_ids
    return set()


def _printed_rows(fields: list[dict], cols: int, signs: list[tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """Align a complete grid of printed equations. No guessed or padded cells."""
    from itertools import combinations

    rows = len(fields) // cols
    if rows < 2 or cols < 2 or len(fields) % cols or len(signs) > 200:
        return {}
    # Collect vertical runs, then require matching first and last rows across columns.
    columns = []
    for x, y in signs:
        chain = [(x, y)]
        for _ in range(rows - 1):
            u, v = chain[-1]
            near = [(i, j) for i, j in signs if abs(i - u) < 26 and 48 <= j - v <= 96]
            if len(chain) > 1:
                near = [(i, j) for i, j in near if abs(j - v - (v - chain[-2][1])) < 12]
            if not near:
                break
            chain.append(min(near, key=lambda p: abs(p[0] - u) + abs(p[1] - v - 68)))
        if len(chain) == rows:
            columns.append(chain)
    if len(columns) > 40 or cols > 6:
        return {}
    matches = []
    for start in columns:
        x, y = start[0]
        others = [c for c in columns if c[0][0] > x + 120 and abs(c[0][1] - y) < 55]
        if len(others) > 10:
            continue
        for group in combinations(others, cols - 1):
            grid = [start] + sorted(group)
            if min(np.diff([c[0][0] for c in grid])) < 140:
                continue
            if np.ptp([c[-1][1] - c[0][1] for c in grid]) > 20:
                continue
            matches.append([pt for row in zip(*grid) for pt in row])
    if not matches:
        return {}
    match = matches[0]
    if any(np.max(np.abs(np.subtract(other, match))) > 12 for other in matches[1:]):
        return {}
    # One missed sign can leave a single *wrong* grid. A nearly complete
    # continuation above or below it is still evidence for an alternative.
    grid = np.asarray(match).reshape(rows, cols, 2)
    for edge, neighbor in ((grid[0], grid[1]), (grid[-1], grid[-2])):
        continuation = sum(
            any(abs(u - x) < 26 and 48 <= abs(v - y) <= 96 and abs((v - y) - (y - y2)) < 12
                for u, v in signs)
            for (x, y), (_, y2) in zip(edge, neighbor)
        )
        if continuation >= cols - 1:
            return {}
    return {f["field_id"]: pt for f, pt in zip(fields, match)}


def _results(key: dict, ink: np.ndarray) -> dict[str, tuple[int, int]]:
    ids = {r["field_ids"][0] for r in key["rules"] if r["kind"] == "integer" and not str(r.get("unit") or "").strip()}
    signs = _equals(ink)
    legacy = {}
    grids = []
    for q in key["questions"]:
        fields = [f for f in q["fields"] if f["field_id"] in ids]
        if len(fields) < 4:
            continue
        if all(f.get("rel_box") for f in fields):
            legacy.update(_legacy_rows(fields, signs, len(ink)))
            continue
        run = []
        for f in q["fields"]:
            template = f.get("display_template") or ""
            if f["field_id"] not in ids or not _RESULT_TEMPLATE.fullmatch(template):
                break
            run.append(f)
        cols = q.get("layout_cols")
        if type(cols) is int and cols >= 2 and len(run) >= 2 * cols:
            grids.append((q, run, cols))
    if len(grids) == 1 and not legacy:
        q, run, cols = grids[0]
        if _ambiguous_grid(key["questions"], q, {f["field_id"] for f in run}):
            return {}
        return _printed_rows(run, cols, signs)
    return legacy


def _digits(image: Image.Image, ink: np.ndarray, positions: dict[str, tuple[int, int]]) -> Evidence:
    """Only show the equals sign and the handwriting, hiding all operands and answer hints."""
    cols = min(DIGIT_COLUMNS, len(positions))
    tw, th = 248, 132
    sheet = Image.new("RGB", (tw * cols, th * ((len(positions) + cols - 1) // cols)), "#c6d2da")
    bounds = {}
    ids = list(positions)
    for i, (fid, (x, y)) in enumerate(positions.items()):
        box = [
            max(0, x - 17) / _WIDTH,
            max(0, y - 42) / len(ink),
            min(_WIDTH, x + 130) / _WIDTH,
            min(len(ink), y + 34) / len(ink),
        ]
        bounds[fid] = box
        tile = image.crop(tuple(round(f * size) for f, size in zip(box, image.size * 2)))
        sheet.paste(tile.resize((tw - 8, th - 8)), ((i % cols) * tw + 4, (i // cols) * th + 4))
    rows = "\n".join("   ".join(ids[i : i + cols]) for i in range(0, len(ids), cols))
    prompt = (
        f"这张拼图每行最多{cols}个小框。按以下空号从左到右、从上到下抄每个框中央等号右边的手写数。"
        "有的框没有手写字，必须记 blank，不要串格。忽略上下边缘的碎笔画，出现完整的印刷数或算式标 unclear。\n"
        + rows
    )
    return Evidence("digits", _encode(sheet), prompt, bounds)


def inspect_digit(image_bytes: bytes, sheet: Evidence, fid: str) -> Evidence:
    """Enlarge one disputed glyph, with the same writer's other digits as visual context."""
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    box = sheet.boxes[fid]
    tile = image.crop(tuple(round(f * size) for f, size in zip(box, image.size * 2)))
    with Image.open(io.BytesIO(sheet.image)) as grid:
        header = tile.resize((560, 290))
        canvas = Image.new("RGB", (max(header.width, grid.width), 320 + grid.height), "white")
        canvas.paste(header, ((canvas.width - header.width) // 2, 0))
        canvas.paste(grid, (0, 320))
    prompt = (
        f"只需抄最上面放大的一个空 {fid}。下面小格仅用作同一个学生的字形对照。"
        "寻找相似笔迹对比起笔、闭合、下半部分的走向和收笔。只抄最上面等号右边完整的手写数字。"
        "若只有边缘的碎笔画，中央完全没写，记 blank。若笔迹有两种可能，请记 unclear。"
    )
    return Evidence("detail", _encode(canvas), prompt, {fid: box})


def contextual_digit(image_bytes: bytes, sheet: Evidence, fid: str) -> Evidence:
    """Recheck a disputed cutout against its original line and neighboring strokes."""
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    left, top, right, bottom = sheet.boxes[fid]
    center = (top + bottom) / 2
    box = [max(0, left - 0.16), max(0, center - 0.06), min(1, right + 0.01), min(1, center + 0.06)]
    area = image.crop(tuple(round(f * size) for f, size in zip(box, image.size * 2)))
    prompt = (
        f"只抄图片正中间一行、最右侧等号后的手写数字，空号 {fid}。"
        "对照附近同一个学生的笔形，逐位看清实际写的笔画，包括涂改和笔画收尾。不得参考计算结果。"
    )
    return Evidence("context", _encode(area), prompt, {fid: box})

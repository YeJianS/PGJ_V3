"""Display-only fallback. Match printed detail on this scan before showing a slot's surroundings."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


def guard_diagram_slots(questions: list[dict], slots: dict, *, labeled: bool) -> dict:
    """Do not frame a neighboring field's answer when a diagram has interchangeable openings."""
    result = dict(slots)
    for question in questions:
        fields = question["fields"]
        edges = [f["field_id"] for f in fields
                 if re.search(r"(?:竖|斜|横|底|上|下|左|右)边", f.get("prompt_label") or "")]
        if len(edges) < 2:
            continue
        boxes = [slots[f["field_id"]][1] for f in fields if f["field_id"] in slots]
        if len(boxes) < len(fields):
            # One of the original positions is missing. Keep the entire page available.
            region = [0, 0, 1000, 1000]
        else:
            region = [max(0, min(b[0] for b in boxes) - 105), max(0, min(b[1] for b in boxes) - 105),
                      min(1000, max(b[2] for b in boxes) + 105), min(1000, max(b[3] for b in boxes) + 65)]
        for f in fields:
            fid = f["field_id"]
            if fid in edges and (not labeled or slots.get(fid, (None,))[0] != "field"):
                result[fid] = ("question", region)
            if re.search(r"总长|周长", f.get("prompt_label") or ""):
                # A small point on a line says nothing about the width of the solution.
                if labeled and slots.get(fid, (None,))[0] == "line":
                    result[fid] = ("nearby", slots[fid][1])
                else:
                    result[fid] = ("question", region)
    return result


def _features(path: Path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
        image.thumbnail((1100, 1400))
    points, descriptors = cv.ORB_create(nfeatures=3000).detectAndCompute(np.asarray(image), None)
    return np.float32([p.pt for p in points]), descriptors, np.float32(image.size)


# Both paths are content-addressed. Store neither decoded photos nor student answers.
_blank_features = lru_cache(maxsize=6)(_features)


@lru_cache(maxsize=256)
def _alignment(blank: Path, photo: Path):
    ref, a, size = _blank_features(blank)
    scan, b, target = _features(photo)
    if a is None or b is None or len(b) < 2:
        return None
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(a, b, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 24:
        return None
    src = ref[[m.queryIdx for m in good]] * 1000 / size
    dst = scan[[m.trainIdx for m in good]] * 1000 / target
    matrix, mask = cv.findHomography(src, dst, cv.RANSAC, 9)
    if matrix is None or mask.sum() < max(24, len(good) * 0.45):
        return None
    support = src[mask.ravel() > 0]
    # Reject repeated fragments, different pages, flips and extreme perspective.
    corners = np.float32([[0, 0], [0, 1000], [1000, 0], [1000, 1000]])
    mapped = cv.perspectiveTransform(corners[None], matrix)[0]
    if np.ptp(support, axis=0).min() < 450 or np.abs(mapped - corners).max() > 180:
        return None
    return matrix, support


def derive_question_boxes(questions: list[dict], anchors: dict[str, list[int]]) -> dict[str, list[int]]:
    """Derive normalized [x1, y1, x2, y2] question-level fallback regions from slot anchors."""
    boxes: dict[str, list[int]] = {}
    for q in questions or []:
        qid = str(q.get("question_id") or "")
        if not qid:
            continue
        pts = []
        for f in q.get("fields", []):
            fid = str(f.get("field_id") or "")
            pt = anchors.get(fid)
            if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(type(v) in (int, float) for v in pt):
                pts.append((float(pt[0]), float(pt[1])))
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes[qid] = [
            max(15, int(round(min(xs) - 160))),
            max(15, int(round(min(ys) - 75))),
            min(985, int(round(max(xs) + 160))),
            min(985, int(round(max(ys) + 75))),
        ]
    return boxes


def question_crop(blank: Path, photo: Path, qbox: list[int]) -> list[int] | None:
    """Project a blank-page question-level box [x1, y1, x2, y2] onto a student photo via homography.

    Returns None when page alignment is unreliable, allowing clean fallback to the full page.
    """
    if len(qbox) != 4 or not all(type(v) in (float, int) and 0 <= v <= 1000 for v in qbox):
        return None
    x1, y1, x2, y2 = qbox
    if x2 <= x1 or y2 <= y1:
        return None
    try:
        match = _alignment(blank, photo)
        if match is None:
            return None
        matrix, _support = match
        corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
        mapped = cv.perspectiveTransform(corners, matrix)[0]
        mx1 = max(0, int(round(float(mapped[:, 0].min()))))
        my1 = max(0, int(round(float(mapped[:, 1].min()))))
        mx2 = min(1000, int(round(float(mapped[:, 0].max()))))
        my2 = min(1000, int(round(float(mapped[:, 1].max()))))
        if mx2 - mx1 < 60 or my2 - my1 < 40:
            return None
        return [mx1, my1, mx2, my2]
    except (OSError, cv.error, ValueError):
        return None


def nearby_crop(blank: Path, photo: Path, anchor: list[int]) -> list[int] | None:
    """Return a generous context crop, never a purported exact handwriting box."""
    if len(anchor) != 2 or not all(type(x) in (float, int) and 0 <= x <= 1000 for x in anchor):
        return None
    try:
        match = _alignment(blank, photo)
        if match is None:
            return None
        matrix, support = match
        if (np.linalg.norm(support - anchor, axis=1) < 180).sum() < 3:
            return None
        x, y = map(round, cv.perspectiveTransform(np.float32([[anchor]]), matrix)[0, 0])
        if not (0 < x < 1000 and 0 < y < 1000):
            return None
        return [max(0, x - 180), max(0, y - 65), min(1000, x + 180), min(1000, y + 65)]
    except (OSError, cv.error, ValueError):
        return None


def _print_contrast(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        image = cv.resize(np.asarray(gray), (1000, 1500), interpolation=cv.INTER_AREA)
    # Local contrast keeps shadows and paper color out of the correlation.
    return cv.subtract(cv.GaussianBlur(image, (31, 31), 0), image)


@lru_cache(maxsize=6)
def _blank_slots(path: Path):
    """Find isolated empty round/square cells and pairs of delimiters around white space."""
    ink = _print_contrast(path)
    mask = cv.threshold(ink, 24, 255, cv.THRESH_BINARY)[1]
    rects = cv.connectedComponentsWithStats(mask)[2][1:]
    edges = []
    slots = []
    for x, y, w, h, area in rects.tolist():
        if not 16 <= h <= 55:
            continue
        if 0.7 * h <= w <= 1.3 * h and area < w * h * 0.45:
            center = mask[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
            if not center.any():
                slots.append((x, y, x + w, y + h))
        if 3 <= w <= h * 0.45:
            edges.append((x, y, w, h))
    for x, y, w, h in edges:
        for u, v, width, height in edges:
            gap = u - x - w
            if not (1.3 * h <= gap <= 160 and abs(y - v) <= 4 and abs(h - height) <= 4):
                continue
            if not mask[y + 2:y + h - 2, x + w:u].any():
                slots.append((x, min(y, v), u + width, max(y + h, v + height)))
    return ink, slots


@lru_cache(maxsize=6)
def _underlines(blank: Path):
    ink, _ = _blank_slots(blank)
    mask = cv.threshold(ink, 24, 255, cv.THRESH_BINARY)[1]
    bars = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((1, 120), np.uint8))
    return [(x, y, w) for x, y, w, h, _ in cv.connectedComponentsWithStats(bars)[2][1:].tolist()
            if h <= 6 and w >= 160]


def _solution_line(bars, scan, matrix, anchor):
    """Confirm a unique printed baseline on this scan before outlining the answer area."""
    ax, ay = anchor[0], anchor[1] * 1.5
    matches = [(x, y, w) for x, y, w in bars if x + 20 < ax < x + w - 20 and 0 <= y - ay <= 65]
    if len(matches) != 1:
        return None
    x, y, w = matches[0]
    # Within the rectified band, allow a slight slope and local page curl.
    start = max(0, y - 26)
    band = scan[start:y + 27, x + 12:x + w - 12]
    ink = cv.dilate(band, np.ones((7, 1), np.uint8))
    support = (ink > 24).mean(axis=1)
    if support.max() < .70:
        return None
    baseline = start + int(np.argmax(support))
    points = np.float32([[[u, v / 1.5] for u in (x, x + w) for v in (baseline - 57, baseline + 9)]])
    corners = cv.perspectiveTransform(points, matrix)[0]
    box = np.rint([*corners.min(axis=0), *corners.max(axis=0)])
    if (box < 0).any() or (box > 1000).any():
        return None
    return "line", box.astype(int).tolist()


@lru_cache(maxsize=6)
def _written_underlines(blank: Path):
    """Keep each isolated baseline intact, including slightly sloping printed lines."""
    ink, _ = _blank_slots(blank)
    mask = cv.threshold(ink, 24, 255, cv.THRESH_BINARY)[1]
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    bars = []
    for k, (x, y, w, h, _) in enumerate(stats[1:].tolist(), 1):
        if w < 160 or h > 0.05 * w + 5:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == k)
        slope, intercept = np.polyfit(xs, ys, 1)
        # A diagram edge with tick marks, a border or a brace is not a solution line.
        if abs(slope) > 0.05 or np.max(np.abs(ys - (xs * slope + intercept))) > 2.5:
            continue
        bars.append((x, round(y + intercept + slope * w / 2), w))
    return bars


def _written_line(bars, scan, matrix, anchor):
    """Verify a full-width stroke on the scan within a narrow band around the printed line."""
    ax, ay = anchor[0], anchor[1] * 1.5
    matches = [(x, y, w) for x, y, w in bars if x + 20 < ax < x + w - 20 and 0 <= y - ay <= 65]
    if len(matches) != 1:
        return None
    x, y, w = matches[0]
    start = max(0, y - 26)
    band = scan[start:y + 27, x + 12:x + w - 12]
    # Slight page curl and registration error can change the local slope.
    ink = cv.dilate(band, np.ones((7, 1), np.uint8))
    width = band.shape[1]
    limit = min(0.06, 26 / width)
    slopes = np.linspace(-limit, limit, 13)
    xx = np.arange(width)
    offsets = np.rint(slopes[:, None] * (xx - width / 2)).astype(int)
    radius = int(offsets.max())
    centers = np.arange(radius, len(band) - radius)
    if not len(centers):
        return None
    samples = centers[:, None, None] + offsets
    support = (ink[samples, xx] > 24).mean(axis=2)
    row, col = np.unravel_index(np.argmax(support), support.shape)
    if support[row, col] < .80 or np.any(support[np.abs(centers - centers[row]) > 10] >= .80):
        return None
    baseline = start + centers[row]
    points = np.float32([[[
        u, (baseline + slopes[col] * (u - x - w / 2) + dy) / 1.5
    ] for u in (x - 8, x + w + 8) for dy in (-57, 18)]])
    corners = cv.perspectiveTransform(points, matrix)[0]
    box = np.rint([*corners.min(axis=0), *corners.max(axis=0)])
    if (box < 0).any() or (box > 1000).any():
        return None
    return "line", box.astype(int).tolist()


def _local_box(ink, scan, matrix, slots, anchor):
    # Match a band containing neighboring rows. At curled edges, the global
    # projection can be off by half a line and adjacent prompts can be identical.
    ax, ay = round(anchor[0]), round(anchor[1] * 1.5)
    nearby = [(l, t, r, b) for l, t, r, b in slots
              if l <= ax <= r and abs((t + b) / 2 - ay) <= min(24, b - t)]
    if len(nearby) == 1:
        l, t, r, b = nearby[0]
        x, y = (l + r) // 2, (t + b) // 2
        dx, dy = (r - l) // 2 + 5, (b - t) // 2 + 3
        scope = "field"
    else:
        x, y = ax, ay
        dx, dy = 72, 28
        scope = "nearby"
    left, top = max(0, x - 150), max(48, y - 94)
    right, bottom = min(1000, x + 150), min(1452, y + 94)
    patch = cv.GaussianBlur(ink[top:bottom, left:right], (7, 7), 1.5)
    sx, sy = max(0, left - 36), top - 48
    window = scan[sy:bottom + 48, sx:right + 36]
    window = cv.GaussianBlur(window, (7, 7), 1.5)
    # Ignore handwriting in the expected opening. Align by its printed surroundings.
    mask = np.full_like(patch, 255)
    if scope == "field":
        mask[:, max(0, x - dx + 12 - left):x + dx - 12 - left] = 0
    if np.count_nonzero((patch > 24) & (mask != 0)) < 100:
        return None
    scores = cv.matchTemplate(window, patch, cv.TM_CCORR_NORMED, mask=mask)
    scores[~np.isfinite(scores)] = 0
    _, score, _, (mx, my) = cv.minMaxLoc(scores)
    if score < 0.42 or my in (0, scores.shape[0] - 1):
        return None
    x += sx + mx - left
    y += sy + my - top
    points = np.float32([[[x + i, (y + j) / 1.5] for i in (-dx, dx) for j in (-dy, dy)]])
    corners = cv.perspectiveTransform(points, matrix)[0]
    if not np.all((corners.mean(axis=0) > 0) & (corners.mean(axis=0) < 1000)):
        return None
    return scope, np.clip(np.rint([*corners.min(axis=0), *corners.max(axis=0)]), 0, 1000).astype(int).tolist()


@lru_cache(maxsize=256)
def scan_slots(blank: Path, photo: Path, anchors: tuple, line_ids: tuple = (),
               written_lines: tuple[str, ...] = ()) -> dict:
    """Map printed slots to this scan, independently of grades and answer values."""
    try:
        return _scan_slots(blank, photo, anchors, line_ids, written_lines)
    except (cv.error, OSError, ValueError):
        return {}


def _scan_slots(blank: Path, photo: Path, anchors: tuple, line_ids: tuple = (),
                written_lines: tuple[str, ...] = ()) -> dict:
    match = _alignment(blank, photo)
    if match is None:
        return {}
    matrix, _ = match
    scale = np.diag([1, 1.5, 1])
    warp = scale @ matrix @ np.linalg.inv(scale)
    scan = cv.warpPerspective(_print_contrast(photo), warp, (1000, 1500), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    ink, slots = _blank_slots(blank)
    regions = {}
    for fid, x, y in anchors:
        if fid in written_lines:
            result = _written_line(_written_underlines(blank), scan, matrix, (x, y))
        elif fid in line_ids:
            result = _solution_line(_underlines(blank), scan, matrix, (x, y))
        else:
            result = _local_box(ink, scan, matrix, slots, (x, y))
        if result:
            regions[fid] = result
    # Two different field IDs mapped to the same printed opening are ambiguous.
    duplicates = set()
    seen = {}
    for fid, (_, box) in regions.items():
        previous = seen.setdefault(tuple(box), fid)
        if previous != fid:
            duplicates.update((fid, previous))
    return {fid: region for fid, region in regions.items() if fid not in duplicates}

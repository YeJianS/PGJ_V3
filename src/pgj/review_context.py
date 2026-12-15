"""Display-only fallback. Match printed detail on this scan before showing a slot's surroundings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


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
def scan_slots(blank: Path, photo: Path, anchors: tuple) -> dict:
    """Map printed slots to this scan, independently of grades and answer values."""
    try:
        return _scan_slots(blank, photo, anchors)
    except (cv.error, OSError, ValueError):
        return {}


def _scan_slots(blank: Path, photo: Path, anchors: tuple) -> dict:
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

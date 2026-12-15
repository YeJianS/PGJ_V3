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

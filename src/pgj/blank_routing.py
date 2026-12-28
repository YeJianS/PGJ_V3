"""Route possible unwritten pages to a recoverable whole-page check, never a score."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from PIL import Image


def empty_frame(path: Path) -> bool:
    """Only a constant, light-coloured image can be discarded without losing a mark."""
    try:
        with Image.open(path) as image:
            if image.mode not in ("RGB", "L") or getattr(image, "n_frames", 1) != 1:
                return False
            return all(lo == hi and lo >= 220 for lo, hi in image.convert("RGB").getextrema())
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def approved_source(key: dict | None, photo_path: Callable[[str], Path]) -> bytes | None:
    """Never use a replaced, missing or unapproved source photo for visual checks."""
    if not key or key.get("status") != "teacher_approved":
        return None
    digest = key.get("blank_photo_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return None
    try:
        data = photo_path(digest).read_bytes()
    except OSError:
        return None
    return data if hashlib.sha256(data).hexdigest() == digest else None


def _page_features(photo: bytes):
    import cv2 as cv
    import numpy as np

    gray = cv.imdecode(np.frombuffer(photo, dtype="uint8"), cv.IMREAD_GRAYSCALE)
    if gray is None or min(gray.shape) < 550:
        return None
    gray = cv.resize(gray, (1000, 1500), interpolation=cv.INTER_AREA)
    points, descriptors = cv.ORB_create(nfeatures=2200).detectAndCompute(gray, None)
    if descriptors is None or len(points) < 150:
        return None
    contrast = cv.subtract(cv.GaussianBlur(gray, (21, 21), 0), gray)
    return contrast, np.float32([p.pt for p in points]), descriptors


# Only approved, content-addressed source pages can be reused across scans.
_source_features = lru_cache(maxsize=4)(_page_features)


def matches_blank_layout(blank: bytes, photo: bytes) -> bool | None:
    """Verify whether a filled homework photo shares the same printed page layout as an approved blank source.

    Returns True when the printed layout matches, False when it clearly does not match,
    and None when visual registration is unavailable (e.g. missing cv2/numpy or tiny synthetic image).
    """
    try:
        import cv2 as cv
        import numpy as np
    except ImportError:
        return None
    try:
        reference = _source_features(blank)
        scan = _page_features(photo)
    except Exception:
        return None
    if reference is None or scan is None:
        return None
    ref, a, left = reference
    image, b, right = scan
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(left, right, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 35:
        return False
    src = a[[m.queryIdx for m in good]]
    dst = b[[m.trainIdx for m in good]]
    matrix, mask = cv.findHomography(src, dst, cv.RANSAC, 10)
    if matrix is None or not np.isfinite(matrix).all() or mask is None or mask.sum() < max(35, len(good) * 0.45):
        return False
    support = src[mask.ravel() > 0]
    corners = np.float32([[0, 0], [0, 1500], [1000, 0], [1000, 1500]])
    mapped = cv.perspectiveTransform(corners[None], matrix)[0]
    if (np.ptp(support, axis=0) < [420, 620]).any() or np.abs(mapped - corners).max() > 220:
        return False
    aligned = cv.warpPerspective(image, matrix, (1000, 1500), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    body = np.s_[45:1455, 30:970]
    neighborhood = np.ones((11, 11), np.uint8)
    present = cv.dilate((aligned > 16).astype("uint8"), neighborhood)
    printed = ref[body] > 32
    printed_count = int(np.count_nonzero(printed))
    if printed_count == 0:
        return None
    return bool(np.count_nonzero(printed & (present[body] > 0)) >= 0.85 * printed_count)


def _matches_empty_source(blank: bytes, photo: bytes) -> bool:
    """Require the same printed layout and no substantial added stroke anywhere in the body.

    This is a veto on an early skip. Never locate an answer or grade from this comparison.
    """
    import cv2 as cv
    import numpy as np

    reference = _source_features(blank)
    scan = _page_features(photo)
    if reference is None or scan is None:
        return False
    ref, a, left = reference
    image, b, right = scan
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(left, right, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 50:
        return False
    src = a[[m.queryIdx for m in good]]
    dst = b[[m.trainIdx for m in good]]
    matrix, mask = cv.findHomography(src, dst, cv.RANSAC, 10)
    if matrix is None or not np.isfinite(matrix).all() or mask.sum() < max(50, len(good) * 0.5):
        return False
    support = src[mask.ravel() > 0]
    corners = np.float32([[0, 0], [0, 1500], [1000, 0], [1000, 1500]])
    mapped = cv.perspectiveTransform(corners[None], matrix)[0]
    if (np.ptp(support, axis=0) < [500, 750]).any() or np.abs(mapped - corners).max() > 160:
        return False
    aligned = cv.warpPerspective(image, matrix, (1000, 1500), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

    # Correct gradual page curl. A single stroke must not move the surrounding print.
    grid = np.float32(np.mgrid[0:1500:30, 0:1000:30][::-1].transpose(1, 2, 0))
    points = grid.reshape((-1, 2)).copy()
    tracks, status, _ = cv.calcOpticalFlowPyrLK(ref, aligned, points, None, winSize=(59, 59), maxLevel=2)
    delta = tracks - points
    delta[(status.ravel() == 0) | (np.linalg.norm(delta, axis=1) > 30)] = 0
    smooth = cv.GaussianBlur(delta.reshape(grid.shape), (5, 5), 1.2)
    coords = cv.resize(smooth, (1000, 1500), interpolation=cv.INTER_LINEAR)
    coords[:, :, 0] += np.arange(1000)
    coords[:, :, 1] += np.arange(1500)[:, None]
    aligned = cv.remap(aligned, coords, None, cv.INTER_LINEAR)

    # Ignore the outer 3% paper edge, not the spaces between or below exercises.
    body = np.s_[45:1455, 30:970]
    neighborhood = np.ones((11, 11), np.uint8)
    present = cv.dilate((aligned > 16).astype("uint8"), neighborhood)
    printed = ref[body] > 32
    if np.count_nonzero(printed & (present[body] > 0)) < 0.96 * np.count_nonzero(printed):
        return False
    printed_area = cv.dilate((ref > 14).astype("uint8"), neighborhood)
    extra = ((aligned[body] > 18) & (printed_area[body] == 0)).astype("uint8")
    extra = cv.morphologyEx(extra, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    areas = cv.connectedComponentsWithStats(extra)[2][1:, cv.CC_STAT_AREA]
    # A single pencil stroke or a cluster of short strokes is enough to keep grading.
    return bool(areas.max(initial=0) < 25 and areas[areas >= 6].sum() < 100)


def precheck_blank(header: dict, photo: Path, key: dict | None, blank_photo: bytes | None) -> bool:
    """A template alone cannot tell if a student has written on an assignment."""
    if header.get("student_mark_seen") or header.get("already_teacher_marked") or header.get("has_blue_star"):
        return False
    if header.get("is_blank_unwritten") is not True and header.get("student_mark_seen") is not False:
        return False
    if key and key.get("status") == "teacher_approved":
        # A source can contain drawings of its own. Leave all supported drawing
        # questions to the drawing screen even if the student drew the same lines.
        try:
            from .line_segments import screen_line_segments
        except ImportError:
            return False
        if screen_line_segments(b"", key):
            return False
    if not key or key.get("status") != "teacher_approved" or not key.get("blank_photo_sha256"):
        # Unmatched pages used to be deleted on a single affirmative precheck. Retain
        # those photos in the recoverable queue instead, even before the key exists.
        return header.get("is_blank_unwritten") is True
    if not blank_photo:
        return False
    try:
        image = photo.read_bytes()
        return blank_photo != image and _matches_empty_source(blank_photo, image)
    except Exception:
        # A missing optional image dependency or bad registration cannot suppress work.
        return False


def blank_review_reason(run: dict) -> str | None:
    """Group explicit, unanimous blanks. A failed or ambiguous read is never a blank."""
    records = run.get("records")
    if not records or run.get("scope") != "objective" or run.get("drawing_screen"):
        return None
    if not all(
        r.get("verdict") == "uncertain" and r.get("reason") == "required_blank"
        and r.get("status") == "blank" and r.get("literal") == ""
        for r in records.values()
    ):
        return None
    frozen = run.get("frozen_inputs", {})
    readers = set(frozen.get("model", []))
    if len(readers) != 3 or not all(readers) or run.get("totals", {}).get("failed_calls"):
        return None
    votes = {fid: set() for fid in records}
    returned = {fid: set() for fid in records}
    for call in run.get("calls", {}).get("objective", []):
        readings = call.get("readings", {})
        if "error" in call or call.get("superseded") or set(readings) != set(call.get("field_ids", [])):
            return None
        for fid, r in readings.items():
            if fid not in votes or r.get("status") != "blank" or r.get("literal") != "" or r.get("correction"):
                return None
            if call.get("view") in ("page", "sum", "equation", "written_equation"):
                model = call.get("model")
                if call.get("image_sha256") != frozen.get("photo_sha256") or model in votes[fid]:
                    return None
                votes[fid].add(model)
                returned[fid].add(call.get("returned_model") or model)
    if any(v != readers or len(returned[fid]) != 3 for fid, v in votes.items()):
        return None
    omitted = len(run.get("excluded_fields", [])) + len(run.get("ungraded_actions", []))
    extra = f"，另有 {omitted} 项未批" if omitted else ""
    return f"三路读图均未见 {len(records)} 个可批位置有作答{extra}，请核对整页"

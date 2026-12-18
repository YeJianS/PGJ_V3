"""Conservative visual checks for groups of ruler-drawn segments.

These are teacher hints only. Image pixels do not establish a physical scale.
The answer-key photo can itself contain drawings, so we use only its printed
instructions as alignment landmarks, never its lines as reference answers.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import unicodedata
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


_HEIGHT = 1800
_UNIT = r"([0-9]+(?:\.[0-9]+)?)(厘米|毫米|cm|mm)"
_DIRECT = re.compile(rf"画(?:出)?(?:一条)?(?:长)?{_UNIT}(?:长)?的线段")
_DIFFERENCE = re.compile(rf"画(?:出)?(?:一条)?比{_UNIT}([长短]){_UNIT}的线段")


def _cm(n: str, unit: str) -> float:
    return float(n) / (10 if unit in ("毫米", "mm") else 1)


def _specified_length(label: str) -> float | None:
    if not isinstance(label, str):
        return None
    text = "".join(unicodedata.normalize("NFKC", label).lower().split())
    text = re.sub(r"^\([0-9]+\)", "", text).rstrip("。.")
    if m := _DIRECT.fullmatch(text):
        value = _cm(*m.groups())
    elif m := _DIFFERENCE.fullmatch(text):
        n, u, direction, delta, v = m.groups()
        value = _cm(n, u) + (1 if direction == "长" else -1) * _cm(delta, v)
    else:
        return None
    return round(value, 4) if 0.1 <= value <= 30 else None


def _gray(photo: bytes) -> tuple[np.ndarray, float] | None:
    with Image.open(io.BytesIO(photo)) as original:
        image = ImageOps.exif_transpose(original)
        if image.height < 600 or not 0.4 <= image.width / image.height <= 1.25:
            return None
        w = round(image.width * _HEIGHT / image.height)
        gray = cv.resize(np.asarray(image.convert("L")), (w, _HEIGHT), interpolation=cv.INTER_AREA)
        return gray, image.height / _HEIGHT


@dataclass(frozen=True)
class _Row:
    x: int
    y: int
    w: int
    h: int

    @property
    def bottom(self) -> int:
        return self.y + self.h


def _printed_rows(page: np.ndarray) -> list[_Row]:
    """Dense high-contrast text bands on the source photo, ignoring edge shadows."""
    mask = cv.adaptiveThreshold(
        page, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 45, 64
    )
    w = page.shape[1]
    mask[:, : w // 25] = mask[:, -w // 25 :] = 0
    active = (np.count_nonzero(mask, axis=1) > 0.012 * w).astype("uint8")
    active = cv.morphologyEx(active, cv.MORPH_CLOSE, np.ones((6, 1), np.uint8))
    rows = []
    for y, end in np.flatnonzero(np.diff(np.r_[0, active.ravel(), 0])).reshape(-1, 2).tolist():
        if end - y < 13:
            continue
        xs = np.flatnonzero(np.count_nonzero(mask[y:end], axis=0) >= 2)
        if len(xs):
            rows.append(_Row(int(xs[0]), y, int(xs[-1] - xs[0] + 1), end - y))
    return rows


def _instructions(page: np.ndarray, fields: list[dict]) -> list[_Row] | None:
    """Require a unique stack of prompts ending in the same printed '线段'."""
    rows = _printed_rows(page)
    count = len(fields)
    widths = []
    for f in fields:
        label = str(f.get("question_text") or "").strip() or f["prompt_label"]
        widths.append(sum(0.5 if c.isascii() else 1 for c in label if not c.isspace()))

    matches = []
    for i in range(len(rows) - count + 1):
        group = rows[i : i + count]
        h = float(np.median([r.h for r in group]))
        pitch = [r.w / n for r, n in zip(group, widths)]
        if min(pitch) < 0.65 * h or max(pitch) > 1.6 * h or max(pitch) > min(pitch) * 1.2:
            continue
        if any(r.w < 5 * h or abs(r.h - h) > h * 0.35 for r in group):
            continue
        if any(
            abs(a.x - b.x) > 2 * h or not 3.5 * h < b.y - a.y < 12 * h
            for a, b in zip(group, group[1:])
        ):
            continue
        # Do not let the last search region spill into the following question.
        limit = rows[i + count].y if i + count < len(rows) else len(page)
        if limit - group[-1].bottom < 2.5 * h:
            continue
        endings = [
            cv.resize(
                page[max(r.y - 4, 0) : r.bottom + 4, r.x + r.w - 3 * r.h : r.x + r.w],
                (108, 44),
            )
            for r in group
        ]
        if all(
            cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0] >= 0.45
            for a, b in zip(endings, endings[1:])
        ):
            step = round(float(np.median(np.diff([r.y for r in group]))))
            matches.append([*group, _Row(0, min(limit, group[-1].y + step), 0, 0)])
    return matches[0] if len(matches) == 1 else None


def _registration(source: np.ndarray, page: np.ndarray, rows: list[_Row]) -> np.ndarray | None:
    """Fit one local affine transform using features from every printed prompt."""
    top = max(0, rows[0].y - _HEIGHT // 12)
    end = rows[-1].bottom + _HEIGHT // 12
    mask = np.zeros_like(source)
    for r in rows:
        mask[r.y : r.bottom, r.x : r.x + r.w] = 255
    orb = cv.ORB_create(2000, nlevels=4, edgeThreshold=15)
    a, left = orb.detectAndCompute(source[top:end], mask[top:end])
    b, right = orb.detectAndCompute(page[top:end], None)
    if left is None or right is None or len(right) < 2:
        return None
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(left, right, k=2)
    good = [m for m, alt in pairs if m.distance < 0.73 * alt.distance]
    if len(good) < 20:
        return None
    x = np.float32([a[m.queryIdx].pt for m in good]) + (0, top)
    y = np.float32([b[m.trainIdx].pt for m in good]) + (0, top)
    matrix, inliers = cv.estimateAffine2D(x, y, ransacReprojThreshold=5)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    if np.max(np.abs(matrix[:, :2] - np.eye(2))) > 0.2:
        return None
    valid = x[inliers.ravel().astype(bool)]
    for r in rows:
        pts = valid[(valid[:, 1] >= r.y) & (valid[:, 1] <= r.bottom), 0]
        if len(pts) < 8 or np.ptp(pts) < r.w * 0.25:
            return None
    return matrix


def _stroke(area: np.ndarray, em: int) -> tuple[int, int, int, int] | None:
    """A connected stroke with a straight, near-horizontal core across its span."""
    ink = cv.adaptiveThreshold(
        area, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 41, 18
    )
    closed = cv.morphologyEx(ink, cv.MORPH_CLOSE, np.ones((3, 6), np.uint8))
    _, labels, boxes, _ = cv.connectedComponentsWithStats(closed)
    found = []
    for index, (x, y, w, h, _) in enumerate(boxes[1:].tolist(), 1):
        if w < 2 * em or w < 1.4 * h or x == 0 or x + w == area.shape[1]:
            continue
        # Closing links faint gaps for grouping, but only real ink supports a line.
        part = (labels[y : y + h, x : x + w] == index) & (ink[y : y + h, x : x + w] != 0)
        edges = cv.HoughLinesP(
            part.astype("uint8"), 1, np.pi / 360, threshold=em,
            minLineLength=max(1.5 * em, min(0.45 * w, 3 * em)), maxLineGap=2,
        )
        if edges is None:
            continue
        yy, xx = np.nonzero(part)
        for x1, y1, x2, y2 in edges[:, 0].tolist():
            if abs(x2 - x1) <= 2 * abs(y2 - y1):
                continue
            slope = (y2 - y1) / (x2 - x1)
            near = np.abs(yy - y1 - slope * (xx - x1)) <= max(3, w * 0.04)
            if len(np.unique(xx[near])) >= 0.9 * w:
                start, end = int(np.min(xx[near])), int(np.max(xx[near]))
                found.append((
                    x + start, y + y1 + round((start - x1) * slope),
                    x + end, y + y1 + round((end - x1) * slope),
                ))
                break
    if not found:
        return None
    # A second substantial stroke is ambiguous. A short remnant of a retraced
    # line lying along the measured stroke does not change its endpoints.
    found.sort(key=lambda line: line[2] - line[0], reverse=True)
    x1, y1, x2, y2 = found[0]
    for left, top, right, bottom in found[1:]:
        if right - left > (x2 - x1) / 4 or left < x1 or right > x2 + em / 4:
            return None
        for x, y in ((left, top), (right, bottom)):
            if abs(y - y1 - (x - x1) * (y2 - y1) / (x2 - x1)) > em / 3:
                return None
    return found[0]


def _screen(source: np.ndarray, page: np.ndarray, fields: list[dict], hints: dict, scale: float) -> None:
    layout = _instructions(source, fields)
    if not layout:
        return
    matrix = _registration(source, page, layout[:-1])
    if matrix is None:
        return
    aligned = cv.warpAffine(
        page, matrix, source.shape[::-1],
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE,
    )
    lengths = []
    for f, row, after in zip(fields, layout, layout[1:]):
        hint = hints[f["field_id"]]
        x, right = source.shape[1] // 25, source.shape[1] * 24 // 25
        y, end = row.bottom + row.h // 6, after.y - row.h // 6
        line = _stroke(aligned[y:end, x:right], row.h)
        # Show the stroke and nearby label. If no single stroke can be isolated,
        # retain the entire writing band, including any faint or erased marks.
        left = max(x, x + line[0] - 2 * row.h) if line else x
        stop = min(right, x + line[2] + 2 * row.h) if line else right
        # Labels are sometimes written against the bottom of the printed row.
        # Keep that margin in the teacher crop, outside the measurement region.
        top = row.bottom - row.h // 3
        corners = np.array([[u, v, 1] for u in (left, stop) for v in (top, end)]) @ matrix.T
        points = corners / page.shape[::-1]
        hint["evidence_box"] = np.clip(np.r_[points.min(0), points.max(0)], 0, 1).round(5).tolist()
        if not line:
            hint["reason"] = "未检出唯一清晰线段，请核对是否漏画、笔迹过淡或有多条线。"
            continue
        x1, y1, x2, y2 = line
        dx, dy = matrix[:, :2] @ (x2 - x1, y2 - y1)
        length = math.hypot(dx, dy) * scale
        hint["length_px"] = round(length, 1)
        hint["reason"] = "同题缺少完整参照，请核对实际长度。"
        lengths.append(length / hint["target_cm"])
    if len(lengths) != len(fields):
        return
    # A relative discrepancy can implicate either line. Without a calibrated
    # ruler it is not possible to determine which one (or both) is too long.
    consistent = min(lengths) >= max(lengths) * 0.9
    for f in fields:
        hint = hints[f["field_id"]]
        if consistent:
            hint.update(status="consistent", reason="同题线段比例相近，实际长度、端点及标注未核。")
        else:
            hint["reason"] = f"同题线段比例有疑问，本条要求 {hint['target_cm']:g} 厘米，请用直尺一起核对。"


def screen_line_segments(
    photo: bytes, answer_key: dict, *, blank_photo: bytes | None = None
) -> dict[str, dict]:
    """Return field-level screening hints, never grades or teacher decisions.

    evidence_box is [left, top, right, bottom] in normalized coordinates of the
    EXIF-oriented student page. length_px refers to that page at native size.
    A 'consistent' ratio cannot rule out a common scale error or wrong labels.
    """
    if answer_key.get("status") != "teacher_approved":
        return {}
    allowed = {
        r["field_ids"][0] for r in answer_key.get("rules", [])
        if r.get("kind") == "open_question" and len(r.get("field_ids", [])) == 1
    }
    hints = {}
    groups = []
    for q in answer_key.get("questions", []):
        fields = q.get("fields", [])
        current = []
        for f in fields:
            fid = f.get("field_id")
            target = _specified_length(f.get("prompt_label") or "")
            if fid not in allowed or target is None:
                continue
            text_target = _specified_length(f.get("question_text") or "")
            if text_target is None or text_target == target:
                current.append(f)
            hints[fid] = {
                "status": "review", "reason": "缺少可靠的同题比例或作图位置，请核对原图。",
                "length_px": None, "target_cm": target, "evidence_box": None,
            }
        if len(current) == len(fields) >= 2 and q.get("layout_cols", 1) == 1:
            groups.append(fields)
    if len(groups) != 1 or not blank_photo:
        return hints
    if hashlib.sha256(blank_photo).hexdigest() != answer_key.get("blank_photo_sha256"):
        return hints
    try:
        source, page = _gray(blank_photo), _gray(photo)
        if source is None or page is None:
            return hints
        _screen(source[0], page[0], groups[0], hints, page[1])
    except (cv.error, OSError, ValueError, Image.DecompressionBombError):
        # This optional hint must not prevent grading unrelated objective items.
        return hints
    return hints

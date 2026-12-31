"""Opt-in verification of the front, left-hand blue number stamp on a bound spread."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image


def read_band(path: Path):
    import numpy as np

    with Image.open(path) as im:
        im.thumbnail((800, 1400))
        return np.array(im.crop((0, 0, im.width, int(im.height * .20))).convert("RGB"))


def components(band, contrast=23, *, max_width=47):
    import cv2
    import numpy as np

    red, green, blue = cv2.split(band.astype("int16"))
    mask = ((blue - red > contrast) & (blue - green > contrast // 4) & (red < 215)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 3), "uint8"))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats
                   if x < 295 and y < 145 and 24 < h < 63 and 6 < w < max_width and area > 100)
    return mask, boxes


def glyph(mask, box):
    import cv2

    x, y, w, h = box
    return cv2.resize(mask[y:y+h, x:x+w].astype("float32"), (20, 30), interpolation=cv2.INTER_AREA)


def _match_digits(letters, templates):
    import numpy as np

    error, confidence, number = 0.0, 1.0, ""
    for letter in letters:
        distances = np.mean((templates - letter) ** 2, axis=(1, 2))
        best, runner = np.argsort(distances)[:2]
        error = max(error, distances[best])
        confidence = min(confidence, distances[runner] - distances[best])
        number += str(best)
    if error > .18 or confidence < .035:
        return None
    return number, error, confidence


def _touches_edge(mask, box):
    x, y, w, h = box
    return x <= 1 or y <= 1 or x + w >= mask.shape[1] - 1 or y + h >= mask.shape[0] - 1


def candidate(band, templates, contrast, *, require_complete=False):
    mask, boxes = components(band, contrast)
    if len(boxes) != 2 or (require_complete and any(_touches_edge(mask, b) for b in boxes)):
        return None
    x0, y0, w0, h0 = boxes[0]
    x, y, w, h = boxes[1]
    if not 14 <= x - x0 <= 65 or abs(y - y0) > 15 or abs(h - h0) > 15:
        return None
    match = _match_digits((glyph(mask, box) for box in boxes), templates)
    if match is None:
        return None
    number, _, confidence = match
    # Do not silently default a class when handwriting follows the stamp.
    area = band[max(0, y-10):y+h+35, x+w+5:x+w+235].astype("int16")
    hi, lo = area.max(axis=2), area.min(axis=2)
    has_text = ((hi - lo < 38) & (hi < 145) & (lo > 30)).sum() > 200
    return number, bool(has_text), confidence


def _pair_vote(band, templates, contrast):
    """Try a shared baseline when adjoining digits touch or one stroke breaks."""
    import cv2

    mask, boxes = components(band, contrast, max_width=95)
    if len(boxes) not in (1, 2):
        return None
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    w = max(b[0] + b[2] for b in boxes) - x
    h = max(b[1] + b[3] for b in boxes) - y
    if _touches_edge(mask, (x, y, w, h)):
        return None
    if not 32 <= h <= 60 or not .95 <= w / h <= 2.15:
        return None
    # Split only in a low-ink valley near the centre. Each half must contain
    # a full-height digit, not a fragment of a cropped or overwritten stamp.
    pair = mask[y:y+h, x:x+w]
    profile = pair.sum(axis=0)
    start = int(.32 * w)
    cut = start + int(profile[start:int(.68 * w)].argmin())
    if profile[cut] > .30 * h:
        return None
    letters = []
    for part in (pair[:, :cut], pair[:, cut:]):
        box = cv2.boundingRect(part)
        if box[3] < .80 * h or box[2] < .20 * h:
            return None
        letters.append(glyph(part, box))
    return _match_digits(letters, templates)


def _strong_vote(error, gap):
    return error <= .12 and gap >= .070


def _strong_pair(band, templates, *, back=False):
    # As with separated digits, a disagreement at any usable contrast vetoes
    # the match. Faint ink at the two lowest contrasts alone can be bleed-through.
    # The back must also have ink at the normal second-stamp threshold (23).
    high = (23, 32, 44) if back else (16, 23, 32, 44)
    low = (10, 13, 16) if back else (10, 13)
    votes = [v for threshold in high
             if (v := _pair_vote(band, templates, threshold))]
    if not votes:
        return None
    votes.extend(v for threshold in low if (v := _pair_vote(band, templates, threshold)))
    if len({v[0] for v in votes}) != 1:
        return None
    if sum(_strong_vote(error, gap) for _, error, gap in votes) < 2:
        return None
    return votes[0][0]


def _confirm_tilted_stamp(band, templates, number: str) -> bool | None:
    """Confirm the existing reading on two levelled glyphs. None means a conflict."""
    import math

    import cv2

    # A split can lack the two votes needed to supply a number while still
    # containing a strong counterexample. Do not lose it when levelling.
    for contrast in (10, 13, 16, 23, 32, 44):
        split = _pair_vote(band, templates, contrast)
        if split and split[0] != number and _strong_vote(*split[1:]):
            return None
    # Weak color levels may veto a conflict, but must never confirm a stamp.
    for contrast in (10, 13):
        vote = candidate(band, templates, contrast, require_complete=True)
        if vote and vote[0] != number:
            return None
    angles = []
    for contrast in (16, 23, 32, 44):
        mask, boxes = components(band, contrast, max_width=95)
        if len(boxes) != 2 or any(_touches_edge(mask, b) for b in boxes):
            continue
        (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes
        if (x1 + w1 >= x2 or not 14 <= x2 - x1 <= 65 or abs(y2 - y1) > 15 or max(w1, w2) >= 47
                or min(h1, h2) < 32 or max(h1, h2) > 60 or abs(h1 - h2) > 10):
            continue
        # Measure the tilt from the two centers, independently of the templates.
        dx = x2 + w2 / 2 - (x1 + w1 / 2)
        dy = y2 + h2 / 2 - (y1 + h1 / 2)
        angle = math.degrees(math.atan2(dy, dx))
        if not 3 <= abs(angle) <= 15:
            continue
        raw = _match_digits((glyph(mask, box) for box in boxes), templates)
        if not raw:
            continue
        if raw[0] != number:
            return None
        letters = []
        for left, top, width, height in boxes:
            tile = mask[top:top + height, left:left + width]
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
            matrix[:, 2] += 10
            upright = cv2.warpAffine(tile, matrix, (width + 20, height + 20), flags=cv2.INTER_NEAREST)
            letters.append(glyph(upright, cv2.boundingRect(upright)))
        match = _match_digits(letters, templates)
        if match:
            value, error, gap = match
            if value != number:
                return None
            if _strong_vote(error, gap):
                angles.append(angle)
    return len(angles) >= 2 and max(angles) - min(angles) <= 3


def _reject(diagnostics, reason, label="?"):
    if diagnostics is not None:
        diagnostics["reason"] = reason
    return label, None


def resolve(bands, readings, templates, classes, *, manual_label=None, fixed_side=False,
            diagnostics: dict[str, str] | None = None):
    """Return one (label, seat) pair. '?' blocks fallback to an unlabeled class."""
    import re

    if diagnostics is not None:
        diagnostics.pop("reason", None)
        diagnostics.pop("candidates", None)
    left = readings[0][1]
    # Without a corroborating front reading, require the full stamp and
    # at least one match above the two bleed-through contrasts.
    stamp_only = fixed_side and not re.fullmatch(r"[0-9]{1,2}", left or "")
    votes = [v for threshold in (16, 23, 32, 44)
             if (v := candidate(bands[0], templates, threshold, require_complete=stamp_only))]
    normal_count = len(votes)
    if len(votes) < 2:
        votes.extend(v for threshold in (10, 13)
                     if (v := candidate(bands[0], templates, threshold, require_complete=stamp_only)))
    candidates = {v[0] for v in votes}
    reliable = len(candidates) == 1
    number = votes[0][0] if reliable else None
    has_text = not votes or any(v[1] for v in votes)
    strong = reliable and (normal_count > 0 or not stamp_only) and sum(v[2] >= .070 for v in votes) >= 2
    labels = {label.strip().removesuffix("班") for label, _ in readings if label}
    label = next(iter(labels)) if len(labels) == 1 else None
    if strong and has_text and left in classes and len(left) == 3 and (
            not labels or label in (number, left)) and manual_label in (None, left):
        # A clear stamp and separate writing recover a class mistaken for a seat.
        label, left = left, number
    if manual_label is not None:
        # Only the class is fixed. Still require the front stamp and reject a second stamp.
        if manual_label not in classes:
            return _reject(diagnostics, "stamp_class")
        label = manual_label
        if fixed_side and not strong and (not votes or reliable):
            pair = _strong_pair(bands[0], templates)
            if pair and number and number != pair:
                return _reject(diagnostics, "stamp_ambiguous", label)
            if pair:
                number, strong = pair, True
            elif left in (None, "?") and len(bands) == 2 and normal_count >= 2:
                strong = _confirm_tilted_stamp(bands[0], templates, number)
                if strong is None:
                    return _reject(diagnostics, "stamp_ambiguous", label)
    elif label not in classes and (labels or has_text):
        return _reject(diagnostics, "stamp_class")
    if left in (None, "?") and strong:
        left = number
    if not number:
        # Show a bounded disagreement only to the teacher. Never rank or preselect these guesses.
        if (diagnostics is not None and fixed_side and manual_label and len(candidates) == 2
                and all(re.fullmatch(r"[0-9]{2}", c) for c in candidates)):
            diagnostics["candidates"] = "、".join(sorted(candidates))
        return _reject(diagnostics, "stamp_ambiguous" if votes else "stamp_missing", label)
    if left in (None, "?"):
        return _reject(diagnostics, "stamp_weak", label)
    if not re.fullmatch(r"[0-9]{1,2}", left) or left.zfill(2) != number:
        return _reject(diagnostics, "stamp_conflict", label)
    if len(bands) > 1:
        # A second strong blue header may be a different book. Faint reverse
        # ink alone cannot supply a student or override the verified left.
        for corner in (bands[1], bands[1][:, ::-1]):
            if len(components(corner)[1]) >= 2 or (fixed_side and _strong_pair(corner, templates, back=True)):
                return _reject(diagnostics, "stamp_second", label)
    return label, number


def for_device(
    store, device_id, headers, allowed_classes, *, manual_label=None, skipped_positions=frozenset(),
    diagnostics: dict[str, str] | None = None,
):
    """A configured scanner must never fall back to unverified page-level routing."""
    import logging

    if diagnostics is not None:
        diagnostics.pop("reason", None)
        diagnostics.pop("candidates", None)
    digest = hashlib.sha256(device_id.encode()).hexdigest()
    path = store.data_dir / "stamp-routing" / f"{digest}.json"
    if not path.is_file():
        return None
    try:
        import numpy as np

        config = json.loads(path.read_text(encoding="utf-8"))
        templates = np.asarray(config["digits"], dtype="float32")
        if templates.shape != (10, 30, 20) or not np.isfinite(templates).all():
            raise ValueError("Invalid stamp templates")
        classes = set(config["classes"]) & {c["name"] for c in allowed_classes}
        if not classes:
            return _reject(diagnostics, "stamp_class")
        if len(headers) not in (1, 2):
            return _reject(diagnostics, "stamp_incomplete")
        fixed_side = (manual_label is not None and [p for p, _, _ in headers] == [1, 2]
                      and skipped_positions in ({1}, {2}))
        readings = []
        for position, _, header in headers:
            if header:
                readings.append((header["class_label"], header["student_number"]))
            elif header is None and fixed_side and position in skipped_positions:
                # Layout filtering skipped the precheck, not the physical page.
                # Only a selected class can safely omit a possible handwritten label.
                # An unread front must pass the strong-stamp check in resolve().
                readings.append((None, None))
            else:
                return _reject(diagnostics, "stamp_incomplete")
        # Always inspect both images, including the skipped side for a second stamp.
        bands = [read_band(store.photo_path(sha)) for _, sha, _ in headers]
        label, seat = resolve(
            bands, readings, templates, classes, manual_label=manual_label, fixed_side=fixed_side,
            diagnostics=diagnostics,
        )
        if label is None:
            defaults = [c["name"] for c in allowed_classes if c.get("unlabeled_default")]
            if len(defaults) != 1 or defaults[0] not in classes:
                return _reject(diagnostics, "stamp_class")
            label = defaults[0]
        required = config.get("require_prefix", {}).get(label)
        if required:
            prefixes = {h["workbook_prefix"] for _, _, h in headers if h and h["workbook_prefix"]}
            if prefixes != {required}:
                return _reject(diagnostics, "stamp_prefix")
        return label, seat
    except Exception as exc:
        logging.error("Stamp verification unavailable (%s)", type(exc).__name__)
        return _reject(diagnostics, "stamp_unavailable")

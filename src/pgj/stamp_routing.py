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


def components(band, contrast=23):
    import cv2
    import numpy as np

    red, green, blue = cv2.split(band.astype("int16"))
    mask = ((blue - red > contrast) & (blue - green > contrast // 4) & (red < 215)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 3), "uint8"))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats
                   if x < 295 and y < 145 and 24 < h < 63 and 6 < w < 47 and area > 100)
    return mask, boxes


def glyph(mask, box):
    import cv2

    x, y, w, h = box
    return cv2.resize(mask[y:y+h, x:x+w].astype("float32"), (20, 30), interpolation=cv2.INTER_AREA)


def candidate(band, templates, contrast):
    import numpy as np

    mask, boxes = components(band, contrast)
    if len(boxes) != 2:
        return None
    x0, y0, w0, h0 = boxes[0]
    x, y, w, h = boxes[1]
    if not 14 <= x - x0 <= 65 or abs(y - y0) > 15 or abs(h - h0) > 15:
        return None
    confidence = 1.0
    number = ""
    for box in boxes:
        distances = np.mean((templates - glyph(mask, box)) ** 2, axis=(1, 2))
        best, runner = np.argsort(distances)[:2]
        if distances[best] > .18 or distances[runner] - distances[best] < .035:
            return None
        confidence = min(confidence, distances[runner] - distances[best])
        number += str(best)
    # Do not silently default a class when handwriting follows the stamp.
    area = band[max(0, y-10):y+h+35, x+w+5:x+w+235].astype("int16")
    hi, lo = area.max(axis=2), area.min(axis=2)
    has_text = ((hi - lo < 38) & (hi < 145) & (lo > 30)).sum() > 200
    return number, bool(has_text), confidence


def resolve(bands, readings, templates, classes, *, manual_label=None):
    """Return one (label, seat) pair. '?' blocks fallback to an unlabeled class."""
    import re

    votes = [v for threshold in (16, 23, 32, 44)
             if (v := candidate(bands[0], templates, threshold))]
    if len(votes) < 2:
        votes.extend(v for threshold in (10, 13)
                     if (v := candidate(bands[0], templates, threshold)))
    reliable = len({v[0] for v in votes}) == 1
    number = votes[0][0] if reliable else None
    has_text = not votes or any(v[1] for v in votes)
    strong = reliable and sum(v[2] >= .070 for v in votes) >= 2
    labels = {label.strip().removesuffix("班") for label, _ in readings if label}
    label = next(iter(labels)) if len(labels) == 1 else None
    left = readings[0][1]
    if strong and has_text and left in classes and len(left) == 3 and (
            not labels or label in (number, left)) and manual_label in (None, left):
        # A clear stamp and separate writing recover a class mistaken for a seat.
        label, left = left, number
    if manual_label is not None:
        # Only the class is fixed. Still require the front stamp and reject a second stamp.
        if manual_label not in classes:
            return "?", None
        label = manual_label
    elif label not in classes and (labels or has_text):
        return "?", None
    if left in (None, "?") and strong:
        left = number
    if not number or not left or not re.fullmatch(r"[0-9]{1,2}", left) or left.zfill(2) != number:
        return label, None
    if len(bands) > 1:
        # A second strong blue header may be a different book. Faint reverse
        # ink alone cannot supply a student or override the verified left.
        if any(len(components(corner)[1]) >= 2 for corner in (bands[1], bands[1][:, ::-1])):
            return label, None
    return label, number


def for_device(store, device_id, headers, allowed_classes, *, manual_label=None):
    """A configured scanner must never fall back to unverified page-level routing."""
    import logging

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
        if not classes or len(headers) not in (1, 2) or any(not h for _, _, h in headers):
            return "?", None
        bands = [read_band(store.photo_path(sha)) for _, sha, _ in headers]
        readings = [(h["class_label"], h["student_number"]) for _, _, h in headers]
        label, seat = resolve(bands, readings, templates, classes, manual_label=manual_label)
        if label is None:
            defaults = [c["name"] for c in allowed_classes if c.get("unlabeled_default")]
            if len(defaults) != 1 or defaults[0] not in classes:
                return "?", None
            label = defaults[0]
        required = config.get("require_prefix", {}).get(label)
        if required:
            prefixes = {h["workbook_prefix"] for _, _, h in headers if h["workbook_prefix"]}
            if prefixes != {required}:
                return "?", None
        return label, seat
    except Exception as exc:
        logging.error("Stamp verification unavailable (%s)", type(exc).__name__)
        return "?", None

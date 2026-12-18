"""Route local drawing evidence to teachers without inferring a physical scale."""

import logging
import math

SCREEN_VERSION = "line-segment-screen-v1"


def replay_drawing_reviews(run: dict, answer_key: dict) -> dict:
    """Rebuild only requests for review from frozen, non-scoring measurements."""
    screen = run.get("drawing_screen")
    if not screen:
        return {}
    if (screen.get("version") != SCREEN_VERSION
            or screen.get("photo_sha256") != run["frozen_inputs"]["photo_sha256"]
            or answer_key.get("status") != "teacher_approved"):
        raise ValueError("作图筛查记录与批阅输入不一致")
    rules = {fid: rule for rule in answer_key["rules"] for fid in rule["field_ids"]}
    records = {}
    for fid, item in screen["fields"].items():
        if fid not in rules or item["status"] not in {"review", "consistent"}:
            raise ValueError("作图筛查题位或状态无效")
        if item["status"] == "consistent":
            continue
        rule = rules[fid]
        rec = {
            "field_id": fid, "rule_id": rule["rule_id"], "kind": rule["kind"],
            "source": "drawing", "method": SCREEN_VERSION, "status": "unclear", "literal": "",
            "canonical_value": None, "verdict": "uncertain", "reason": "drawing_review",
            "review_note": item["reason"], "review_required": True, "required_blank": False,
            "knowledge_ids": rule.get("knowledge_ids", []), "competency_ids": rule.get("competency_ids", []),
            "error_category": None, "readings": [],
        }
        box = item.get("evidence_box")
        if box and len(box) == 4 and all(math.isfinite(v) and 0 <= v <= 1 for v in box):
            if box[0] < box[2] and box[1] < box[3]:
                rec.update(evidence_box=list(box), evidence_kind="drawing")
        records[fid] = rec
    return records


def add_drawing_reviews(run: dict, photo: bytes, answer_key: dict, *, blank_photo: bytes | None = None) -> None:
    """Never replace an existing grade or turn a screening pass into credit."""
    if not run.get("excluded_fields") or answer_key.get("status") != "teacher_approved":
        return
    from .line_segments import screen_line_segments

    try:
        measured = screen_line_segments(photo, answer_key, blank_photo=blank_photo)
        fields = {fid: measured[fid] for fid in run["excluded_fields"]
                  if fid in measured and fid not in run["records"]}
        if not fields:
            return
        screen = {"version": SCREEN_VERSION, "photo_sha256": run["frozen_inputs"]["photo_sha256"],
                  "fields": fields}
        requests = replay_drawing_reviews({**run, "drawing_screen": screen}, answer_key)
    except (OSError, TypeError, ValueError, KeyError, ArithmeticError) as exc:
        # A bad measurement must not discard already billed objective readings.
        logging.warning("Drawing screen unavailable (%s)", type(exc).__name__)
        return
    run["drawing_screen"] = screen
    run["records"].update(requests)
    run["excluded_fields"] = [fid for fid in run["excluded_fields"] if fid not in requests]

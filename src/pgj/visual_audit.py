"""Display-only visual audit module: question-level crop + highlighted exception focus box.

Strictly for teacher UI display; coordinates NEVER participate in grading.
"""

from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .vlm import VLMClient

LOCATOR_PROMPT_VERSION = "display-locator-v1"

LOCATOR_SYSTEM_PROMPT = (
    "你是小学数学作业图片的【显示区域定位助手】。\n"
    "给定一张学生作业照片、一道大题的说明以及该大题中需要教师复核的 1 个或多个目标空号，"
    "请返回在整张图片中的归一化坐标（整数范围 0 到 1000，格式为 [xmin, ymin, xmax, ymax]）：\n"
    "1. question_box: 整道大题（包含题干、表格、关联小问和全部学生手写内容）的外接框。\n"
    "2. focus_boxes: 每个目标空号对应的具体小题与学生手写位置的小框，便于在图上画红框提醒老师看哪里。\n"
    "仅输出合法 JSON：{\"question_box\": [xmin, ymin, xmax, ymax], \"focus_boxes\": {\"<field_id>\": [xmin, ymin, xmax, ymax]}}。"
)


def _clamp_box_1000(box: Any) -> list[int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    x0, y0, x1, y1 = (
        max(0, min(1000, vals[0])),
        max(0, min(1000, vals[1])),
        max(0, min(1000, vals[2])),
        max(0, min(1000, vals[3])),
    )
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def locate_question_and_exceptions(
    client: VLMClient,
    image_path: Path,
    *,
    question_id: str,
    question_title: str,
    targets: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ask VLM for display-only question_box and focus_boxes (0..1000 scale).

    Each item in `targets` has keys: field_id, prompt_label, literal.
    """
    target_lines = [
        f"- {t['field_id']}（位置/题面：{t.get('prompt_label') or '见大题'}，学生写的内容：{t.get('literal', '')!r}）"
        for t in targets
    ]
    user_text = (
        f"请定位大题 {question_id}（{question_title or '见图'}）的整体区域 question_box，"
        "以及以下待教师复核的目标空号在整张图中的精确位置 focus_boxes（0..1000 归一化坐标 [xmin, ymin, xmax, ymax]）：\n"
        + "\n".join(target_lines)
    )
    resp = client.call_json(
        system_prompt=LOCATOR_SYSTEM_PROMPT,
        user_text=user_text,
        image_bytes=image_path.read_bytes(),
        enable_thinking=False,
        temperature=0.0,
        max_tokens=1024,
    )
    parsed = resp.parsed_json
    q_box = _clamp_box_1000(parsed.get("question_box"))
    raw_focus = parsed.get("focus_boxes") if isinstance(parsed.get("focus_boxes"), dict) else {}
    focus_boxes: dict[str, list[int]] = {}
    for t in targets:
        fid = t["field_id"]
        cb = _clamp_box_1000(raw_focus.get(fid))
        if cb is not None:
            focus_boxes[fid] = cb

    meta = {
        "prompt_version": LOCATOR_PROMPT_VERSION,
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
    }
    return {"question_box": q_box, "focus_boxes": focus_boxes}, meta


def render_highlighted_question_crop(
    image_path: Path,
    *,
    question_box: list[int] | None,
    focus_boxes: dict[str, list[int]],
    pad_ratio: float = 0.04,
) -> bytes:
    """Render a question-level JPEG crop with prominent red highlight boxes on target fields."""
    with Image.open(image_path) as img:
        base = img.convert("RGBA")
        w, h = base.size

        if question_box is not None:
            qx0, qy0, qx1, qy1 = question_box
            # Ensure all focus boxes are inside the crop window
            for fb in focus_boxes.values():
                qx0 = min(qx0, fb[0])
                qy0 = min(qy0, fb[1])
                qx1 = max(qx1, fb[2])
                qy1 = max(qy1, fb[3])
            px0 = max(0, int((qx0 / 1000.0 - pad_ratio) * w))
            py0 = max(0, int((qy0 / 1000.0 - pad_ratio) * h))
            px1 = min(w, int((qx1 / 1000.0 + pad_ratio) * w))
            py1 = min(h, int((qy1 / 1000.0 + pad_ratio) * h))
        else:
            px0, py0, px1, py1 = 0, 0, w, h

        cropped = base.crop((px0, py0, px1, py1))
        cw, ch = cropped.size

        overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stroke = max(3, int(round(min(cw, ch) * 0.005)))

        for fid, fb in focus_boxes.items():
            fx0 = max(2, int(fb[0] / 1000.0 * w) - px0 - 6)
            fy0 = max(2, int(fb[1] / 1000.0 * h) - py0 - 6)
            fx1 = min(cw - 2, int(fb[2] / 1000.0 * w) - px0 + 6)
            fy1 = min(ch - 2, int(fb[3] / 1000.0 * h) - py0 + 6)
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            # Semi-transparent warm highlight fill + crisp red border
            draw.rectangle([fx0, fy0, fx1, fy1], fill=(255, 59, 48, 36), outline=(220, 38, 38, 240), width=stroke)
            # Small label badge at top-left of focus box
            tag_h = max(22, stroke * 6)
            tag_w = max(60, len(fid) * 10 + 14)
            ty0 = max(0, fy0 - tag_h)
            draw.rectangle([fx0, ty0, min(cw, fx0 + tag_w), ty0 + tag_h], fill=(220, 38, 38, 235))
            draw.text((fx0 + 6, ty0 + 4), fid, fill=(255, 255, 255, 255))

        composed = Image.alpha_composite(cropped, overlay).convert("RGB")
        buf = io.BytesIO()
        composed.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

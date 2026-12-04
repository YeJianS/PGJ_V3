"""Display-only visual audit module: tight question-level crop + state-colored highlight box.

Strictly for teacher UI display; coordinates NEVER participate in grading.
Colors reflect current verdict/review state:
  - correct   -> green
  - incorrect -> red
  - uncertain -> amber
"""

from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .vlm import VLMClient

LOCATOR_PROMPT_VERSION = "display-locator-v2"

LOCATOR_SYSTEM_PROMPT = (
    "你是小学数学作业图片的【局部题目显示定位助手】。\n"
    "给定一张学生作业照片、一道大题的自然中文描述以及该大题中需要教师复核的目标小题，"
    "请返回在整张图片中的归一化坐标（整数范围 0 到 1000，格式为 [xmin, ymin, xmax, ymax]）：\n"
    "1. question_box: 只框住这一道大题本身的紧凑区域（包含本题题干、表格和本题学生手写区，严禁把页面上其他无关大题框进来！）。\n"
    "2. focus_boxes: 每个目标空号对应的具体小题算式与学生手写答案的紧凑小框。\n"
    "仅输出合法 JSON：{\"question_box\": [xmin, ymin, xmax, ymax], \"focus_boxes\": {\"<field_id>\": [xmin, ymin, xmax, ymax]}}。"
)

STATE_COLORS: dict[str, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = {
    "correct": ((22, 163, 74, 22), (22, 163, 74, 240)),      # green
    "incorrect": ((220, 38, 38, 24), (220, 38, 38, 245)),    # red
    "uncertain": ((217, 119, 6, 26), (217, 119, 6, 245)),    # amber
}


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
    """Ask VLM for display-only question_box and focus_boxes (0..1000 scale)."""
    target_lines = [
        f"- {t['field_id']}（题面：{t.get('prompt_label') or '见本题'}，学生手写：{t.get('literal', '')!r}）"
        for t in targets
    ]
    q_desc = question_title or "目标大题"
    user_text = (
        f"请紧贴框出【{q_desc}】这一道大题的紧凑区域 question_box（不要包含其他大题），"
        "以及以下目标小题在整张图中的精确小框 focus_boxes（0..1000 归一化坐标 [xmin, ymin, xmax, ymax]）：\n"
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


def _tighten_question_box(
    question_box: list[int] | None,
    focus_boxes: dict[str, list[int]],
) -> list[int] | None:
    """Prevent accidental full-page crops when focus_boxes are known."""
    if not focus_boxes:
        return question_box
    f_x0 = min(fb[0] for fb in focus_boxes.values())
    f_y0 = min(fb[1] for fb in focus_boxes.values())
    f_x1 = max(fb[2] for fb in focus_boxes.values())
    f_y1 = max(fb[3] for fb in focus_boxes.values())

    # If question_box is missing or suspiciously tall (>62% of full page), tighten around focus boxes
    if question_box is None or (question_box[3] - question_box[1]) > 620:
        return [
            max(0, min(f_x0 - 120, 60)),
            max(0, f_y0 - 110),
            min(1000, max(f_x1 + 120, 940)),
            min(1000, f_y1 + 110),
        ]
    return [
        min(question_box[0], f_x0),
        min(question_box[1], f_y0),
        max(question_box[2], f_x1),
        max(question_box[3], f_y1),
    ]


def _build_focus_crop_box(
    focus_boxes: dict[str, list[int]],
    question_box: list[int] | None = None,
) -> list[int] | None:
    """Build a close-up crop box tightly centered on the target sub-question(s) with safe margin."""
    if not focus_boxes:
        return question_box
    f_x0 = min(fb[0] for fb in focus_boxes.values())
    f_y0 = min(fb[1] for fb in focus_boxes.values())
    f_x1 = max(fb[2] for fb in focus_boxes.values())
    f_y1 = max(fb[3] for fb in focus_boxes.values())
    fw = max(1, f_x1 - f_x0)
    fh = max(1, f_y1 - f_y0)

    pad_x = max(45, min(90, int(round(fw * 0.25))))
    pad_y = max(32, min(70, int(round(fh * 0.60))))

    cx0 = max(0, f_x0 - pad_x)
    cy0 = max(0, f_y0 - pad_y)
    cx1 = min(1000, f_x1 + pad_x)
    cy1 = min(1000, f_y1 + pad_y)

    # Softly clamp to question_box + small margin if available, without ever clipping focus_box
    if question_box is not None:
        safe = 18
        cx0 = max(cx0, min(f_x0 - safe, question_box[0] - 20))
        cy0 = max(cy0, min(f_y0 - safe, question_box[1] - 20))
        cx1 = min(cx1, max(f_x1 + safe, question_box[2] + 20))
        cy1 = min(cy1, max(f_y1 + safe, question_box[3] + 20))
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(1000, cx1), min(1000, cy1)

    return [cx0, cy0, cx1, cy1]


def render_highlighted_question_crop(
    image_path: Path,
    *,
    question_box: list[int] | None,
    focus_boxes: dict[str, list[int]],
    field_states: dict[str, str] | None = None,
    default_state: str = "incorrect",
    pad_ratio: float = 0.035,
    mode: str = "focus",
) -> bytes:
    """Render a JPEG crop with state-colored highlight boxes (no internal IDs).

    mode="focus": close-up crop around the specific target sub-question(s) so handwriting is large & legible.
    mode="question": full question-level crop for broader context.
    """
    use_focus_crop = mode == "focus" and bool(focus_boxes)
    crop_box = (
        _build_focus_crop_box(focus_boxes, question_box)
        if use_focus_crop
        else _tighten_question_box(question_box, focus_boxes)
    )
    eff_pad = 0.0 if use_focus_crop else pad_ratio

    with Image.open(image_path) as img:
        base = img.convert("RGBA")
        w, h = base.size

        if crop_box is not None:
            qx0, qy0, qx1, qy1 = crop_box
            px0 = max(0, int((qx0 / 1000.0 - eff_pad) * w))
            py0 = max(0, int((qy0 / 1000.0 - eff_pad) * h))
            px1 = min(w, int((qx1 / 1000.0 + eff_pad) * w))
            py1 = min(h, int((qy1 / 1000.0 + eff_pad) * h))
        else:
            px0, py0, px1, py1 = 0, 0, w, h

        cropped = base.crop((px0, py0, px1, py1))
        cw, ch = cropped.size

        overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stroke = (
            max(3, int(round(min(cw, ch) * 0.014)))
            if use_focus_crop
            else max(4, int(round(min(cw, ch) * 0.006)))
        )

        for fid, fb in focus_boxes.items():
            fx0 = max(2, int(fb[0] / 1000.0 * w) - px0 - 6)
            fy0 = max(2, int(fb[1] / 1000.0 * h) - py0 - 6)
            fx1 = min(cw - 2, int(fb[2] / 1000.0 * w) - px0 + 6)
            fy1 = min(ch - 2, int(fb[3] / 1000.0 * h) - py0 + 6)
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            st = (field_states or {}).get(fid, default_state)
            fill_rgba, border_rgba = STATE_COLORS.get(st, STATE_COLORS["incorrect"])
            draw.rectangle([fx0, fy0, fx1, fy1], fill=fill_rgba, outline=border_rgba, width=stroke)

        composed = Image.alpha_composite(cropped, overlay).convert("RGB")
        buf = io.BytesIO()
        composed.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

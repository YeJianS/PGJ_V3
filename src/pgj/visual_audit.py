"""Display-only visual audit module: tight question-level crop + state-colored highlight box.

Strictly for teacher UI display; coordinates NEVER participate in grading.
Colors reflect current verdict/review state:
  - correct   -> green
  - incorrect -> red
  - uncertain -> amber
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .canonical import normalize_text
from .drafter import _prepare_blank_image_bytes
from .vlm import VLMClient

LOCATOR_PROMPT_VERSION = "display-locator-v7"

LOCATOR_SYSTEM_PROMPT = (
    "你是小学数学作业图片的【局部题目显示定位助手】。\n"
    "给定一张学生作业照片、一道大题的题号与题干描述以及需要教师复核的目标小题，"
    "请先在图中精确定位该题的印刷题号和题干文字（严禁与页面上下其他题号混淆！），"
    "再返回在整张图片中的归一化坐标（整数范围 0 到 1000，左上角为 [0,0]，右下角为 [1000,1000]，严格按 [xmin, ymin, xmax, ymax] 顺序）：\n"
    "1. question_box: 框住这一道大题本身的完整区域（包含本题题号、题干、配图、表格和本题学生手写区，不要框进其他无关大题）。\n"
    "2. focus_boxes: 每个目标空号对应的具体小题算式/填空处与学生手写答案的小框（必须落在 question_box 内部）。\n"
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
    except (TypeError, ValueError, OverflowError):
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


def _locator_view(image_path: Path, boxes: dict[str, list[int]] | None = None) -> bytes:
    """Add reference marks on the original image plane, without margins or cropping."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    image.thumbnail((1400, 1800))
    w, h = image.size
    draw = ImageDraw.Draw(image)
    if boxes is None:
        # A coordinate ruler on both axes lets the reader ground each estimate in the photo.
        for value in range(50, 1000, 50):
            x, y = round(w * value / 1000), round(h * value / 1000)
            for iy in range(0, h, 12):
                draw.point((x, iy), fill="#008398")
            for ix in range(0, w, 12):
                draw.point((ix, y), fill="#008398")
            if value % 100 == 0:
                for iy in (0, h - 20):
                    draw.text((x, iy), str(value), fill="#005267", stroke_width=1, stroke_fill="white")
                for ix in (0, max(0, w - 25)):
                    draw.text((ix, y), str(value), fill="#005267", stroke_width=1, stroke_fill="white")
    else:
        for label, (left, top, right, bottom) in boxes.items():
            rectangle = (left * w / 1000, top * h / 1000, right * w / 1000, bottom * h / 1000)
            color = "#006eca" if label == "Q" else "#cc1166"
            draw.rectangle(rectangle, outline=color, width=max(2, round(w / 500)))
            draw.text((rectangle[0], max(0, rectangle[1] - 14)), label,
                      fill=color, stroke_width=1, stroke_fill="white")
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=92)
    return buf.getvalue()


_CROSS_MARKS = frozenset({"×", "✗", "✘", "✕", "✖", "x", "错", "不对", "否"})
_CHECK_MARKS = frozenset({"√", "✓", "✔", "对", "正确", "是"})
_WRAPPER_PUNCT_RE = re.compile(r"[\s()（）\[\]【】{}.,，。、:：;；'\"“”‘’]+")
_NUMBER_TOKEN_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _literal_signature(value: str) -> str:
    """Normalize a handwritten answer for display-crop verification across common symbol variants."""
    normalized = normalize_text(unicodedata.normalize("NFKC", value), math=True)
    compact = _WRAPPER_PUNCT_RE.sub("", normalized).casefold()
    if compact in _CROSS_MARKS:
        return "×"
    if compact in _CHECK_MARKS:
        return "√"
    return compact


def _crop_read_matches(observed: Any, expected: str) -> bool:
    """Verify that a crop read is consistent with the page transcription (blocks wrong-slot crops)."""
    exp = _literal_signature(expected)
    if not exp:
        return True
    if not isinstance(observed, str) or not _literal_signature(observed):
        # Short 1-2 char marks (e.g. ×, √, single digits) often read as null out of context;
        # keep the already verification-approved box. Longer answers with empty crop are rejected.
        return len(exp) <= 2
    # A short numerical answer must be one intact token. A printed unit is fine,
    # but a neighboring answer, a sign, a decimal point or an extra digit is not.
    number = unicodedata.normalize("NFKC", expected).strip()
    if re.fullmatch(r"[0-9]{1,3}", number):
        crop = unicodedata.normalize("NFKC", observed).strip()
        return bool(re.fullmatch(
            rf"[\(\[【]?\s*{number}\s*[\)\]】]?\s*(?:厘米|毫米|千米|米|分米|cm|mm|dm|km|m|元|角|分|个)?",
            crop, re.IGNORECASE,
        ))
    obs = _literal_signature(observed)
    if obs == exp:
        return True
    if (len(obs) >= 2 and obs in exp) or (len(exp) >= 2 and exp in obs):
        return True
    if max(len(obs), len(exp)) >= 3 and difflib.SequenceMatcher(None, obs, exp).ratio() >= 0.6:
        return True
    obs_nums = _NUMBER_TOKEN_RE.findall(obs)
    exp_nums = _NUMBER_TOKEN_RE.findall(exp)
    if obs_nums and exp_nums and obs_nums[-1] == exp_nums[-1] and len(obs_nums[-1]) >= 2:
        return True
    return False


def _confirm_crop_contents(client: VLMClient, photo: Path, boxes: dict[str, list[int]],
                           targets: list[dict[str, str]]) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Independently read pixels inside each proposed frame to reject obvious misalignments."""
    literals = {t["field_id"]: str(t.get("literal") or "").strip() for t in targets}
    verified = {}
    calls = {}
    with Image.open(photo) as image:
        w, h = image.size
        for fid, (x0, y0, x1, y1) in boxes.items():
            # Leave room for strokes at the edge of the original proposal.
            pad_x = max(12, (115 - (x1 - x0)) // 2)
            pad_y = max(7, (40 - (y1 - y0)) // 2)
            box = [max(0, x0 - pad_x), max(0, y0 - pad_y),
                   min(1000, x1 + pad_x), min(1000, y1 + pad_y)]
            expected = literals.get(fid, "")
            if not expected:
                # Blank/unanswered slot already passed whole-page visual verification.
                verified[fid] = box
                continue
            # Give the reader slightly wider context around the frame so short marks (×/√/digits) remain legible.
            read_pad_x = max(18, (135 - (x1 - x0)) // 2)
            read_pad_y = max(12, (54 - (y1 - y0)) // 2)
            read_box = [max(0, x0 - read_pad_x), max(0, y0 - read_pad_y),
                        min(1000, x1 + read_pad_x), min(1000, y1 + read_pad_y)]
            crop = image.crop((read_box[0] * w // 1000, read_box[1] * h // 1000,
                               (read_box[2] * w + 999) // 1000, (read_box[3] * h + 999) // 1000)).convert("RGB")
            if max(crop.size) < 320:
                scale = min(4, 320 / max(crop.size))
                crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
            crop.thumbnail((1200, 900))
            buf = io.BytesIO()
            crop.save(buf, "JPEG", quality=94)
            result = client.call_json(
                system_prompt=("只抄录截图内学生实际手写的答案（含打勾√、打叉×、单个数字、算式或文字），忽略印刷字。"
                               "只要有手写痕迹就照实写出，不要因字迹潦草或仅有一个符号而返回 null；"
                               "仅在图内完全没有学生手写笔迹时返回 null。不得编造。"),
                user_text='输出 {"literal":"原样手写内容"} 或 {"literal":null}。',
                image_bytes=buf.getvalue(), temperature=0.0, max_tokens=512,
            )
            literal = result.parsed_json.get("literal")
            matched = _crop_read_matches(literal, expected)
            calls[fid] = {
                "usage": asdict(result.usage),
                "input_sha256": result.input_sha256,
                "observed": literal,
                "matched": matched,
            }
            if matched:
                verified[fid] = box
    return verified, calls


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
        f"图中青色刻度表示整页的0到1000坐标。请按印刷题干定位【{question_id} {q_desc}】这一道大题的紧凑区域 question_box（不要包含其他大题），"
        "以及以下各空实际学生作答的精确小框（包括写到空外的作答，读不清可省略；转写可能错误） focus_boxes（0..1000 归一化坐标 [xmin, ymin, xmax, ymax]）：\n"
        + "\n".join(target_lines)
    )
    resp = client.call_json(
        system_prompt=LOCATOR_SYSTEM_PROMPT,
        user_text=user_text,
        image_bytes=_locator_view(image_path),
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

    if q_box and any(not (q_box[0] <= (b[0] + b[2]) / 2 <= q_box[2]
                          and q_box[1] <= (b[1] + b[3]) / 2 <= q_box[3]) for b in focus_boxes.values()):
        q_box = None
    meta = {
        "prompt_version": LOCATOR_PROMPT_VERSION,
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
    }
    if q_box or focus_boxes:
        labels = {f"F{i}": t for i, t in enumerate(targets, 1) if t["field_id"] in focus_boxes}
        overlay = {"Q": q_box} if q_box else {}
        overlay.update({label: focus_boxes[t["field_id"]] for label, t in labels.items()})
        check = client.call_json(
            system_prompt=(
                "你是作业截图质检员。检查图上实际画出的边框。蓝色Q框必须包含整道指定大题。"
                "粉色F框必须包住该小题指定空的实际作答或清晰可见的空位。"
                "框只碰到笔迹、漏掉部分答案、落到相邻行或另一个空，一律不合格。"
                "逐框核对边界与印刷上下文，看不清就判不合格。仅返回JSON。"
            ),
            user_text=(f"目标大题：{q_desc}。各框目标："
                       + json.dumps({label: t.get("prompt_label", "") for label, t in labels.items()}, ensure_ascii=False)
                       + '。输出 {"accepted":["Q","F1"]}，只列实际核对合格的标签。'),
            image_bytes=_locator_view(image_path, overlay),
            enable_thinking=False, temperature=0.0, max_tokens=512,
        )
        accepted = check.parsed_json.get("accepted")
        accepted = accepted if isinstance(accepted, list) else []
        q_box = q_box if "Q" in accepted else None
        focus_boxes = {t["field_id"]: focus_boxes[t["field_id"]]
                       for label, t in labels.items() if label in accepted}
        meta["verification"] = {"model": check.model, "usage": asdict(check.usage),
                                "input_sha256": check.input_sha256}
    if focus_boxes:
        focus_boxes, meta["crop_reads"] = _confirm_crop_contents(client, image_path, focus_boxes, targets)
    return {"question_box": q_box, "focus_boxes": focus_boxes}, meta


class ScanBoxCache:
    """Share a locator request between teacher crops and the polling classroom viewer."""

    def __init__(self, directory: Path, make_client: Callable[[], VLMClient]) -> None:
        self.directory = directory
        self.make_client = make_client
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scan-boxes")
        self.lock = threading.Lock()
        self.jobs: dict[Path, Future] = {}

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def get(self, photo: Path, submission_id: str, question_id: str, title: str,
            targets: list[dict[str, str]], *, wait: bool, cache_only: bool = False) -> dict[str, Any]:
        inputs = [LOCATOR_PROMPT_VERSION, photo.stem, question_id, title, targets]
        digest = hashlib.sha256(json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.directory / f"scan-{digest}.json"
        with self.lock:
            job = self.jobs.get(path)
            if job is None:
                if path.exists():
                    try:
                        cached = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        cached = {}
                    # A pending file can belong to another process or a billed, interrupted request.
                    return cached.get("boxes", {})
                if cache_only:
                    return {}
                try:
                    with path.open("x", encoding="utf-8") as marker:
                        marker.write('{"state":"pending"}')
                except FileExistsError:
                    if not wait:
                        return {}
                    # Another worker/process just started locating; wait briefly for result
                    for _ in range(40):
                        time.sleep(0.25)
                        try:
                            cached = json.loads(path.read_text(encoding="utf-8"))
                            if cached.get("state") != "pending":
                                return cached.get("boxes", {})
                        except (OSError, ValueError):
                            pass
                    return {}
                job = self.pool.submit(self._locate, path, photo, question_id, title, targets)
                self.jobs[path] = job
        return job.result() if wait or job.done() else {}

    def _locate(self, path: Path, photo: Path, qid: str, title: str, targets: list[dict[str, str]]) -> dict[str, Any]:
        try:
            try:
                boxes, meta = locate_question_and_exceptions(
                    self.make_client(), photo, question_id=qid, question_title=title, targets=targets,
                )
                if not boxes.get("question_box") and not boxes.get("focus_boxes"):
                    result = {"state": "failed", "error": "empty_boxes", "boxes": {}, "call": meta}
                else:
                    result = {"state": "complete", "boxes": boxes, "call": meta}
            except Exception as exc:
                # A timeout can still incur costs. Refreshing the screen must not resubmit it.
                boxes = {}
                result = {"state": "failed", "error": type(exc).__name__}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
            return boxes
        finally:
            with self.lock:
                self.jobs.pop(path, None)


class ReviewImageCache:
    """Derived JPEGs only. Locator results and billing markers have a separate lifetime."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        # Bound concurrent full-page decodes on the data server.
        self.locks = [threading.Lock() for _ in range(2)]
        self.next_cleanup = 0.0

    def expire_old_images(self) -> None:
        """Called from the serial warmup thread, never on the request path."""
        now = time.time()
        if now < self.next_cleanup:
            return
        self.next_cleanup = now + 86400
        for path in self.directory.glob("*/*"):
            if path.suffix not in {".jpg", ".tmp"}:
                continue
            try:
                if path.stat().st_mtime < now - 30 * 86400:
                    path.unlink(missing_ok=True)
            except OSError:
                continue

    def render(self, photo: Path, boxes: dict[str, Any], states: dict[str, str],
               field_id: str | None, mode: str) -> bytes:
        focus = boxes.get("focus_boxes") or {}
        if field_id:
            focus = {field_id: focus[field_id]} if field_id in focus else {}
        question = boxes.get("question_box")
        if not question and not focus:
            return photo.read_bytes()
        colors = {k: states.get(k, "incorrect") for k in focus}
        # Include only the colors actually drawn. Editing a sibling must not invalidate this crop.
        nearby = bool(boxes.get("nearby"))
        inputs = ["jpeg-v2", mode if focus else "question", question, focus, colors, nearby]
        orient = bool(boxes.get("exif_transposed"))
        if orient:
            inputs.append("exif-transposed")
        result_context = bool(boxes.get("result_context")) and mode == "focus"
        if result_context:
            inputs.append("result-context")
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        path = self.directory / photo.stem / (digest + ".jpg")
        with self.locks[int(digest[:2], 16) % len(self.locks)]:
            try:
                data = path.read_bytes()
                if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                    return data
            except OSError:
                pass
            data = render_highlighted_question_crop(
                photo, question_box=question, focus_boxes=focus, field_states=colors, mode=mode,
                exif_transposed=orient, nearby=nearby, result_context=result_context,
            )
            temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_bytes(data)
                temporary.replace(path)
                if not photo.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                # Read-only or full cache storage must not block review.
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return data


def _padded_bounds(box: list[int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return max(0, x0 - 6), max(0, y0 - 6), min(1000, x1 + 6), min(1000, y1 + 6)


def scan_region(box: list[int], scope: str) -> dict[str, Any]:
    left, top, right, bottom = _padded_bounds(box)
    return {"x": left / 1000, "y": top / 1000, "width": (right - left) / 1000,
            "height": (bottom - top) / 1000, "scope": scope}


def _build_focus_crop_box(
    focus_boxes: dict[str, list[int]],
    question_box: list[int] | None = None,
) -> list[int] | None:
    """Build a close-up crop box centered on the target sub-question(s) with generous safety margin."""
    if not focus_boxes:
        return question_box
    f_x0 = min(fb[0] for fb in focus_boxes.values())
    f_y0 = min(fb[1] for fb in focus_boxes.values())
    f_x1 = max(fb[2] for fb in focus_boxes.values())
    f_y1 = max(fb[3] for fb in focus_boxes.values())
    fw = max(1, f_x1 - f_x0)
    fh = max(1, f_y1 - f_y0)

    pad_x = max(70, min(130, int(round(fw * 0.30))))
    pad_y = max(85, min(150, int(round(fh * 1.10))))

    cx0 = max(0, f_x0 - pad_x)
    cy0 = max(0, f_y0 - pad_y)
    cx1 = min(1000, f_x1 + pad_x)
    cy1 = min(1000, f_y1 + pad_y)

    min_h = 200
    if (cy1 - cy0) < min_h:
        mid_y = (cy0 + cy1) // 2
        cy0 = max(0, mid_y - min_h // 2)
        cy1 = min(1000, cy0 + min_h)
        cy0 = max(0, cy1 - min_h)

    if question_box is not None:
        safe = 18
        cx0 = max(cx0, min(f_x0 - safe, question_box[0] - 20))
        cx1 = min(cx1, max(f_x1 + safe, question_box[2] + 20))
        cx0, cx1 = max(0, cx0), min(1000, cx1)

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
    exif_transposed: bool = False,
    nearby: bool = False,
    result_context: bool = False,
) -> bytes:
    """Render a JPEG crop with state-colored highlight boxes (no internal IDs).

    mode="focus": close-up crop around the specific target sub-question(s) so handwriting is large & legible.
    mode="question": full question-level crop for broader context.
    """
    use_focus_crop = mode == "focus" and bool(focus_boxes)
    crop_box = (
        _build_focus_crop_box(focus_boxes, question_box)
        if use_focus_crop
        else question_box
    )
    if use_focus_crop and result_context and crop_box:
        # A number after an equals sign needs the left-hand expression for review.
        crop_box[0] = max(0, min(b[0] for b in focus_boxes.values()) - 220)
        crop_box[2] = min(1000, max(b[2] for b in focus_boxes.values()) + 24)
    eff_pad = 0.0 if use_focus_crop else pad_ratio

    with Image.open(image_path) as img:
        # Objective detection works on upright pixels. Legacy locator coordinates use the stored raster.
        base = (ImageOps.exif_transpose(img) if exif_transposed else img).convert("RGBA")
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
            left, top, right, bottom = _padded_bounds(fb)
            fx0 = max(2, round(left * w / 1000) - px0)
            fy0 = max(2, round(top * h / 1000) - py0)
            fx1 = min(cw - 2, round(right * w / 1000) - px0)
            fy1 = min(ch - 2, round(bottom * h / 1000) - py0)
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            st = (field_states or {}).get(fid, default_state)
            fill_rgba, border_rgba = STATE_COLORS.get(st, STATE_COLORS["incorrect"])
            if nearby:
                dash = stroke * 3
                for y in (fy0, fy1):
                    for x in range(fx0, fx1, dash * 2):
                        draw.line((x, y, min(x + dash, fx1), y), fill=border_rgba, width=stroke)
                for x in (fx0, fx1):
                    for y in range(fy0, fy1, dash * 2):
                        draw.line((x, y, x, min(y + dash, fy1)), fill=border_rgba, width=stroke)
            else:
                draw.rectangle([fx0, fy0, fx1, fy1], fill=fill_rgba, outline=border_rgba, width=stroke)

        composed = Image.alpha_composite(cropped, overlay).convert("RGB")
        buf = io.BytesIO()
        composed.save(buf, format="JPEG", quality=90)
        return buf.getvalue()


BLANK_SLOT_LOCATOR_SYSTEM = (
    "你是小学数学作业本空白原页的【作答空位定位助手】（仅用于教师核对答案表时在原图上显示 q?_f? 对照标号，不参与判分）。\n"
    "给定一张空白作业页扫描图和本页各题的空号列表，请找出每个空号对应的印刷作答位置（如括号 ( )、方框、分数分子/分母空位、横线或大题空白作答区正中央），"
    "返回整张图上的归一化中心点坐标 [x, y]（整数范围 0 到 1000，左上角为 [0, 0]，右下角为 [1000, 1000]）。\n"
    "要求：坐标必须精确落在实际供学生写字的空白括号 ( )、方框或横线内部正中央，不要放在题号或题干文字上。\n"
    "注意：同一句话中有多个括号时，严格按从左到右、从上到下的阅读顺序依次对应各 field_id；分数先分子（上）后分母（下）。\n"
    "图形周围的空按图形名称和边的位置对应，不按空号顺序猜测；不确定的空省略。\n"
    "仅输出合法 JSON：{\"anchors\": {\"q1_f1\": [x, y], \"q1_f2\": [x, y], ...}}。"
)


def _clamp_point_1000(pt: Any) -> list[int] | None:
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        return None
    try:
        if len(pt) == 4:
            x = int(round((float(pt[0]) + float(pt[2])) / 2.0))
            y = int(round((float(pt[1]) + float(pt[3])) / 2.0))
        else:
            x = int(round(float(pt[0])))
            y = int(round(float(pt[1])))
    except (TypeError, ValueError):
        return None
    return [max(5, min(995, x)), max(5, min(995, y))]


def snap_blank_page_anchors(
    image_path: Path,
    answer_key: dict[str, Any],
    anchors: dict[str, list[int]],
    *,
    max_dy: int = 38,
    max_dx: int = 200,
) -> tuple[dict[str, list[int]], int]:
    """Snap VLM rough [x, y] anchors for short fill-in slots onto detected printed blanks.

    Uses the existing blank-page printed bracket/box detector in review_context so q?_f? pins
    land directly inside printed parentheses/boxes instead of drifting onto surrounding text.
    Falls back cleanly to the original anchors when cv2 is unavailable or no printed blank is near.
    """
    if not anchors or not image_path.is_file():
        return dict(anchors), 0

    rule_kind_by_fid = {
        fid: r.get("kind", "")
        for r in answer_key.get("rules", [])
        for fid in r.get("field_ids", [])
    }
    eligible_fids = [
        fid
        for fid in anchors
        if rule_kind_by_fid.get(fid, "integer") in ("integer", "choice")
    ]
    if not eligible_fids:
        return dict(anchors), 0

    try:
        from .review_context import _blank_slots

        _, raw_slots = _blank_slots(image_path)
    except Exception:
        return dict(anchors), 0

    if not raw_slots:
        return dict(anchors), 0

    # Convert detected (l, t, r, b) in 1000x1500 space into deduplicated 0..1000 centers
    centers: list[tuple[int, int]] = []
    for l, t, r, b in raw_slots:
        cx = max(5, min(995, int(round((l + r) / 2.0))))
        cy = max(5, min(995, int(round(((t + b) / 2.0) / 1.5))))
        if any(abs(cx - ox) <= 10 and abs(cy - oy) <= 10 for ox, oy in centers):
            continue
        centers.append((cx, cy))

    if not centers:
        return dict(anchors), 0

    # Weighted one-to-one matching prioritizing same-row alignment (vertical drift is rare)
    candidates: list[tuple[float, str, int]] = []
    for fid in eligible_fids:
        ax, ay = anchors[fid][0], anchors[fid][1]
        for s_idx, (cx, cy) in enumerate(centers):
            dy = abs(cy - ay)
            dx = abs(cx - ax)
            if dy <= max_dy and dx <= max_dx:
                candidates.append((dy * 6.0 + dx, fid, s_idx))

    candidates.sort(key=lambda item: item[0])
    assigned: dict[str, tuple[int, int]] = {}
    used_slots: set[int] = set()
    for _cost, fid, s_idx in candidates:
        if fid in assigned or s_idx in used_slots:
            continue
        assigned[fid] = centers[s_idx]
        used_slots.add(s_idx)

    # Prevent left-to-right crossing among anchors snapped onto the same printed line
    rows: list[list[str]] = []
    for fid in assigned:
        cy = assigned[fid][1]
        placed = False
        for row in rows:
            if abs(assigned[row[0]][1] - cy) <= 18:
                row.append(fid)
                placed = True
                break
        if not placed:
            rows.append([fid])
    for row in rows:
        if len(row) >= 2:
            fids_by_orig_x = sorted(row, key=lambda f: anchors[f][0])
            pts_by_cx = sorted((assigned[f] for f in row), key=lambda p: p[0])
            for fid, pt in zip(fids_by_orig_x, pts_by_cx, strict=True):
                assigned[fid] = pt

    snapped = dict(anchors)
    for fid, (cx, cy) in assigned.items():
        snapped[fid] = [cx, cy]
    return snapped, len(assigned)


def locate_blank_page_slots(
    client: VLMClient,
    image_path: Path,
    answer_key: dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Locate display-only [x, y] (0..1000) center anchors for each field_id on a blank workbook page."""
    lines: list[str] = []
    valid_fids: list[str] = []
    for q in answer_key.get("questions", []):
        qid = q.get("question_id", "")
        qtitle = (q.get("title") or "").strip()
        lines.append(f"【{qid}】{qtitle}")
        for f in q.get("fields", []):
            fid = str(f.get("field_id", "")).strip()
            if not fid:
                continue
            valid_fids.append(fid)
            label = (f.get("prompt_label") or f.get("question_text") or "").strip()
            tpl = (f.get("display_template") or "").strip()
            lines.append(f"  - {fid}: {label[:100]} {tpl[:80]}".rstrip())

    if not valid_fids:
        return {}, {}

    user_text = (
        f"请在这张第 {answer_key.get('page', '')} 页空白作业本图上，精确定位以下全部 {len(valid_fids)} 个作答空的中心坐标 [x, y]（0..1000）：\n"
        + "\n".join(lines)
    )
    resp = client.call_json(
        system_prompt=BLANK_SLOT_LOCATOR_SYSTEM,
        user_text=user_text,
        image_bytes=_prepare_blank_image_bytes(image_path),
        enable_thinking=False,
        temperature=0.0,
        max_tokens=2048,
    )
    parsed = resp.parsed_json
    raw_anchors = parsed.get("anchors") if isinstance(parsed.get("anchors"), dict) else parsed
    anchors: dict[str, list[int]] = {}
    if isinstance(raw_anchors, dict):
        for fid in valid_fids:
            pt = _clamp_point_1000(raw_anchors.get(fid))
            if pt is not None:
                anchors[fid] = pt

    anchors, snapped_count = snap_blank_page_anchors(image_path, answer_key, anchors)

    meta = {
        "model": resp.model,
        "input_sha256": resp.input_sha256,
        "usage": asdict(resp.usage),
        "snapped_count": snapped_count,
    }
    return anchors, meta

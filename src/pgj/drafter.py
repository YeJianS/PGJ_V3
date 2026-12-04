"""AI answer key drafter: blank workbook page -> pgj-v3-answer-key-v1 draft (always requires teacher review)."""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .answer_key import SCHEMA_VERSION, CurriculumCatalog, is_grade_two, validate_answer_key
from .vlm import VLMClient

DRAFTER_PROMPT_VERSION = "drafter-v2"

DRAFTER_SYSTEM_PROMPT = (
    "你是小学数学教研助手，负责把一张【空白作业本页面】起草为结构化答案表草稿（JSON）。\n"
    "严格遵守以下规则：\n"
    "1. 答案表与判分坐标完全解耦：绝对不要在 fields 中输出任何像素坐标或边界框。\n"
    "2. 完整还原原题文字与版式，便于教师对照原页直观核对：\n"
    "   - 为页面上的每一道大题分配简洁题号（q1, q2, ...），在 title 中写明原题大标题（如“1. 算一算，填一填。”），"
    "在 stem 中保留该大题的完整公共题干/情景说明（无则留空字符串），在 layout_cols 中写明口算/填空每行列数（通常 1~3）。\n"
    "   - 若某道大题带有插图、示意图、情景图或配图表格，仅在大题级可选提供 figure_box: [xmin, ymin, xmax, ymax]（0..1000 归一化坐标），"
    "用于系统自动裁剪原题配图并在界面中还原显示（不参与判分）。无插图则省略。\n"
    "   - 为每个学生需要作答的空分配唯一空号（如 q1_f1, q1_f2...），必须提供：\n"
    "     * prompt_label：简短纯文字题面（不含答案，如“9×4=”、“( )×9=54”）；\n"
    "     * display_template：原版式填空模板，用 {{slot}} 标记填空框位置（如“9×4={{slot}}”、“({{slot}})×9=54”、“三九（{{slot}}）”）；\n"
    "     * question_text：若是应用题/解答题或带独立小问文字，填写该小问的完整原题文字（如“(1) 王阿姨用A种盒子装满了9盒，共装了多少个？”）。\n"
    "3. 判法 kind 仅允许三种：\n"
    "   - integer：单格填写整数（口算、括号填数、填空数字），必须提供整数 expected 和简短 basis。\n"
    "   - choice：单格填写固定文字/符号/乘法口诀/选项（如“二十七”、“>”、“②”），必须提供 accepted 字符串数组和 basis。\n"
    "   - open_question：需要列式解答的应用题、开放填空或多空联合校验题，必须提供清晰完整的 basis（含标准算式、结果、必要单位及是否要求“每份数在前”）和布尔值 requires_solution。\n"
    "4. 必须从给定的课标词表中选择准确的 knowledge_ids 和 competency_ids（每条规则选 1-2 个最贴切的 ID，不得编造词表外的 ID）。\n"
    "5. 仅输出合法 JSON，顶层结构严格为：\n"
    "{\n"
    "  \"questions\": [{\"question_id\": \"q1\", \"title\": \"...\", \"stem\": \"...\", \"layout_cols\": 3, "
    "\"figure_box\": [xmin, ymin, xmax, ymax], "
    "\"fields\": [{\"field_id\": \"q1_f1\", \"prompt_label\": \"...\", \"display_template\": \"9×4={{slot}}\", \"question_text\": \"\", \"slot_kind\": \"integer|choice|open_question\"}]}],\n"
    "  \"rules\": [{\"rule_id\": \"r1\", \"field_ids\": [\"q1_f1\"], \"kind\": \"integer|choice|open_question\", "
    "\"expected\": 18, \"accepted\": [...], \"basis\": \"...\", \"requires_solution\": false, "
    "\"ordered_factors\": false, \"knowledge_ids\": [\"KP-...\"], \"competency_ids\": [\"COMP-...\"]}]\n"
    "}"
)


def _clamp_figure_box(box: Any) -> list[int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    x0 = max(0, min(1000, vals[0]))
    y0 = max(0, min(1000, vals[1]))
    x1 = max(0, min(1000, vals[2]))
    y1 = max(0, min(1000, vals[3]))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return [x0, y0, x1, y1]


def materialize_question_figures(
    blank_image_path: Path,
    answer_key: dict[str, Any],
    store: Any,
    *,
    pad_ratio: float = 0.012,
) -> int:
    """Crop any question-level figure_box from the blank page, store as JPEG, and attach figure_url.

    Removes temporary figure_box after materialization so stored AnswerKey only holds display URLs.
    Returns number of figures materialized.
    """
    if not blank_image_path.is_file():
        return 0
    count = 0
    with Image.open(blank_image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        for q in answer_key.get("questions", []):
            raw_box = q.pop("figure_box", None)
            box = _clamp_figure_box(raw_box)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            px0 = max(0, int((x0 / 1000.0 - pad_ratio) * w))
            py0 = max(0, int((y0 / 1000.0 - pad_ratio) * h))
            px1 = min(w, int((x1 / 1000.0 + pad_ratio) * w))
            py1 = min(h, int((y1 / 1000.0 + pad_ratio) * h))
            if px1 - px0 < 16 or py1 - py0 < 16:
                continue
            cropped = rgb.crop((px0, py0, px1, py1))
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG", quality=92)
            fig_sha, _ = store.store_photo_bytes(buf.getvalue())
            q["figure_sha256"] = fig_sha
            q["figure_url"] = f"/api/answer-keys/figures/{fig_sha}.jpg"
            count += 1
    return count


def _prepare_blank_image_bytes(image_path: Path, max_dim: int = 2000) -> bytes:
    """Convert blank scan (often large PNG) to high-quality JPEG capped at max_dim for API upload."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return buf.getvalue()


def draft_answer_key_from_blank_page(
    client: VLMClient,
    image_path: Path,
    *,
    page: int,
    workbook_id: str = "WB-G2A-2025",
    catalog: CurriculumCatalog | None = None,
    enable_thinking: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Draft a coordinate-free AnswerKey from a blank workbook page image.

    Always sets status='draft'; never auto-approves teacher review.
    Returns (answer_key_dict, validation_errors).
    """
    cat = catalog or CurriculumCatalog.load("curriculum-g2a.json")
    raw_bytes = image_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    upload_bytes = _prepare_blank_image_bytes(image_path)

    user_text = (
        f"请为这张小学二年级上册数学课堂作业本第 {page} 页空白扫描件起草完整答案表 JSON。\n"
        "请仔细核对每一道大题、每一个作答空，确保答案计算 100% 正确、不漏空、不重号。\n\n"
        f"{cat.prompt_summary()}"
    )

    resp = client.call_json(
        system_prompt=DRAFTER_SYSTEM_PROMPT,
        user_text=user_text,
        image_bytes=upload_bytes,
        enable_thinking=enable_thinking,
        temperature=0.0,
        max_tokens=4096,
    )

    parsed = resp.parsed_json
    questions = parsed.get("questions", [])
    rules = parsed.get("rules", [])

    # Clean up optional fields per kind and filter any hallucinated catalog IDs
    cleaned_rules: list[dict[str, Any]] = []
    for idx, r in enumerate(rules, start=1):
        kind = r.get("kind", "open_question")
        item: dict[str, Any] = {
            "rule_id": str(r.get("rule_id") or f"r{idx}"),
            "field_ids": [str(f) for f in r.get("field_ids", [])],
            "kind": kind,
            "basis": str(r.get("basis", "")),
            "knowledge_ids": [k for k in r.get("knowledge_ids", []) if k in cat.knowledge],
            "competency_ids": [c for c in r.get("competency_ids", []) if c in cat.competencies],
        }
        if kind == "integer":
            exp = r.get("expected")
            if isinstance(exp, str) and exp.strip().lstrip("+-").isdigit():
                exp = int(exp.strip())
            item["expected"] = exp
        elif kind == "choice":
            acc = r.get("accepted", [])
            item["accepted"] = [str(x) for x in acc] if isinstance(acc, list) else [str(acc)]
            if "known" in r and isinstance(r["known"], list):
                item["known"] = [str(x) for x in r["known"]]
        elif kind == "open_question":
            req_sol = bool(r.get("requires_solution", True))
            item["requires_solution"] = req_sol
            grade2 = is_grade_two(workbook_id=workbook_id, curriculum_version=cat.version)
            if "ordered_factors" in r and isinstance(r["ordered_factors"], bool):
                # Grade 2 defaults to True for solution questions unless explicitly set; other grades default False
                item["ordered_factors"] = True if (grade2 and req_sol) else r["ordered_factors"]
            else:
                item["ordered_factors"] = bool(grade2 and req_sol)
        cleaned_rules.append(item)

    answer_key: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "workbook_id": workbook_id,
        "page": page,
        "status": "draft",  # Hard constraint: teacher must review and approve
        "curriculum_version": cat.version,
        "questions": questions,
        "rules": cleaned_rules,
        "draft_meta": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": resp.model,
            "prompt_version": DRAFTER_PROMPT_VERSION,
            "source_image": image_path.name,
            "source_sha256": source_sha256,
            "input_sha256": resp.input_sha256,
            "usage": asdict(resp.usage),
        },
    }
    errors = validate_answer_key(answer_key, catalog=cat)
    return answer_key, errors

"""AI answer key drafter: blank workbook page -> pgj-v3-answer-key-v1 draft (always requires teacher review)."""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .answer_key import SCHEMA_VERSION, CurriculumCatalog, validate_answer_key
from .vlm import VLMClient

DRAFTER_PROMPT_VERSION = "drafter-v1"

DRAFTER_SYSTEM_PROMPT = (
    "你是小学数学教研助手，负责把一张【空白作业本页面】起草为结构化答案表草稿（JSON）。\n"
    "严格遵守以下规则：\n"
    "1. 答案表与坐标完全解耦：绝对不要输出任何像素坐标或边界框。\n"
    "2. 为页面上的每一道大题分配简洁题号（q1, q2, ...），为每个学生需要作答的空分配唯一空号（如 q1_f1, q1_f2...），"
    "并在 prompt_label 中用简短纯文字标明该空对应的题面（不含答案，例如“9×2=”、“(1)小火车票价”）。\n"
    "3. 判法 kind 仅允许三种：\n"
    "   - integer：单格填写整数（口算、括号填数、填空数字），必须提供整数 expected 和简短 basis。\n"
    "   - choice：单格填写固定文字/符号/乘法口诀/选项（如“二十七”、“>”、“②”），必须提供 accepted 字符串数组和 basis。\n"
    "   - open_question：需要列式解答的应用题、开放填空或多空联合校验题，必须提供清晰完整的 basis（含标准算式、结果、必要单位及是否要求“每份数在前”）和布尔值 requires_solution。\n"
    "4. 必须从给定的课标词表中选择准确的 knowledge_ids 和 competency_ids（每条规则选 1-2 个最贴切的 ID，不得编造词表外的 ID）。\n"
    "5. 仅输出合法 JSON，顶层结构严格为：\n"
    "{\n"
    "  \"questions\": [{\"question_id\": \"q1\", \"title\": \"...\", \"layout_hint\": \"...\", "
    "\"fields\": [{\"field_id\": \"q1_f1\", \"prompt_label\": \"...\", \"slot_kind\": \"integer|choice|open_question\"}]}],\n"
    "  \"rules\": [{\"rule_id\": \"r1\", \"field_ids\": [\"q1_f1\"], \"kind\": \"integer|choice|open_question\", "
    "\"expected\": 18, \"accepted\": [...], \"basis\": \"...\", \"requires_solution\": false, "
    "\"ordered_factors\": false, \"knowledge_ids\": [\"KP-...\"], \"competency_ids\": [\"COMP-...\"]}]\n"
    "}"
)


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
            item["requires_solution"] = bool(r.get("requires_solution", True))
            item["ordered_factors"] = bool(r.get("ordered_factors", False))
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

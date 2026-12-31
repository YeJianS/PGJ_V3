"""AI answer key drafter: 3-step decoupled pipeline for blank workbook pages.

Step 1: Whole-page structure & template extraction (low reasoning, no curriculum catalog, no deep solving).
Step 2: Concurrent per-question solving for open/word problems (cropped local figure, max reasoning)
        + deterministic Python arithmetic verification for integer slots.
Step 3: Text-only curriculum tagging (knowledge_ids & competency_ids, no image).

Always sets status='draft'; never auto-approves teacher review.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from .time_utils import beijing_now_iso
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from .answer_groups import draft_answer_groups
from .answer_key import (
    SCHEMA_VERSION,
    CurriculumCatalog,
    disambiguate_single_slot_labels,
    is_grade_two,
    validate_answer_key,
)
from .vlm import CallUsage, VLMClient

DRAFTER_PROMPT_VERSION = "drafter-v6-checkbox-scope"

STRUCTURE_SYSTEM_PROMPT = (
    "你是小学数学作业本【版式与录题助手】，只负责把一张【空白作业本页面】准确录入为结构化题目骨架（JSON）。\n"
    "本步骤只管录题、版式和配图位置，不需要打课标标签，也不需要为应用题写长篇解答。\n"
    "严格遵守以下规则：\n"
    "1. 答案表与判分坐标完全解耦：绝对不要在 fields 中输出任何像素坐标或边界框。\n"
    "2. 完整还原原题文字与版式：\n"
    "   - 为页面上每道大题分配简洁题号（q1, q2, ...），在 title 中写明原题大标题（如“1. 算一算，填一填。”、“5. 下面一共摆了多少盆花？”），"
    "在 stem 中保留大题公共题干（无则留空字符串），在 layout_cols 中写明口算/填空每行列数（通常 1~3）。\n"
    "   - 若某道大题带有插图、示意图、情景图或配图表格，仅在大题级可选提供 figure_box: [xmin, ymin, xmax, ymax]（0..1000 归一化坐标），"
    "用于系统裁剪原题配图（不参与判分）。无插图则省略。\n"
    "   - 为每个学生作答空分配唯一空号（如 q1_f1, q1_f2...），必须提供：\n"
    "     * prompt_label：简短纯文字题面（不含答案，如“9×4=”、“( )×9=54”；若是看图填物品长度/数量，尽量写出具体物品名称，如“铅笔长( )个□”、“美工刀长( )个□”，不要笼统写“第三件物品”）；"
    "【硬性要求】每个单空 field 的 prompt_label 最多只能包含 1 个空括号 ( ) / （ ）！若一句话含多个空（如“科技城的（ ）面有学校和（ ）”），必须把非当前空替换为 ___ 或只截取当前空半句（如“科技城的___面有学校和（ ）”），严禁把多个空括号同时放进一个单空的 prompt_label！\n"
    "     * display_template：原版式填空模板，用 {{slot}} 标记填空框位置（如“9×4={{slot}}”、“({{slot}})×9=54”）；"
    "【硬性要求】每个单空 field 的 display_template 只能包含 1 个 {{slot}}！若一句话里有两个空（如“铅笔长( )厘米，橡皮长( )厘米”），必须拆分为两个独立的短模板（如“（1）铅笔长({{slot}})厘米”与“橡皮长({{slot}})厘米”），严禁把整句含两个空重复填进两个 field！\n"
    "     * question_text：若是应用题/解答题或带独立小问文字，填写该小问的完整原题文字。\n"
    "   - 同一条算式的多个作答空合为一个解答位，仍逐空编号，在顶层 answer_groups 中按从左到右的顺序列出该组空号，如 [[\"q1_f1\",\"q1_f2\",\"q1_f3\",\"q1_f4\"]]。"
    "每条算式单独一组，上下两行即使相同也要分开。layout_cols 按每行算式个数填写。"
    "每个空的 display_template 保留这同一条完整算式，只有当前空用 {{slot}}，其余空保留 □、○ 或 ___。"
    "例如 □○□=□ 的四个模板依次为 {{slot}}○□=□、□{{slot}}□=□、□○{{slot}}=□、□○□={{slot}}。"
    "括号算式各空的 question_text 保留同一条原算式，prompt_label 只保留当前空的空括号，其余空用 ___。"
    "题干中的答数、另写的口诀、勾选项、独立填空、单空算式均不得并入。无须归并时 answer_groups 为空数组。\n"
    "3. 判法 kind：\n"
    "   - integer：单格填写确定整数（口算、括号填数、看图数数、尺子读数），给出整数 expected（若为确定整数区间也可给 expected_min 与 expected_max）和简短 basis；若题面括号后【没有印刷单位】且学生必须连同单位一起填写（例如“长约（ ）”需填 120厘米），必须额外给出字符串 unit（如 \"厘米\"）。\n"
    "   - choice：单格填写固定文字/符号/乘法口诀/选项，给出 accepted 数组和简短 basis。\n"
    "   - 题面只要求在方框里画√选择结果时，每个选项方框各列一个 choice，prompt_label 写清小问、选项和方框。"
    "题干中由选项代入的空括号只保留在 question_text，不另列填数空。明确要求既填数又勾选时，两种作答都要录入。\n"
    "   - open_question：需要列式解答的应用题、看图解答题，或无唯一固定数值的实测/开放文字填空（如“用步测教室的长和宽”“填出不同的算式”），先给出简短占位 basis 和布尔值 requires_solution："
    "需要写算式或解答步骤的应用题设 requires_solution=true；只需直接填数/文字的开放填空必须设 requires_solution=false。\n"
    "   - skip：作图题、在图中画符号/标位置（如“用⊙标出位置”“画一条5厘米线段”“连一连”等），当前阶段暂不纳入批改，设 kind=\"skip\"，basis 写简短说明（如“作图题暂不批改”）。\n"
    "   - 【硬性要求】每一条 integer 或 choice 规则的 field_ids 必须严格只有 1 个空号！严禁把多个空合并进同一条 integer 或 choice 规则（例如 4 个勾选括号必须拆成 4 条独立 choice 规则，应画√的 accepted 写 [\"√\",\"✓\"]，不应画√应留空的 accepted 写 []；图形的 3 条边长必须拆成 3 条独立 integer 规则）。\n"
    "   - 归并不改变各空确定的答案。若同一算式有多组成立的答案，只能按整式条件判断，就给该行一条 open_question 规则，field_ids 与这一组相同，"
    "印好算式只填数设 requires_solution=false。不要把示例当作唯一标准答案。分行保留独立规则。\n"
    "4. 仅输出合法 JSON，顶层结构严格为：\n"
    "{\n"
    "  \"questions\": [{\"question_id\": \"q1\", \"title\": \"...\", \"stem\": \"...\", \"layout_cols\": 3, "
    "\"figure_box\": [xmin, ymin, xmax, ymax], "
    "\"fields\": [{\"field_id\": \"q1_f1\", \"prompt_label\": \"...\", \"display_template\": \"...\", \"question_text\": \"\", \"slot_kind\": \"integer|choice|open_question\"}]}],\n"
    "  \"answer_groups\": [],\n"
    "  \"rules\": [{\"rule_id\": \"r1\", \"field_ids\": [\"q1_f1\"], \"kind\": \"integer|choice|open_question\", "
    "\"expected\": 18, \"accepted\": [...], \"basis\": \"...\", \"requires_solution\": false}]\n"
    "}"
)

SOLVE_QUESTION_SYSTEM_PROMPT = (
    "你是严谨的小学数学教研员。现在只给你【一道大题】的原题文字（以及该题配图，如有），请你专心解出这道题的准确参考答案。\n"
    "严格遵守：\n"
    "1. 如果题目带图（例如数花盆、数图形、看价格表、找图形周期规律），请逐行逐个仔细数清，并对每一步计算二次验算！\n"
    "2. 严禁把草稿纸式的自我纠结、猜测或编造“查阅教辅”写入 basis！\n"
    "3. 每条规则的 basis 必须精炼直白，只写：【标准结果】+【多种允许的正确列式解法】+【必要单位或关键要求】。\n"
    "   - 严禁写“必须写文字说明理由”“必须写完整答语”；小学生只要算式步骤体现思路即可。\n"
    "   - 若本题是【无唯一固定数值的实测/开放填空或画图题】（例如“步测教室长大约( )步长”“画一条长5厘米的线段”），只需填空或画图、无需列式计算，必须将 requires_solution 设为 false、ordered_factors 设为 false，basis 简明写清合理数值范围或实测/作图核对要点即可。\n"
    "   - 对于看图计数/方阵/组合图形题，必须注明“允许其他合理分块、按行或按列计数、平移重排等等价列式”，严禁对行列对称图形写“严禁写 6×7”。\n"
    "   - 例如：“共30盆。允许解法：7×2+4×4=30、7×2+8×2=30、6×4+3×2=30、7×6-3×4=30 等，其他合理分块或平移等价列式且结果30正确即可。”\n"
    "4. 已印好算式的多空填数题设 requires_solution=false、ordered_factors=false，按题意写整行成立的条件，保留限制，不得随意加上可换序或不可重复。"
    "如题面确为三个连续自然数之和等于中间数的三倍，basis 可写“前三个空为连续的三个自然数，第四个数是前三个数的中间数。”；"
    "如题面确为表内乘法的两个乘积之和，basis 可写“各因数取表内乘法口诀范围内的一位数，且两个乘积之和为目标数。”，把目标数改成实际印刷数字。"
    "不符合这些条件的题目不要套用示例。\n"
    "5. 仅输出合法 JSON：{\"solutions\": {\"<rule_id>\": {\"basis\": \"...\", \"requires_solution\": true, \"ordered_factors\": true}}}。"
)

TAGGING_SYSTEM_PROMPT = (
    "你是小学数学课标教研员。根据给定的题目文字和课标词表，为每条规则选择最贴切的 knowledge_ids 和 competency_ids。\n"
    "严格遵守：\n"
    "1. 每条规则选 1-2 个最准确的知识点 ID 和 1-2 个核心素养 ID。\n"
    "2. 绝对禁止编造词表以外的 ID。\n"
    "3. 仅输出合法 JSON：{\"tags\": {\"<rule_id>\": {\"knowledge_ids\": [\"...\"], \"competency_ids\": [\"...\"]}}}。"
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


def _open_oriented_rgb(image_path: Path) -> Image.Image:
    """Open an image file, apply EXIF orientation, and composite transparency onto white."""
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg
        return img.convert("RGB")


def normalize_blank_image_bytes(
    raw: bytes,
    *,
    max_dim: int = 2400,
    quality: int = 92,
    low_res_short_edge: int = 800,
) -> tuple[bytes, dict[str, Any]]:
    """Validate and normalize a teacher-uploaded blank page image to upright standard JPEG.

    - Applies EXIF orientation so phone photos match browser display and VLM coordinates.
    - Composites transparent PNG/WebP onto a white background.
    - Caps the longest edge to max_dim while preserving aspect ratio.
    - Flags low-resolution uploads so UI can show a non-blocking warning.
    """
    if not raw:
        raise ValueError("上传文件为空")
    try:
        with Image.open(io.BytesIO(raw)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            orig_w, orig_h = img.size
            if orig_w < 16 or orig_h < 16:
                raise ValueError("图片尺寸过小，无法作为底页使用")
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, (255, 255, 255))
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = img.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("无法解析上传的图片，请上传 JPG、PNG 或 WebP 格式的清晰图片") from exc

    w, h = rgb.size
    resized = False
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        w, h = rgb.size
        resized = True

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    low_res = min(orig_w, orig_h) < low_res_short_edge
    meta = {
        "original_width": orig_w,
        "original_height": orig_h,
        "width": w,
        "height": h,
        "resized": resized,
        "low_resolution": low_res,
    }
    return buf.getvalue(), meta


def _crop_box_jpeg(image_path: Path, box_1000: list[int], pad_ratio: float = 0.03) -> bytes:
    """Crop a 0..1000 normalized box from image_path as JPEG bytes."""
    rgb = _open_oriented_rgb(image_path)
    w, h = rgb.size
    x0, y0, x1, y1 = box_1000
    px0 = max(0, int((x0 / 1000.0 - pad_ratio) * w))
    py0 = max(0, int((y0 / 1000.0 - pad_ratio) * h))
    px1 = min(w, int((x1 / 1000.0 + pad_ratio) * w))
    py1 = min(h, int((y1 / 1000.0 + pad_ratio) * h))
    cropped = rgb.crop((px0, py0, px1, py1))
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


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
    rgb = _open_oriented_rgb(blank_image_path)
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
    """Convert blank scan (often large PNG) to high-quality upright JPEG capped at max_dim for API upload."""
    rgb = _open_oriented_rgb(image_path)
    w, h = rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


_SAFE_EXPR_RE = re.compile(r"^[\d+\-*/()\s]+$")


def _safe_eval_int_expr(expr: str) -> int | None:
    norm = (
        expr.replace("×", "*")
        .replace("x", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("（", "(")
        .replace("）", ")")
        .strip()
    )
    if not norm or not _SAFE_EXPR_RE.match(norm):
        return None
    try:
        val = eval(norm, {"__builtins__": {}}, {})  # noqa: S307 - strictly validated arithmetic chars only
    except Exception:
        return None
    if isinstance(val, (int, float)) and abs(val - round(val)) < 1e-9:
        return int(round(val))
    return None


def verify_integer_slot_answer(display_template: str) -> int | None:
    """Deterministically compute expected integer for simple arithmetic templates like '9×4={{slot}}' or '({{slot}})×9=54'."""
    tpl = display_template.strip()
    if tpl.count("{{slot}}") != 1 or "=" not in tpl:
        return None
    lhs, rhs = tpl.split("=", 1)
    lhs, rhs = lhs.strip(), rhs.strip()
    # Direct result: expr = {{slot}}
    if rhs == "{{slot}}":
        return _safe_eval_int_expr(lhs)
    # Direct result on left: {{slot}} = expr
    if lhs == "{{slot}}":
        return _safe_eval_int_expr(rhs)
    # Solve single unknown integer by testing 0..1000 when RHS is a plain integer
    target = _safe_eval_int_expr(rhs)
    if target is not None and "{{slot}}" in lhs:
        for cand in range(0, 1001):
            v = _safe_eval_int_expr(lhs.replace("{{slot}}", str(cand)))
            if v == target:
                return cand
    return None


def _sum_usages(usages: list[CallUsage]) -> dict[str, Any]:
    return {
        "prompt_tokens": sum(u.prompt_tokens for u in usages),
        "completion_tokens": sum(u.completion_tokens for u in usages),
        "total_tokens": sum(u.total_tokens for u in usages),
        "latency_ms": sum(u.latency_ms for u in usages),
        "estimated_cost_cny": round(sum(u.estimated_cost_cny for u in usages), 6),
    }


def _solve_single_open_question(
    client: VLMClient,
    *,
    question: dict[str, Any],
    q_rules: list[dict[str, Any]],
    image_path: Path,
    full_image_bytes: bytes,
    grade2: bool,
    enable_thinking: bool,
) -> tuple[dict[str, Any], CallUsage, str]:
    """Step 2 worker: solve one open/word question with full focus and optional cropped figure."""
    fig_box = _clamp_figure_box(question.get("figure_box"))
    # Send full page if no figure_box (or cropped figure with generous margin if figure_box exists,
    # wait: for word problems with surrounding text/diagrams like P54 Q6/Q7/Q8, sending the full page
    # lets the model read any speech bubbles/icons cleanly while focusing solely on this one question).
    # If figure_box is small/dense (like Q5 flower pots), crop with generous margin for higher visual clarity.
    img_bytes = _crop_box_jpeg(image_path, fig_box, pad_ratio=0.05) if fig_box else full_image_bytes

    f_by_id = {f["field_id"]: f for f in question.get("fields", [])}
    rule_specs = []
    for r in q_rules:
        sub_texts = [
            f_by_id[fid].get("question_text") or f_by_id[fid].get("prompt_label", "")
            for fid in r["field_ids"]
            if fid in f_by_id
        ]
        rule_specs.append(
            {
                "rule_id": r["rule_id"],
                "field_ids": r["field_ids"],
                "sub_question": " / ".join(dict.fromkeys(t for t in sub_texts if t)),
                "initial_requires_solution": bool(r.get("requires_solution", True)),
            }
        )

    needs_deep_solution = any(bool(r.get("requires_solution", True)) for r in q_rules)
    grade2_rule = (
        "\n【二年级乘法顺序硬性要求】本题属于二年级，凡涉及乘法列式应用题（requires_solution=true），必须严格要求“每份数在前、份数在后”"
        "（例如每瓶8元买3瓶只能写 8×3=24，严禁把份数在前的 3×8=24 列入允许解法），且 ordered_factors 设为 true；"
        "若本题仅是开放填空/实测/画图题（requires_solution=false），则 ordered_factors 设为 false。"
        if grade2
        else ""
    )

    user_text = (
        f"请专心解答以下【这一道大题】，不要管页面上的其他题：\n"
        f"大题标题：{question.get('title', '')}\n"
        f"大题公共题干：{question.get('stem', '')}\n"
        f"需要给出标准答案与多种允许解法的规则列表：\n"
        f"{json.dumps(rule_specs, ensure_ascii=False, indent=2)}"
        f"{grade2_rule}"
    )

    resp = client.call_json(
        system_prompt=SOLVE_QUESTION_SYSTEM_PROMPT,
        user_text=user_text,
        image_bytes=img_bytes,
        enable_thinking=enable_thinking,
        reasoning_effort=("high" if needs_deep_solution else "low") if enable_thinking else "low",
        temperature=0.0,
        max_tokens=8192,
    )
    sols = resp.parsed_json.get("solutions")
    if not isinstance(sols, dict):
        sols = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
    return sols, resp.usage, question["question_id"]


def draft_answer_key_from_blank_page(
    client: VLMClient,
    image_path: Path,
    *,
    page: int,
    workbook_id: str = "WB-G2A-2025",
    catalog: CurriculumCatalog | None = None,
    enable_thinking: bool = True,
    max_solve_workers: int = 4,
) -> tuple[dict[str, Any], list[str]]:
    """Draft a coordinate-free AnswerKey via 3-step decoupled pipeline.

    Always sets status='draft'; never auto-approves teacher review.
    Returns (answer_key_dict, validation_errors).
    """
    cat = catalog or CurriculumCatalog.load("curriculum-g2a.json")
    grade2 = is_grade_two(workbook_id=workbook_id, curriculum_version=cat.version)
    raw_bytes = image_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    upload_bytes = _prepare_blank_image_bytes(image_path)

    all_usages: list[CallUsage] = []
    step_logs: list[dict[str, Any]] = []

    # ---- Step 1: Whole-page structure & template extraction (fast low-effort) ----
    step1_user = (
        f"请为这张小学数学课堂作业本第 {page} 页空白扫描件录入所有大题、原题干、配图框（如有）与作答空骨架 JSON。\n"
        "请仔细核对不要漏题、不要漏空、不要重号；口算/填空题请写出原版式 display_template（如 9×4={{slot}}）。"
    )
    resp1 = client.call_json(
        system_prompt=STRUCTURE_SYSTEM_PROMPT,
        user_text=step1_user,
        image_bytes=upload_bytes,
        enable_thinking=enable_thinking,
        reasoning_effort="low",
        temperature=0.0,
        max_tokens=4096,
    )
    all_usages.append(resp1.usage)
    step_logs.append({"step": "structure", "latency_ms": resp1.usage.latency_ms, "tokens": resp1.usage.total_tokens})

    parsed1 = resp1.parsed_json
    questions: list[dict[str, Any]] = parsed1.get("questions", [])
    raw_rules: list[dict[str, Any]] = parsed1.get("rules", [])

    # Normalize rules & run deterministic Python verification on integer slots
    field_by_id = {f["field_id"]: f for q in questions for f in q.get("fields", [])}
    cleaned_rules: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rules, start=1):
        kind = r.get("kind", "open_question")
        fids = [str(f) for f in r.get("field_ids", [])]
        base_rid = str(r.get("rule_id") or f"r{idx}")
        # Structural safeguard: integer and choice rules MUST have exactly 1 field_id each.
        # If the model bundled multiple slots into one integer/choice rule, split them deterministically.
        split_groups = [[fid] for fid in fids] if (kind in ("integer", "choice") and len(fids) > 1) else [fids]
        for sub_i, sub_fids in enumerate(split_groups, start=1):
            rid = f"{base_rid}_{sub_i}" if len(split_groups) > 1 else base_rid
            item: dict[str, Any] = {
                "rule_id": rid,
                "field_ids": sub_fids,
                "kind": kind,
                "basis": str(r.get("basis", "")),
                "knowledge_ids": [k for k in r.get("knowledge_ids", []) if k in cat.knowledge],
                "competency_ids": [c for c in r.get("competency_ids", []) if c in cat.competencies],
            }
            if kind == "integer":
                emin = r.get("expected_min")
                emax = r.get("expected_max")
                if isinstance(emin, str) and emin.strip().lstrip("+-").isdigit():
                    emin = int(emin.strip())
                if isinstance(emax, str) and emax.strip().lstrip("+-").isdigit():
                    emax = int(emax.strip())
                if (
                    isinstance(emin, int)
                    and not isinstance(emin, bool)
                    and isinstance(emax, int)
                    and not isinstance(emax, bool)
                    and emin <= emax
                ):
                    item["expected_min"] = emin
                    item["expected_max"] = emax
                else:
                    exp = r.get("expected")
                    if isinstance(exp, str) and exp.strip().lstrip("+-").isdigit():
                        exp = int(exp.strip())
                    # Python arithmetic cross-check when display_template is a clean equation
                    if len(sub_fids) == 1 and sub_fids[0] in field_by_id:
                        dtpl = str(field_by_id[sub_fids[0]].get("display_template", ""))
                        py_ans = verify_integer_slot_answer(dtpl)
                        if py_ans is not None:
                            exp = py_ans
                    item["expected"] = exp
                raw_unit = r.get("unit")
                if isinstance(raw_unit, str) and raw_unit.strip() and not re.search(r"[\d\r\n]", raw_unit):
                    item["unit"] = raw_unit.strip()
            elif kind == "choice":
                acc = r.get("accepted", [])
                item["accepted"] = [str(x) for x in acc] if isinstance(acc, list) else [str(acc)]
                if "known" in r and isinstance(r["known"], list):
                    item["known"] = [str(x) for x in r["known"]]
            elif kind == "open_question":
                req_sol = bool(r.get("requires_solution", True))
                item["requires_solution"] = req_sol
                item["ordered_factors"] = bool(grade2 and req_sol)
            elif kind == "skip":
                item["basis"] = str(r.get("basis") or "作图题，暂不批改")
            cleaned_rules.append(item)

    rule_by_id = {r["rule_id"]: r for r in cleaned_rules}

    # ---- Step 2: Concurrent per-question deep solving for open_question rules ----
    open_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for q in questions:
        q_fids = {f["field_id"] for f in q.get("fields", [])}
        q_open = [r for r in cleaned_rules if r["kind"] == "open_question" and (set(r["field_ids"]) & q_fids)]
        if q_open:
            open_tasks.append((q, q_open))

    if open_tasks:
        with ThreadPoolExecutor(max_workers=min(max_solve_workers, len(open_tasks))) as pool:
            futs = [
                pool.submit(
                    _solve_single_open_question,
                    client,
                    question=q,
                    q_rules=qr,
                    image_path=image_path,
                    full_image_bytes=upload_bytes,
                    grade2=grade2,
                    enable_thinking=enable_thinking,
                )
                for q, qr in open_tasks
            ]
            for fut in as_completed(futs):
                sols, usage, qid = fut.result()
                all_usages.append(usage)
                step_logs.append(
                    {"step": f"solve:{qid}", "latency_ms": usage.latency_ms, "tokens": usage.total_tokens}
                )
                for rid, sol in sols.items():
                    if rid in rule_by_id and isinstance(sol, dict):
                        basis = str(sol.get("basis", "")).strip()
                        if basis:
                            rule_by_id[rid]["basis"] = basis
                        if "requires_solution" in sol:
                            req_sol = bool(sol["requires_solution"])
                            rule_by_id[rid]["requires_solution"] = req_sol
                            rule_by_id[rid]["ordered_factors"] = bool(grade2 and req_sol)
                        elif "ordered_factors" in sol and not grade2:
                            rule_by_id[rid]["ordered_factors"] = bool(sol["ordered_factors"])

    # ---- Step 3: Text-only curriculum tagging (fast, no image) ----
    need_tagging = [r for r in cleaned_rules if not r["knowledge_ids"] or not r["competency_ids"]]
    if need_tagging:
        tag_items = []
        for q in questions:
            q_fids = {f["field_id"] for f in q.get("fields", [])}
            for r in need_tagging:
                if set(r["field_ids"]) & q_fids:
                    sub_lbls = [
                        field_by_id[fid].get("question_text") or field_by_id[fid].get("prompt_label", "")
                        for fid in r["field_ids"]
                        if fid in field_by_id
                    ]
                    tag_items.append(
                        {
                            "rule_id": r["rule_id"],
                            "question_title": q.get("title", ""),
                            "item_text": " / ".join(dict.fromkeys(x for x in sub_lbls if x)),
                            "basis": r.get("basis", "")[:120],
                        }
                    )
        tag_user = (
            "请为以下题目规则匹配最准确的知识点和核心素养 ID：\n"
            f"{json.dumps(tag_items, ensure_ascii=False, indent=2)}\n\n"
            f"{cat.prompt_summary()}"
        )
        resp3 = client.call_json(
            system_prompt=TAGGING_SYSTEM_PROMPT,
            user_text=tag_user,
            image_bytes=None,
            enable_thinking=False,
            reasoning_effort="low",
            temperature=0.0,
            max_tokens=2048,
        )
        all_usages.append(resp3.usage)
        step_logs.append({"step": "tagging", "latency_ms": resp3.usage.latency_ms, "tokens": resp3.usage.total_tokens})
        raw_tags = resp3.parsed_json.get("tags")
        if not isinstance(raw_tags, dict):
            raw_tags = resp3.parsed_json if isinstance(resp3.parsed_json, dict) else {}
        for rid, tdata in raw_tags.items():
            if rid in rule_by_id and isinstance(tdata, dict):
                kps = [k for k in tdata.get("knowledge_ids", []) if k in cat.knowledge]
                comps = [c for c in tdata.get("competency_ids", []) if c in cat.competencies]
                if kps:
                    rule_by_id[rid]["knowledge_ids"] = kps
                if comps:
                    rule_by_id[rid]["competency_ids"] = comps

    answer_key: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "workbook_id": workbook_id,
        "page": page,
        "status": "draft",  # Hard constraint: teacher must review and approve
        "curriculum_version": cat.version,
        "questions": questions,
        "rules": cleaned_rules,
        "draft_meta": {
            "created_at": beijing_now_iso(),
            "model": resp1.model,
            "prompt_version": DRAFTER_PROMPT_VERSION,
            "source_image": image_path.name,
            "source_sha256": source_sha256,
            "input_sha256": resp1.input_sha256,
            "usage": _sum_usages(all_usages),
            "steps": step_logs,
        },
    }
    disambiguate_single_slot_labels(answer_key)
    answer_key["answer_groups"] = draft_answer_groups(answer_key, parsed1.get("answer_groups"))
    errors = validate_answer_key(answer_key, catalog=cat)
    return answer_key, errors

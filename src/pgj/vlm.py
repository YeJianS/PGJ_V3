"""Minimal OpenAI-compatible VLM/LLM client with no blind retries and cost tracking."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from PIL import Image

from .time_utils import BEIJING_TZ, beijing_now

# Workers record exception types only. Keep failure stages distinguishable
# without logging a vendor response or a student's page contents.
class VLMServiceError(RuntimeError):
    """The provider returned an explicit failure status."""


class VLMOutputTruncated(RuntimeError):
    """The model exhausted its output allowance before completing a JSON object."""


class VLMInvalidJSON(ValueError):
    """The response did not contain a readable JSON object."""


# Public pay-as-you-go reference rates in CNY per 1M tokens.
# GLM model tiers and cache rates: https://docs.bigmodel.cn/cn/guide/start/pricing
MODEL_PRICING_CNY_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3-vl-plus": (1.0, 10.0),
    "qwen3.5-plus": (0.8, 4.8),
    "qwen-vl-max": (1.6, 4.0),
    "qwen4-max": (10.0, 30.0),
    "glm-5.3-flash": (0.8, 2.8),
    "glm-4.6v": (1.0, 3.0),
    "glm-4.6v-flashx": (0.15, 1.5),
    "glm-ocr": (0.2, 0.2),
    "MiniMax-M4": (5.0, 20.0),
}
GLM_CACHED_CNY_PER_1M = {"glm-5.3-flash": 0.23, "glm-4.6v": 0.2, "glm-4.6v-flashx": 0.03}
GLM_CHAT_ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
GLM_CY_MODELS = frozenset({"glm-4.6v", "glm-4.6v-flashx", "glm-5.3-flash"})


def _uses_glm_cy(model: str, endpoint: str) -> bool:
    """Scope the CY credential to the three requested models at the official endpoint."""
    return (
        model.lower() in GLM_CY_MODELS
        and endpoint.rstrip("/") == GLM_CHAT_ENDPOINT
        and "PGJ_GLM_CY_API_KEY" in os.environ
    )


def _model_key(model: str, endpoint: str, key_env: str) -> str:
    if _uses_glm_cy(model, endpoint):
        key_env = "PGJ_GLM_CY_API_KEY"
    elif key_env.upper() == "PGJ_GLM_CY_API_KEY":
        raise ValueError("PGJ_GLM_CY_API_KEY requires a supported GLM model and endpoint")
    key = os.environ[key_env].strip()
    if not key:
        raise ValueError(f"{key_env} is empty")
    return key


@dataclass(frozen=True)
class CallUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    estimated_cost_cny: float
    prompt_cache_hit_tokens: int = 0


@dataclass(frozen=True)
class VLMResponse:
    parsed_json: dict[str, Any]
    raw_text: str
    usage: CallUsage
    model: str
    input_sha256: str


def estimate_cost_cny(
    model: str, prompt_tokens: int, completion_tokens: int, *,
    cached_tokens: int = 0, at: datetime | None = None,
) -> float:
    if model == "deepseek-flash":
        # https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
        # Treat weekday public holidays as weekdays for a conservative estimate.
        local = at or beijing_now()
        if local.tzinfo is not None:
            local = local.astimezone(BEIJING_TZ)
        peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
        hits = min(prompt_tokens, max(0, cached_tokens))
        cost = hits * 0.02 + (prompt_tokens - hits) + completion_tokens * 4
        return round(cost * (2 if peak else 1) / 1_000_000, 8)
    in_price, out_price = MODEL_PRICING_CNY_PER_1M.get(model, (1.0, 10.0))
    if model in GLM_CACHED_CNY_PER_1M:
        hits = min(prompt_tokens, max(0, cached_tokens))
        cached_price = GLM_CACHED_CNY_PER_1M[model]
        if model in ("glm-4.6v", "glm-4.6v-flashx") and prompt_tokens >= 32768:
            in_price *= 2
            out_price *= 2
            if model == "glm-4.6v":
                cached_price *= 2
        total = (prompt_tokens - hits) * in_price + hits * cached_price + completion_tokens * out_price
        return round(total / 1_000_000, 8)
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 6)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from model text (handles <think> blocks, fences, and trailing text)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)

    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = cleaned.find("{", idx + 1)
    raise VLMInvalidJSON(f"Could not extract valid JSON object from response: {cleaned[:200]!r}")


def encode_image_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def crop_question_region(
    image_path: Path,
    rel_box: list[float],
    *,
    pad_x: float = 0.06,
    pad_y: float = 0.04,
) -> bytes:
    """Crop a generous question-level local region from the full page image."""
    with Image.open(image_path) as img:
        w, h = img.size
        rx, ry, rw, rh = rel_box
        x0 = max(0, int((rx - pad_x) * w))
        y0 = max(0, int((ry - pad_y) * h))
        x1 = min(w, int((rx + rw + pad_x) * w))
        y1 = min(h, int((ry + rh + pad_y) * h))
        crop = img.crop((x0, y0, x1, y1))
        buf = io.BytesIO()
        crop.convert("RGB").save(buf, format="JPEG", quality=92)
        return buf.getvalue()


class VLMClient:
    """Stateless HTTP client; never auto-retries timed-out or in-flight requests."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        key_env: str = "PGJ_VLM_API_KEY",
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        load_dotenv()
        self.endpoint = endpoint or os.environ["PGJ_VLM_ENDPOINT"]
        self.model = model or os.environ.get("PGJ_VLM_MODEL", "glm-5.3-flash")
        self.api_key = api_key or _model_key(self.model, self.endpoint, key_env)
        self.timeout_seconds = timeout_seconds or float(
            os.environ.get("PGJ_VLM_TIMEOUT_SECONDS", "180")
        )

    @classmethod
    def for_deepseek_flash(cls) -> "VLMClient":
        load_dotenv()
        key = os.getenv("PGJ_DEEPSEEK_KEY", "").strip()
        if not key:
            raise ValueError("PGJ_DEEPSEEK_KEY is required for deepseek-flash")
        return cls(endpoint="https://api.deepseek.com/chat/completions",
                   api_key=key, model="deepseek-flash")

    @classmethod
    def for_display_locator(cls) -> "VLMClient":
        load_dotenv()
        key_env = "PGJ_LOCATOR_API_KEY" if os.getenv("PGJ_LOCATOR_API_KEY") else "PGJ_VLM_API_KEY"
        return cls(endpoint=os.getenv("PGJ_LOCATOR_ENDPOINT"), key_env=key_env,
                   model=os.getenv("PGJ_LOCATOR_MODEL"))

    @classmethod
    def for_drafter(cls) -> "VLMClient":
        """Create a VLMClient for blank-page answer-key drafting (supports MiniMax-M4, GLM-5.3-Flash, or fallback VLM)."""
        load_dotenv()
        drafter_model = os.environ.get("PGJ_DRAFTER_MODEL", "").strip()
        if os.environ.get("PGJ_DRAFTER_API_KEY"):
            return cls(
                endpoint=os.environ.get(
                    "PGJ_DRAFTER_ENDPOINT",
                    "https://api.minimaxi.com/v1/chat/completions"
                    if drafter_model.lower().startswith("minimax")
                    else GLM_CHAT_ENDPOINT,
                ),
                key_env="PGJ_DRAFTER_API_KEY",
                model=drafter_model or "MiniMax-M4",
            )
        minimax_key = os.environ.get("PGJ_MINIMAX_KEY") or os.environ.get("PGJ_MINIMAX_API_KEY")
        if minimax_key and (not drafter_model or drafter_model.lower().startswith("minimax")):
            return cls(
                endpoint=os.environ.get(
                    "PGJ_MINIMAX_ENDPOINT",
                    "https://api.minimaxi.com/v1/chat/completions",
                ),
                api_key=minimax_key.strip(),
                model=drafter_model or "MiniMax-M4",
                timeout_seconds=max(
                    360.0, float(os.environ.get("PGJ_VLM_TIMEOUT_SECONDS", "180"))
                ),
            )
        glm_endpoint = os.environ.get("PGJ_GLM_ENDPOINT", GLM_CHAT_ENDPOINT)
        glm_model = drafter_model or "glm-5.3-flash"
        if os.environ.get("PGJ_GLM_API_KEY") or _uses_glm_cy(glm_model, glm_endpoint):
            return cls(
                endpoint=glm_endpoint,
                key_env="PGJ_GLM_API_KEY",
                model=glm_model,
            )
        return cls()

    def call_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_bytes: bytes | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> VLMResponse:
        user_content: Any
        if image_bytes is not None:
            user_content = [
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(image_bytes)},
                },
                {"type": "text", "text": user_text},
            ]
        else:
            user_content = user_text

        is_minimax = (
            "minimaxi.com" in self.endpoint
            or "minimax.io" in self.endpoint
            or self.model.lower().startswith("minimax")
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": max(0.01, float(temperature)) if is_minimax else temperature,
            "max_tokens": max(max_tokens, 32768) if is_minimax else max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if not is_minimax:
            payload["response_format"] = {"type": "json_object"}
        # MiniMax-M4 always thinks (defaults to max effort); set explicit effort and split reasoning
        if is_minimax:
            payload["reasoning_effort"] = reasoning_effort or ("medium" if enable_thinking else "low")
            payload["reasoning_split"] = True
        elif self.model == "deepseek-flash":
            # Flash thinks by default, even when the caller requests a direct transcription.
            payload["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}
        # DashScope Qwen3/Qwen3-VL supports enable_thinking flag in request body
        elif "dashscope" in self.endpoint or self.model.startswith("qwen3"):
            payload["enable_thinking"] = enable_thinking
        # Zhipu GLM-4.5V / GLM-5.3-Flash supports thinking={"type": "enabled"|"disabled"}
        elif "bigmodel.cn" in self.endpoint or self.model.startswith("glm-"):
            if "5.3" in self.model:
                # glm-5.3-flash requires thinking enabled; default low for fast transcription, max for drafting
                payload["thinking"] = {"type": "enabled"}
                payload["reasoning_effort"] = reasoning_effort or "low"
            else:
                payload["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}

        digest_src = hashlib.sha256()
        digest_src.update(self.model.encode("utf-8"))
        digest_src.update(system_prompt.encode("utf-8"))
        digest_src.update(user_text.encode("utf-8"))
        if image_bytes is not None:
            digest_src.update(image_bytes)
        input_sha256 = digest_src.hexdigest()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        started_at = beijing_now()
        t0 = time.perf_counter()
        # No automatic retries on timeout/network failure to avoid duplicate billing
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if data.get("base_resp", {}).get("status_code", 0) not in (0, None):
            raise VLMServiceError(f"VLM API error: {data.get('base_resp')}")

        choice0 = data["choices"][0]
        finish_reason = choice0.get("finish_reason")
        raw_text = choice0["message"].get("content") or ""
        if isinstance(raw_text, list):
            raw_text = "".join(
                part.get("text", "") for part in raw_text if isinstance(part, dict)
            )
        if finish_reason == "length":
            cleaned_chk = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
            fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned_chk, flags=re.DOTALL)
            if fence:
                cleaned_chk = fence.group(1)
            first_brace = cleaned_chk.find("{")
            if first_brace == -1:
                raise VLMOutputTruncated(f"VLM output truncated before JSON (finish_reason=length, max_tokens={payload['max_tokens']})")
            try:
                parsed, _ = json.JSONDecoder().raw_decode(cleaned_chk, first_brace)
                if not isinstance(parsed, dict):
                    raise ValueError("top-level JSON is not a dict")
            except Exception as exc:
                raise VLMOutputTruncated(
                    f"VLM JSON output truncated (finish_reason=length, max_tokens={payload['max_tokens']})"
                ) from exc
        else:
            parsed = extract_json_object(raw_text)

        u = data.get("usage", {})
        pt = int(u.get("prompt_tokens", 0))
        ct = int(u.get("completion_tokens", 0))
        tt = int(u.get("total_tokens", pt + ct))
        hits = int(u.get("prompt_cache_hit_tokens", (u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        usage = CallUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            latency_ms=latency_ms,
            estimated_cost_cny=estimate_cost_cny(self.model, pt, ct, cached_tokens=hits, at=started_at),
            prompt_cache_hit_tokens=hits,
        )
        return VLMResponse(
            parsed_json=parsed,
            raw_text=raw_text,
            usage=usage,
            model=data.get("model", self.model),
            input_sha256=input_sha256,
        )

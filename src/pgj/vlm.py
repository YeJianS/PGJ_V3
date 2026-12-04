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
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from PIL import Image

# Reference DashScope pay-as-you-go pricing (CNY per 1M tokens, <=32K input tier)
MODEL_PRICING_CNY_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3-vl-plus": (1.0, 10.0),
    "qwen3.5-plus": (0.8, 4.8),
    "qwen-vl-max": (1.6, 4.0),
    "qwen4-max": (10.0, 30.0),
    "glm-5.3-flash": (0.1, 0.1),
}


@dataclass(frozen=True)
class CallUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    estimated_cost_cny: float


@dataclass(frozen=True)
class VLMResponse:
    parsed_json: dict[str, Any]
    raw_text: str
    usage: CallUsage
    model: str
    input_sha256: str


def estimate_cost_cny(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_CNY_PER_1M.get(model, (1.0, 10.0))
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 6)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from model text (handles fences and trailing text)."""
    cleaned = text.strip()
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
    raise ValueError(f"Could not extract valid JSON object from response: {cleaned[:200]!r}")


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
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        load_dotenv()
        self.endpoint = endpoint or os.environ["PGJ_VLM_ENDPOINT"]
        self.api_key = api_key or os.environ["PGJ_VLM_API_KEY"]
        self.model = model or os.environ.get("PGJ_VLM_MODEL", "qwen3-vl-plus")
        self.timeout_seconds = timeout_seconds or float(
            os.environ.get("PGJ_VLM_TIMEOUT_SECONDS", "180")
        )

    @classmethod
    def for_drafter(cls) -> "VLMClient":
        """Create a VLMClient for blank-page answer-key drafting (prefers GLM-5.3-Flash when configured)."""
        load_dotenv()
        if os.environ.get("PGJ_DRAFTER_API_KEY"):
            return cls(
                endpoint=os.environ.get(
                    "PGJ_DRAFTER_ENDPOINT",
                    "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                ),
                api_key=os.environ["PGJ_DRAFTER_API_KEY"],
                model=os.environ.get("PGJ_DRAFTER_MODEL", "glm-5.3-flash"),
            )
        if os.environ.get("PGJ_GLM_API_KEY"):
            return cls(
                endpoint=os.environ.get(
                    "PGJ_GLM_ENDPOINT",
                    "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                ),
                api_key=os.environ["PGJ_GLM_API_KEY"],
                model=os.environ.get("PGJ_DRAFTER_MODEL", "glm-5.3-flash"),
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

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        # DashScope Qwen3/Qwen3-VL supports enable_thinking flag in request body
        if "dashscope" in self.endpoint or self.model.startswith("qwen3"):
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

        t0 = time.perf_counter()
        # No automatic retries on timeout/network failure to avoid duplicate billing
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = int((time.perf_counter() - t0) * 1000)

        raw_text = data["choices"][0]["message"]["content"]
        if isinstance(raw_text, list):
            raw_text = "".join(
                part.get("text", "") for part in raw_text if isinstance(part, dict)
            )
        parsed = extract_json_object(raw_text)

        u = data.get("usage", {})
        pt = int(u.get("prompt_tokens", 0))
        ct = int(u.get("completion_tokens", 0))
        tt = int(u.get("total_tokens", pt + ct))
        usage = CallUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            latency_ms=latency_ms,
            estimated_cost_cny=estimate_cost_cny(self.model, pt, ct),
        )
        return VLMResponse(
            parsed_json=parsed,
            raw_text=raw_text,
            usage=usage,
            model=data.get("model", self.model),
            input_sha256=input_sha256,
        )

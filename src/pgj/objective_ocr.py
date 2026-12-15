"""Read an equals-sign grid or locate a numbered illustration with GLM-OCR."""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import ClassVar

import httpx

from .objective_views import DIGIT_COLUMNS
from .vlm import CallUsage, VLMResponse, encode_image_data_url, estimate_cost_cny

OCR_VERSION = "equals-grid-v1"
LAYOUT_VERSION = "illustration-layout-v1"


def digit_fields(markdown: str, ids: list[str]) -> dict[str, dict[str, str]]:
    """Require the expected row count and a separate equals sign for every answer in a row."""
    text = unicodedata.normalize("NFKC", markdown).strip()
    if text.startswith("$$") and text.endswith("$$"):
        text = text[2:-2].strip()
    array = re.fullmatch(
        r"\\begin\{array\}\{[clr]+\}(.*?)\\end\{array\}", text, re.DOTALL
    )
    if array:
        text = array[1]
    rows = re.split(r"\\\\", text.strip())
    if rows and not rows[-1].strip():
        rows.pop()
    if len(rows) != (len(ids) + DIGIT_COLUMNS - 1) // DIGIT_COLUMNS:
        return {}
    fields = {}
    for i, row in enumerate(rows):
        start = i * DIGIT_COLUMNS
        targets = ids[start : start + DIGIT_COLUMNS]
        cells = row.split("=")
        if cells[0].strip() or len(cells) != len(targets) + 1:
            continue
        for fid, cell in zip(targets, cells[1:], strict=True):
            literal = re.sub(r"\s", "", cell)
            if re.fullmatch("[0-9]+", literal):
                fields[fid] = {"status": "written", "literal": literal}
    return fields


@dataclass(frozen=True)
class GLMDigitOCR:
    api_key: str = field(repr=False)
    timeout_seconds: float = 100
    model: ClassVar[str] = "glm-ocr"

    def layout(self, image: bytes) -> tuple[dict, int]:
        start = time.monotonic()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                "https://open.bigmodel.cn/api/paas/v4/layout_parsing",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "file": encode_image_data_url(image)},
            )
            response.raise_for_status()
            payload = response.json()
        return payload, round((time.monotonic() - start) * 1000)

    def read_digits(self, image: bytes, ids: list[str]) -> VLMResponse:
        return self._parse(image, ids)

    def read_layout(self, image: bytes) -> VLMResponse:
        return self._parse(image, None)

    def _parse(self, image: bytes, ids: list[str] | None) -> VLMResponse:
        payload, elapsed = self.layout(image)
        if not isinstance(payload, dict) or payload.get("model") != self.model:
            raise ValueError("Unexpected GLM-OCR response")
        markdown = payload.get("md_results")
        if ids is None:
            # Only the location is needed. Unaligned OCR text is never a vote.
            parsed = {"layout_details": payload.get("layout_details")}
        elif not isinstance(markdown, str) or not markdown.strip():
            raise ValueError("Missing GLM-OCR text")
        else:
            parsed = {"fields": digit_fields(markdown, ids), "md_results": markdown}
        tokens = payload.get("usage")
        tokens = tokens if isinstance(tokens, dict) else {}
        prompt = tokens.get("prompt_tokens")
        completion = tokens.get("completion_tokens")
        prompt = prompt if isinstance(prompt, int) and prompt >= 0 else 0
        completion = (
            completion if isinstance(completion, int) and completion >= 0 else 0
        )
        usage = CallUsage(
            prompt,
            completion,
            prompt + completion,
            elapsed,
            estimate_cost_cny(self.model, prompt, completion),
        )
        return VLMResponse(
            parsed_json=parsed,
            raw_text=markdown if ids is not None else "",
            usage=usage,
            model=self.model,
            input_sha256=hashlib.sha256(image).hexdigest(),
        )

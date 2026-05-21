"""Azure Vision LLM implementation for GPT-4o image understanding."""

from __future__ import annotations

import base64
import os
from typing import Any

from src.core.settings import Settings
from src.libs.llm.base_vision_llm import BaseVisionLLM, VisionChatResponse, VisionLLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_MAX_IMAGE_SIZE = 2048


class AzureVisionLLM(BaseVisionLLM):
    """Vision LLM backed by Azure OpenAI GPT-4o / GPT-4-Vision-Preview."""

    def __init__(self, settings: Settings):
        self._settings = settings.llm
        try:
            from openai import AzureOpenAI
            self._client = AzureOpenAI(
                api_key=self._settings.api_key,
                api_version=self._settings.azure_api_version,
                azure_endpoint=self._settings.azure_endpoint,
            )
        except ImportError:
            raise ImportError("openai package required for AzureVisionLLM")
        self._model = self._settings.model or "gpt-4o"

    def chat_with_image(self, text: str, image_path: str) -> VisionChatResponse:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Read and encode image
        with open(image_path, "rb") as fh:
            image_data = fh.read()
        b64 = base64.b64encode(image_data).decode("utf-8")

        # Determine MIME type
        ext = os.path.splitext(image_path)[1].lower()
        mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/png")

        _log.info("AzureVisionLLM.chat_with_image: model=%s, path=%s", self._model, image_path)

        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }],
            max_tokens=1024,
        )
        choice = resp.choices[0]
        return VisionChatResponse(
            content=choice.message.content or "",
            usage=resp.usage.model_dump() if resp.usage else {},
        )


VisionLLMFactory.register("azure", AzureVisionLLM)

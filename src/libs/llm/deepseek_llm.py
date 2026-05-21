"""DeepSeek LLM implementation (OpenAI-compatible protocol)."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from src.core.settings import Settings
from src.libs.llm.base_llm import BaseLLM, ChatMessage, ChatResponse, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class DeepSeekLLM(BaseLLM):
    """LLM implementation for DeepSeek API (OpenAI-compatible)."""

    def __init__(self, settings: Settings, *, client: Any = None):
        self._settings = settings.llm
        self._model = self._settings.model or "deepseek-chat"
        self._client = client or OpenAI(
            api_key=self._settings.api_key or "dummy",
            base_url=self._settings.base_url or "https://api.deepseek.com/v1",
        )

    def chat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse:
        _log.info("DeepSeekLLM.chat: model=%s, messages=%d", self._model, len(messages))
        payload = [{"role": m.role, "content": m.content} for m in messages]
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=payload,
            temperature=kwargs.get("temperature", self._settings.temperature),
            max_tokens=kwargs.get("max_tokens", self._settings.max_tokens),
        )
        choice = resp.choices[0]
        return ChatResponse(
            content=choice.message.content or "",
            usage=resp.usage.model_dump() if resp.usage else {},
        )


LLMFactory.register("deepseek", DeepSeekLLM)

"""Azure OpenAI LLM implementation."""

from __future__ import annotations

from typing import Any

from openai import AzureOpenAI

from src.core.settings import Settings
from src.libs.llm.base_llm import BaseLLM, ChatMessage, ChatResponse, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class AzureLLM(BaseLLM):
    """LLM implementation for Azure OpenAI Service."""

    def __init__(self, settings: Settings, *, client: Any = None):
        self._settings = settings.llm
        self._model = self._settings.model
        if client:
            self._client = client
        else:
            self._client = AzureOpenAI(
                api_key=self._settings.api_key,
                api_version=self._settings.azure_api_version,
                azure_endpoint=self._settings.azure_endpoint,
            )

    def chat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse:
        _log.info("AzureLLM.chat: model=%s, messages=%d", self._model, len(messages))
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


LLMFactory.register("azure", AzureLLM)

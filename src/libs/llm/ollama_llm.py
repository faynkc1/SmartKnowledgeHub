"""Ollama LLM implementation via HTTP API."""

from __future__ import annotations

import json
from typing import Any

import httpx

from src.core.settings import Settings
from src.libs.llm.base_llm import BaseLLM, ChatMessage, ChatResponse, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class OllamaLLM(BaseLLM):
    """LLM implementation for local Ollama deployments."""

    def __init__(self, settings: Settings, *, client: Any = None):
        self._settings = settings.llm
        self._model = self._settings.model or "llama3"
        self._base_url = (self._settings.base_url or "http://localhost:11434").rstrip("/")

    def chat(self, messages: list[ChatMessage], **kwargs: Any) -> ChatResponse:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self._settings.temperature),
            },
        }

        _log.info("OllamaLLM.chat: model=%s, url=%s", self._model, url)

        try:
            with httpx.Client(timeout=120) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return ChatResponse(
                    content=data.get("message", {}).get("content", ""),
                    usage={
                        "prompt_tokens": data.get("prompt_eval_count", 0),
                        "completion_tokens": data.get("eval_count", 0),
                    },
                )
        except httpx.ConnectError as e:
            _log.error("Ollama connection failed: %s", e)
            raise RuntimeError(
                f"Cannot connect to Ollama at {self._base_url}. "
                f"Make sure Ollama is running: 'ollama serve'"
            ) from e
        except httpx.HTTPStatusError as e:
            _log.error("Ollama HTTP error %d: %s", e.response.status_code, e.response.text)
            raise RuntimeError(
                f"Ollama returned {e.response.status_code}: {e.response.text[:200]}"
            ) from e

    @staticmethod
    def _try_parse_json(text: str) -> Any:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None


LLMFactory.register("ollama", OllamaLLM)

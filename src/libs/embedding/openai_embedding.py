"""OpenAI Embedding implementation."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from src.core.settings import Settings
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class OpenAIEmbedding(BaseEmbedding):
    """Embedding implementation for OpenAI API."""

    def __init__(self, settings: Settings, *, client: Any = None):
        self._settings = settings.embedding
        self._model = self._settings.model or "text-embedding-3-small"
        self._client = client or OpenAI(
            api_key=self._settings.api_key or "dummy",
            base_url=self._settings.base_url or None,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not t.strip() for t in texts):
            raise ValueError("Empty text in batch is not allowed")

        _log.info("OpenAIEmbedding.embed: model=%s, batch=%d", self._model, len(texts))
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]

    def embed_query(self, text: str) -> list[float]:
        embeddings = self.embed([text])
        return embeddings[0]


EmbeddingFactory.register("openai", OpenAIEmbedding)

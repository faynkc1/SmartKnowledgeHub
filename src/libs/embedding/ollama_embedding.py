"""Ollama Embedding implementation via HTTP API."""

from __future__ import annotations

from typing import Any

import httpx

from src.core.settings import Settings
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class OllamaEmbedding(BaseEmbedding):
    """Embedding implementation for local Ollama deployments.

    Supports models like nomic-embed-text, mxbai-embed-large, etc.
    """

    def __init__(self, settings: Settings, *, client: Any = None):
        self._settings = settings.embedding
        self._model = self._settings.model or "nomic-embed-text"
        self._base_url = (
            self._settings.ollama_base_url or "http://localhost:11434"
        ).rstrip("/")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not t.strip() for t in texts):
            raise ValueError("Empty text in batch is not allowed")

        _log.info("OllamaEmbedding.embed: model=%s, batch=%d", self._model, len(texts))
        vectors = []
        with httpx.Client(timeout=60) as client:
            for text in texts:
                resp = client.post(
                    f"{self._base_url}/api/embeddings",
                    json={"model": self._model, "prompt": text},
                )
                resp.raise_for_status()
                data = resp.json()
                vectors.append(data["embedding"])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        embeddings = self.embed([text])
        return embeddings[0]


EmbeddingFactory.register("ollama", OllamaEmbedding)

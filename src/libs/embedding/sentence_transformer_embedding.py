"""Sentence-Transformers local embedding implementation."""

from __future__ import annotations

from src.core.settings import Settings
from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class SentenceTransformerEmbedding(BaseEmbedding):
    """Embedding using local sentence-transformers models (e.g., all-MiniLM-L6-v2, BGE)."""

    def __init__(self, settings: Settings):
        self._model_name = settings.embedding.model or "all-MiniLM-L6-v2"
        _log.info("SentenceTransformerEmbedding: loading %s ...", self._model_name)
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            _log.info("SentenceTransformerEmbedding: loaded %s", self._model_name)
        except ImportError:
            raise ImportError(
                "sentence-transformers package is required for local embeddings. "
                "Install with: pip install sentence-transformers"
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embeddings = self.embed([text])
        return embeddings[0]


EmbeddingFactory.register("sentence-transformers", SentenceTransformerEmbedding)

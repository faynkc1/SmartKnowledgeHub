"""DenseEncoder: batch-encodes chunk texts using the configured Embedding provider."""

from src.core.settings import Settings
from src.core.types import Chunk
from src.libs.embedding.base_embedding import EmbeddingFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class DenseEncoder:
    """Encodes chunk texts into dense vectors via the Embedding provider."""

    def __init__(self, settings: Settings):
        self._embedder = EmbeddingFactory.create(settings)

    def encode(self, chunks: list[Chunk]) -> list[list[float]]:
        """Encode a batch of chunks into dense embedding vectors.

        Args:
            chunks: List of Chunk objects.

        Returns:
            List of embedding vectors (same order as input).
        """
        if not chunks:
            return []

        texts = [c.text for c in chunks]
        _log.info("DenseEncoder.encode: batch=%d", len(texts))
        vectors = self._embedder.embed(texts)
        _log.info("DenseEncoder.encode: produced %d vectors dim=%d", len(vectors), len(vectors[0]) if vectors else 0)
        return vectors

    def encode_query(self, query: str) -> list[float]:
        """Encode a single query string."""
        return self._embedder.embed_query(query)

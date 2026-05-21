"""DenseRetriever: semantic retrieval via vector store + embedding."""

from __future__ import annotations

from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.libs.vector_store.base_vector_store import VectorStoreFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class DenseRetriever:
    """Performs dense (semantic) retrieval using embedding + vector store."""

    def __init__(self, settings: Settings):
        self._encoder = DenseEncoder(settings)
        self._store = VectorStoreFactory.create(settings)

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        filters: dict | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top_k results via dense semantic search.

        Args:
            query: Processed or raw query string.
            top_k: Number of results to return.
            filters: Optional ChromaDB metadata filters.

        Returns:
            List of RetrievalResult sorted by descending score.
        """
        vector = self._encoder.encode_query(query)
        results = self._store.query(vector, top_k=top_k, filters=filters)
        return [
            RetrievalResult(chunk_id=r.id, score=r.score, text=r.text, metadata=r.metadata)
            for r in results
        ]

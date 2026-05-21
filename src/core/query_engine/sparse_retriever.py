"""SparseRetriever: keyword-based retrieval via BM25 index."""

from __future__ import annotations

from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.vector_store.base_vector_store import VectorStoreFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class SparseRetriever:
    """Performs sparse (keyword) retrieval using BM25 index."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._bm25 = BM25Indexer()
        self._store = VectorStoreFactory.create(settings)

    def retrieve(
        self,
        keywords: list[str],
        top_k: int = 20,
        collection: str = "hospital_knowledge",
    ) -> list[RetrievalResult]:
        """Retrieve top_k results via BM25 keyword search.

        Args:
            keywords: List of extracted keywords from QueryProcessor.
            top_k: Number of results to return.
            collection: BM25 collection name.

        Returns:
            List of RetrievalResult sorted by descending BM25 score.
        """
        if not keywords:
            return []

        # Ensure index is loaded
        if self._bm25._doc_count == 0:
            loaded = self._bm25.load(collection)
            if not loaded:
                _log.warning("SparseRetriever: BM25 index not found for collection '%s'", collection)
                return []

        bm25_results = self._bm25.query(keywords, top_k=top_k)

        # Fetch full text/metadata from vector store for each BM25 result
        chunk_ids = [r["chunk_id"] for r in bm25_results]
        records = self._store.get_by_ids(chunk_ids) if chunk_ids else []

        id_to_record = {r["id"]: r for r in records}
        results = []
        for br in bm25_results:
            rec = id_to_record.get(br["chunk_id"], {})
            results.append(
                RetrievalResult(
                    chunk_id=br["chunk_id"],
                    score=br["score"],
                    text=rec.get("text", ""),
                    metadata=rec.get("metadata", {}),
                )
            )
        return results

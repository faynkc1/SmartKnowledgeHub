"""VectorUpserter: writes encoded chunks to vector store with idempotent IDs."""

from __future__ import annotations

import hashlib

from src.core.settings import Settings
from src.core.types import Chunk
from src.libs.vector_store.base_vector_store import VectorRecord, VectorStoreFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class VectorUpserter:
    """Upserts chunks and their dense vectors into the vector store.

    Generates deterministic chunk IDs for idempotent writes.
    """

    def __init__(self, settings: Settings):
        self._store = VectorStoreFactory.create(settings)

    def upsert(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
    ) -> list[str]:
        """Upsert chunks with their dense vectors.

        Args:
            chunks: List of Chunk objects.
            dense_vectors: List of embedding vectors (same order as chunks).

        Returns:
            List of chunk IDs that were upserted.
        """
        if not chunks:
            return []

        records = []
        for chunk, vector in zip(chunks, dense_vectors):
            cid = self._make_record_id(chunk)
            records.append(
                VectorRecord(
                    id=cid,
                    text=chunk.text,
                    vector=vector,
                    metadata=chunk.metadata,
                )
            )

        self._store.upsert(records)
        _log.info("VectorUpserter.upsert: %d records", len(records))
        return [r.id for r in records]

    @staticmethod
    def _make_record_id(chunk: Chunk) -> str:
        """Generate a deterministic ID from chunk metadata."""
        source = chunk.metadata.get("source_path", "")
        chunk_idx = chunk.metadata.get("chunk_index", 0)
        content_hash = hashlib.sha256(chunk.text.encode()).hexdigest()[:8]
        return f"{hashlib.md5(source.encode()).hexdigest()[:8]}_{chunk_idx:04d}_{content_hash}"

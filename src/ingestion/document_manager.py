"""DocumentManager: cross-store document lifecycle management (G2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.core.settings import Settings
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.image_storage import delete_by_doc_hash, list_images
from src.libs.loader.file_integrity import list_processed, remove_record
from src.libs.vector_store.base_vector_store import VectorStoreFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


@dataclass
class DocumentInfo:
    source_path: str
    file_name: str
    chunk_count: int = 0
    file_size: int = 0
    processed_at: float = 0.0


@dataclass
class DeleteResult:
    source_path: str
    chroma_deleted: int = 0
    bm25_deleted: int = 0
    images_deleted: int = 0
    history_cleared: bool = False


class DocumentManager:
    """Manages documents across Chroma + BM25 + ImageStorage + FileIntegrity."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._store = VectorStoreFactory.create(settings)
        self._bm25 = BM25Indexer()

    def list_documents(self) -> list[DocumentInfo]:
        """List all successfully ingested documents."""
        docs = list_processed()
        return [
            DocumentInfo(
                source_path=d["file_path"],
                file_name=Path(d["file_path"]).name,
                chunk_count=d.get("chunk_count", 0),
                file_size=d.get("file_size", 0),
                processed_at=d.get("processed_at", 0),
            )
            for d in docs
        ]

    def delete_document(self, source_path: str) -> DeleteResult:
        """Delete a document and all its chunks/images from all stores."""
        result = DeleteResult(source_path=source_path)

        # 1. Chroma
        try:
            result.chroma_deleted = self._store.delete_by_metadata({"source_path": source_path})
        except Exception as e:
            _log.error("DocumentManager: Chroma delete failed: %s", e)

        # 2. File integrity
        import hashlib
        # Find the hash for this file
        for doc in list_processed():
            if doc["file_path"] == source_path:
                result.history_cleared = remove_record(doc["file_hash"])
                break

        # 3. Images
        doc_hash = hashlib.sha256(source_path.encode()).hexdigest()[:16]
        try:
            result.images_deleted = delete_by_doc_hash(doc_hash)
        except Exception as e:
            _log.error("DocumentManager: Image delete failed: %s", e)

        _log.info("DocumentManager.delete_document: %s → %s", source_path, result)
        return result

    def get_collection_stats(self) -> dict:
        return self._store.get_collection_stats()

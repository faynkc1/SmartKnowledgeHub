"""ChromaDB vector store implementation."""

from __future__ import annotations

import os

import chromadb
from chromadb.api.types import QueryResult as ChromaQueryResult

from src.core.settings import Settings
from src.libs.vector_store.base_vector_store import (
    BaseVectorStore,
    QueryResult,
    VectorRecord,
    VectorStoreFactory,
)
from src.observability.logger import get_logger

_log = get_logger(__name__)


class ChromaStore(BaseVectorStore):
    """Vector store backed by ChromaDB with local persistence.

    Supports multiple collections via the ``collection_name`` override parameter.
    When omitted, defaults to ``settings.vector_store.collection_name``.
    """

    def __init__(self, settings: Settings, collection_name: str | None = None):
        vs = settings.vector_store
        self._persist_dir = vs.persist_directory
        self._collection_name = collection_name or vs.collection_name
        os.makedirs(self._persist_dir, exist_ok=True)

        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        _log.info(
            "ChromaStore: persist_dir=%s, collection=%s, count=%d",
            self._persist_dir,
            self._collection_name,
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_metadata(meta: dict) -> dict:
        """Remove values that ChromaDB doesn't accept (empty lists, nested dicts)."""
        cleaned = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                cleaned[k] = v
            elif isinstance(v, list) and len(v) > 0:
                cleaned[k] = ", ".join(str(x) for x in v)
            elif isinstance(v, dict):
                # Flatten nested dicts to JSON string
                import json
                cleaned[k] = json.dumps(v, ensure_ascii=False)
            # otherwise skip
        return cleaned

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        _log.info("ChromaStore.upsert: %d records", len(records))
        self._collection.upsert(
            ids=[r.id for r in records],
            embeddings=[r.vector for r in records],
            documents=[r.text for r in records],
            metadatas=[self._clean_metadata(r.metadata) for r in records],
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[QueryResult]:
        _log.info("ChromaStore.query: top_k=%d, filters=%s", top_k, filters)
        kwargs: dict = dict(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if filters:
            kwargs["where"] = filters

        raw: ChromaQueryResult = self._collection.query(**kwargs)

        results = []
        if raw["ids"] and raw["ids"][0]:
            for i, cid in enumerate(raw["ids"][0]):
                distance = (raw.get("distances") or [[0.0] * len(raw["ids"][0])])[0][i]
                docs = raw.get("documents") or [[""] * len(raw["ids"][0])]
                metas = raw.get("metadatas") or [[{}] * len(raw["ids"][0])]
                results.append(
                    QueryResult(
                        id=cid,
                        score=round(1.0 - float(distance), 6),
                        text=docs[0][i] or "",
                        metadata=metas[0][i] or {},
                    )
                )

        return results

    def get_by_ids(self, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        raw = self._collection.get(ids=ids, include=["documents", "metadatas"])
        out = []
        for i, cid in enumerate(raw.get("ids", [])):
            out.append({
                "id": cid,
                "text": (raw.get("documents") or [""])[i] or "",
                "metadata": (raw.get("metadatas") or [{}])[i] or {},
            })
        return out

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_metadata(self, metadata_filter: dict) -> int:
        _log.info("ChromaStore.delete_by_metadata: filter=%s", metadata_filter)
        before = self._collection.count()
        self._collection.delete(where=metadata_filter)
        after = self._collection.count()
        return before - after

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_collection_stats(self) -> dict:
        return {
            "name": self._collection_name,
            "persist_dir": self._persist_dir,
            "count": self._collection.count(),
        }


VectorStoreFactory.register("chroma", ChromaStore)

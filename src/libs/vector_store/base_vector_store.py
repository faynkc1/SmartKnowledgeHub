"""VectorStore abstract interface and factory for pluggable vector database backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.core.settings import Settings


@dataclass
class VectorRecord:
    """A single record to upsert into the vector store."""

    id: str
    text: str
    vector: list[float]
    metadata: dict = field(default_factory=dict)


@dataclass
class QueryResult:
    """A single result from a vector store query."""

    id: str
    score: float
    text: str = ""
    metadata: dict = field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract interface for vector database operations."""

    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or update records in the vector store (idempotent)."""
        ...

    @abstractmethod
    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[QueryResult]:
        """Retrieve the top_k most similar records to the query vector.

        Args:
            vector: Query embedding vector.
            top_k: Number of results to return.
            filters: Optional metadata filters.

        Returns:
            List of QueryResult sorted by descending similarity.
        """
        ...

    @abstractmethod
    def get_by_ids(self, ids: list[str]) -> list[dict]:
        """Retrieve records by their IDs.

        Args:
            ids: List of record IDs.

        Returns:
            List of dicts with keys: id, text, metadata.
        """
        ...

    @abstractmethod
    def delete_by_metadata(self, metadata_filter: dict) -> int:
        """Delete records matching metadata filter.

        Returns:
            Number of records deleted.
        """
        ...

    @abstractmethod
    def get_collection_stats(self) -> dict:
        """Return statistics about the collection (count, etc.)."""
        ...


class VectorStoreFactory:
    """Factory for creating VectorStore instances based on settings."""

    _registry: dict[str, type[BaseVectorStore]] = {}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseVectorStore]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseVectorStore:
        provider = settings.vector_store.provider
        if provider not in cls._registry:
            _import_default_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown VectorStore provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider](settings)


def _import_default_providers() -> None:
    try:
        from src.libs.vector_store.chroma_store import ChromaStore  # noqa: F401
    except ImportError:
        pass

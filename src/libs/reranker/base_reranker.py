"""Reranker abstract interface and factory with None fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.core.settings import Settings


@dataclass
class RankedResult:
    """A single ranked result from a reranker."""

    id: str
    score: float
    text: str = ""
    metadata: dict = field(default_factory=dict)


class BaseReranker(ABC):
    """Abstract interface for reranking search results."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int = 10,
    ) -> list[RankedResult]:
        """Rerank a list of candidate results for a given query.

        Args:
            query: The original query string.
            candidates: List of candidate results to rerank.
            top_k: Number of top results to return after reranking.

        Returns:
            Reranked list of up to top_k results.
        """
        ...


class NoneReranker(BaseReranker):
    """Default reranker that preserves the original order (no-op)."""

    def rerank(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int = 10,
    ) -> list[RankedResult]:
        return candidates[:top_k]


class RerankerFactory:
    """Factory for creating Reranker instances based on settings."""

    _registry: dict[str, type[BaseReranker]] = {"none": NoneReranker}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseReranker]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseReranker:
        provider = settings.reranker.provider
        if provider not in cls._registry:
            _import_default_providers()
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown Reranker provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        impl_class = cls._registry[provider]
        if provider == "none":
            return impl_class()
        return impl_class(settings)


def _import_default_providers() -> None:
    try:
        from src.libs.reranker.llm_reranker import LLMReranker  # noqa: F401
    except ImportError:
        pass
    try:
        from src.libs.reranker.cross_encoder_reranker import CrossEncoderReranker  # noqa: F401
    except ImportError:
        pass

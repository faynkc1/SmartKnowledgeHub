"""Core-layer Reranker: orchestrates the libs reranker with fallback logic."""

from __future__ import annotations

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import RetrievalResult
from src.libs.reranker.base_reranker import RankedResult, RerankerFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class RerankerOrchestrator:
    """Core reranking layer: uses libs.reranker backend with graceful fallback."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._reranker = RerankerFactory.create(settings)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        trace: TraceContext | None = None,
    ) -> list[RetrievalResult]:
        """Rerank candidates, falling back to original order on failure.

        Args:
            query: Original user query.
            candidates: Results from HybridSearch.
            top_k: Number of results to return.
            trace: Optional trace context.

        Returns:
            Reranked (or original-order) results.
        """
        if top_k is None:
            top_k = self._settings.reranker.final_k or 10

        if not candidates:
            return []

        # Convert to libs format
        ranked_input = [
            RankedResult(id=r.chunk_id, score=r.score, text=r.text, metadata=r.metadata)
            for r in candidates
        ]

        try:
            reranked = self._reranker.rerank(query, ranked_input, top_k=top_k)
            result = [
                RetrievalResult(
                    chunk_id=rr.id, score=rr.score, text=rr.text, metadata=rr.metadata
                )
                for rr in reranked
            ]
            if trace:
                trace.record_stage(
                    "rerank",
                    method=self._settings.reranker.provider,
                    before_count=len(candidates),
                    after_count=len(result),
                    fallback=False,
                )
            return result
        except Exception as e:
            _log.error("Reranker failed: %s, returning original order", e)
            if trace:
                trace.record_stage(
                    "rerank",
                    method=self._settings.reranker.provider,
                    error=str(e),
                    fallback=True,
                )
            return candidates[:top_k]

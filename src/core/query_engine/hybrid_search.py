"""HybridSearch: orchestrates Dense + Sparse + Fusion into a unified retrieval pipeline.

v1.3: Multi-query expansion support + metadata category pre-filter.
"""

from __future__ import annotations

from src.core.query_engine.dense_retriever import DenseRetriever
from src.core.query_engine.fusion import rrf_fuse
from src.core.query_engine.query_processor import QueryProcessor
from src.core.query_engine.sparse_retriever import SparseRetriever
from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

_log = get_logger(__name__)


class HybridSearch:
    """Unified hybrid search with dense + sparse retrieval and RRF fusion.

    v1.3: Multi-query expansion — when expanded_queries are available,
          retrieves from each variant and merges results.
          Metadata category pre-filter for noise reduction.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._query_processor = QueryProcessor()
        self._dense_retriever = DenseRetriever(settings)
        self._sparse_retriever = SparseRetriever(settings)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        trace: TraceContext | None = None,
    ) -> list[RetrievalResult]:
        """Execute hybrid search with optional query expansion.

        v1.3: Queries are expanded via QueryProcessor, each variant is
        searched independently, and results are merged + deduplicated.

        Args:
            query: Raw user query.
            top_k: Final result count (defaults to settings).
            filters: Optional metadata filters (e.g., {"doc_category": "pricing"}).
            trace: Optional trace context.

        Returns:
            Fused and ranked RetrievalResults.
        """
        if top_k is None:
            top_k = self._settings.retrieval.final_top_k

        ret = self._settings.retrieval
        collection = self._settings.vector_store.collection_name

        # Query processing with expansion (v1.3)
        processed = self._query_processor.process(query, filters)
        if trace:
            trace.record_stage("query_processing", keywords=processed.keywords,
                               expanded_count=len(processed.expanded_queries))

        # Gather expanded queries: original first, then variants
        all_queries = [processed.original] + processed.expanded_queries

        # Retrieve from each query variant and collect results
        all_dense: dict[str, RetrievalResult] = {}
        all_sparse: dict[str, RetrievalResult] = {}

        for q in all_queries:
            # Dense retrieval per variant
            try:
                dense_results = self._dense_retriever.retrieve(
                    q, top_k=ret.dense_top_k, filters=processed.filters
                )
                for r in dense_results:
                    if r.chunk_id not in all_dense or r.score > all_dense[r.chunk_id].score:
                        all_dense[r.chunk_id] = r
            except Exception as e:
                _log.warning("Dense retrieval failed for variant: %s", e)

        # Sparse retrieval (keywords only, once — same keywords for all variants)
        try:
            sparse_results = self._sparse_retriever.retrieve(
                processed.keywords, top_k=ret.sparse_top_k, collection=collection
            )
            for r in sparse_results:
                if r.chunk_id not in all_sparse or r.score > all_sparse[r.chunk_id].score:
                    all_sparse[r.chunk_id] = r
        except Exception as e:
            _log.warning("Sparse retrieval failed: %s", e)

        dense_list = list(all_dense.values())
        sparse_list = list(all_sparse.values())

        if trace:
            trace.record_stage("dense_retrieval", method="embedding",
                               provider=self._settings.embedding.provider,
                               variants=len(all_queries),
                               unique_count=len(dense_list))
            trace.record_stage("sparse_retrieval", method="bm25",
                               unique_count=len(sparse_list))

        # Fallback handling
        if not dense_list and not sparse_list:
            _log.warning("HybridSearch: both retrieval paths returned empty")
            return []
        if not dense_list:
            _log.info("HybridSearch: dense empty, using sparse results only")
            return sparse_list[:top_k]
        if not sparse_list:
            _log.info("HybridSearch: sparse empty, using dense results only")
            return dense_list[:top_k]

        # Fusion
        fused = rrf_fuse(dense_list, sparse_list, k=ret.rrf_k, top_k=top_k)
        if trace:
            trace.record_stage("fusion", method="rrf", k=ret.rrf_k, count=len(fused))

        return fused

    def _apply_metadata_filters(
        self, candidates: list[RetrievalResult], filters: dict
    ) -> list[RetrievalResult]:
        """Post-hoc metadata filter (used as safety net)."""
        if not filters:
            return candidates
        result = []
        for c in candidates:
            match = all(c.metadata.get(k) == v for k, v in filters.items())
            if match:
                result.append(c)
        return result

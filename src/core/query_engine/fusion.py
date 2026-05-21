"""RRF (Reciprocal Rank Fusion) for combining dense and sparse retrieval results."""

from __future__ import annotations

from src.core.types import RetrievalResult
from src.observability.logger import get_logger

_log = get_logger(__name__)


def rrf_fuse(
    dense_results: list[RetrievalResult],
    sparse_results: list[RetrievalResult],
    k: int = 60,
    top_k: int = 10,
) -> list[RetrievalResult]:
    """Fuse two ranked lists using Reciprocal Rank Fusion.

    Args:
        dense_results: Results from dense retriever.
        sparse_results: Results from sparse retriever.
        k: RRF constant (default 60 from literature).
        top_k: Number of final results to return.

    Returns:
        Fused list of RetrievalResult sorted by RRF score descending.
    """
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    metadatas: dict[str, dict] = {}

    for rank, r in enumerate(dense_results, start=1):
        scores[r.chunk_id] = scores.get(r.chunk_id, 0) + 1.0 / (k + rank)
        texts[r.chunk_id] = r.text
        metadatas[r.chunk_id] = r.metadata

    for rank, r in enumerate(sparse_results, start=1):
        scores[r.chunk_id] = scores.get(r.chunk_id, 0) + 1.0 / (k + rank)
        if r.chunk_id not in texts:
            texts[r.chunk_id] = r.text
            metadatas[r.chunk_id] = r.metadata

    # Sort by RRF score descending
    sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for cid, score in sorted_ids[:top_k]:
        results.append(
            RetrievalResult(
                chunk_id=cid,
                score=round(score, 6),
                text=texts.get(cid, ""),
                metadata=metadatas.get(cid, {}),
            )
        )

    _log.info("RRF: dense=%d + sparse=%d → fused=%d", len(dense_results), len(sparse_results), len(results))
    return results

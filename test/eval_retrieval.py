"""Retrieval evaluation: Recall@k, Precision@k, MRR, NDCG@k, Hit@k.

Evaluates the retrieval pipeline (without LLM generation) against golden QA pairs
that have expected_sources and relevant_chunks_hint annotations.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.settings import load_settings
from src.core.query_engine.hybrid_search import HybridSearch
from src.observability.logger import get_logger

_log = get_logger("eval_retrieval")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    for i, rid in enumerate(retrieved):
        if rid in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    dcg = 0.0
    for i, rid in enumerate(retrieved[:k]):
        if rid in relevant:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because log2(1)=0 for rank 0
    ideal_relevant_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_relevant_count))
    return dcg / idcg if idcg > 0 else 0.0


def hit_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    return 1.0 if any(rid in relevant for rid in retrieved[:k]) else 0.0


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def load_golden_qa(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def find_relevant_chunk_ids(hybrid: HybridSearch, hints: list[str]) -> set[str]:
    """Use hint queries to discover relevant chunk IDs from the vector store."""
    relevant_ids: set[str] = set()
    for hint in hints:
        results = hybrid.search(hint, top_k=5)
        for r in results:
            relevant_ids.add(r.chunk_id)
    return relevant_ids


def run_retrieval_eval(
    golden_qa_path: str,
    k_values: tuple[int, ...] = (2, 3, 4, 5),
    output_path: str | None = None,
) -> dict[str, Any]:
    """Run full retrieval evaluation against golden QA data.

    Returns:
        Dict with per-k metrics and per-query details.
    """
    settings = load_settings()
    hybrid = HybridSearch(settings)

    qa_pairs = load_golden_qa(golden_qa_path)
    _log.info("Loaded %d QA pairs for retrieval evaluation", len(qa_pairs))

    # Accumulators
    metrics_per_k = {k: {"recall": [], "precision": [], "ndcg": [], "hit": []} for k in k_values}
    mrr_values: list[float] = []
    per_query: list[dict] = []

    for qa in qa_pairs:
        query = qa["query"]
        hints = qa.get("relevant_chunks_hint", [])

        if not hints:
            _log.warning("Skipping %s: no relevant_chunks_hint", qa["id"])
            continue

        # Find relevant chunk IDs via hint-based retrieval
        relevant_ids = find_relevant_chunk_ids(hybrid, hints)
        if not relevant_ids:
            _log.warning("Skipping %s: no relevant chunks found via hints", qa["id"])
            continue

        # Actual retrieval
        t0 = time.time()
        results = hybrid.search(query, top_k=10)
        elapsed = time.time() - t0

        retrieved_ids = [r.chunk_id for r in results]

        # Compute metrics
        query_metrics = {
            "id": qa["id"],
            "query": query,
            "hops": qa.get("hops", 1),
            "relevant_count": len(relevant_ids),
            "retrieved_count": len(retrieved_ids),
            "elapsed_ms": round(elapsed * 1000, 1),
        }

        for k in k_values:
            r = recall_at_k(relevant_ids, retrieved_ids, k)
            p = precision_at_k(relevant_ids, retrieved_ids, k)
            n = ndcg_at_k(relevant_ids, retrieved_ids, k)
            h = hit_at_k(relevant_ids, retrieved_ids, k)

            metrics_per_k[k]["recall"].append(r)
            metrics_per_k[k]["precision"].append(p)
            metrics_per_k[k]["ndcg"].append(n)
            metrics_per_k[k]["hit"].append(h)

            query_metrics[f"Recall@{k}"] = round(r, 4)
            query_metrics[f"Precision@{k}"] = round(p, 4)
            query_metrics[f"NDCG@{k}"] = round(n, 4)
            query_metrics[f"Hit@{k}"] = round(h, 4)

        mr = mrr(relevant_ids, retrieved_ids)
        mrr_values.append(mr)
        query_metrics["MRR"] = round(mr, 4)

        per_query.append(query_metrics)
        _log.info("%s: MRR=%.3f, Recall@3=%.3f", qa["id"], mr, query_metrics.get("Recall@3", 0))

    # Aggregate
    summary: dict[str, Any] = {
        "num_queries": len(per_query),
        "average_mrr": round(sum(mrr_values) / len(mrr_values), 4) if mrr_values else 0.0,
        "metrics_per_k": {},
    }

    for k in k_values:
        m = metrics_per_k[k]
        n = len(m["recall"])
        summary["metrics_per_k"][f"Recall@{k}"] = round(sum(m["recall"]) / n, 4) if n else 0.0
        summary["metrics_per_k"][f"Precision@{k}"] = round(sum(m["precision"]) / n, 4) if n else 0.0
        summary["metrics_per_k"][f"NDCG@{k}"] = round(sum(m["ndcg"]) / n, 4) if n else 0.0
        summary["metrics_per_k"][f"Hit@{k}"] = round(sum(m["hit"]) / n, 4) if n else 0.0

    # Write output
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump({
                "summary": summary,
                "per_query": per_query,
            }, fh, ensure_ascii=False, indent=2)
        _log.info("Results written to %s", output_path)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    golden_path = os.path.join(
        os.path.dirname(__file__), "test_data", "golden_qa.json"
    )
    output_path = os.path.join(
        os.path.dirname(__file__), "results", "retrieval_results.json"
    )

    print("=" * 60)
    print("Retrieval Evaluation")
    print("=" * 60)
    summary = run_retrieval_eval(golden_path, output_path=output_path)

    print("\n--- Summary ---")
    print(f"Queries evaluated: {summary['num_queries']}")
    print(f"Average MRR: {summary['average_mrr']}")
    print()
    for metric_name, value in summary["metrics_per_k"].items():
        print(f"  {metric_name}: {value}")

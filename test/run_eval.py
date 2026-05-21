#!/usr/bin/env python
"""Main test runner for Smart Knowledge Hub.

Orchestrates:
1. Ingestion check (is the knowledge base populated?)
2. Retrieval evaluation (Recall@k, Precision@k, MRR, NDCG@k, Hit@k)
3. Generation evaluation (Faithfulness, Answer Relevancy via LLM-as-judge)

Usage:
    python test/run_eval.py                    # full evaluation
    python test/run_eval.py --skip-generation  # retrieval only
    python test/run_eval.py --skip-retrieval   # generation only
    python test/run_eval.py --limit 5          # first 5 QA pairs only
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.settings import load_settings
from src.observability.logger import get_logger, write_trace

_log = get_logger("run_eval")


def check_ingestion() -> bool:
    """Check if the knowledge base has been populated."""
    try:
        from src.libs.vector_store.base_vector_store import VectorStoreFactory
        settings = load_settings()
        store = VectorStoreFactory.create(settings)
        stats = store.get_collection_stats()
        count = stats.get("count", 0)
        if count == 0:
            print("\n⚠️  警告: 知识库为空！请先运行摄入命令:")
            print("   python scripts/ingest.py --path dataset/\n")
            return False
        print(f"✅ 知识库已有 {count} 个文档块")
        return True
    except Exception as e:
        print(f"\n⚠️  无法连接知识库: {e}")
        print("   请先运行: python scripts/ingest.py --path dataset/\n")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite")
    parser.add_argument("--skip-retrieval", action="store_true", help="Skip retrieval evaluation")
    parser.add_argument("--skip-generation", action="store_true", help="Skip generation evaluation")
    parser.add_argument("--limit", type=int, default=0, help="Limit QA pairs (0=all)")
    args = parser.parse_args()

    test_dir = Path(__file__).resolve().parent
    golden_path = test_dir / "test_data" / "golden_qa.json"
    results_dir = test_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Smart Knowledge Hub — 自动化评估")
    print("=" * 60)

    # 1. Check ingestion
    if not check_ingestion():
        sys.exit(1)

    overall_start = time.time()
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "retrieval": None,
        "generation": None,
    }

    # 2. Retrieval evaluation
    if not args.skip_retrieval:
        print("\n" + "=" * 60)
        print("  阶段 1/2: 检索评估 (Retrieval Evaluation)")
        print("=" * 60)
        from eval_retrieval import run_retrieval_eval
        t0 = time.time()
        ret_summary = run_retrieval_eval(
            str(golden_path),
            output_path=str(results_dir / "retrieval_results.json"),
        )
        ret_elapsed = time.time() - t0
        report["retrieval"] = ret_summary
        report["retrieval_elapsed_s"] = round(ret_elapsed, 1)

        print(f"\n检索评估完成 ({ret_elapsed:.1f}s)")
        print(f"  评估查询数: {ret_summary['num_queries']}")
        print(f"  平均 MRR: {ret_summary['average_mrr']}")
        for metric, val in ret_summary.get("metrics_per_k", {}).items():
            print(f"  {metric}: {val}")

    # 3. Generation evaluation
    if not args.skip_generation:
        print("\n" + "=" * 60)
        print("  阶段 2/2: 生成评估 (Generation Evaluation)")
        print("=" * 60)
        print("  (需要LLM API，可能产生费用)")
        from eval_generation import run_generation_eval
        t0 = time.time()
        limit = args.limit if args.limit > 0 else 8  # default 8 for generation (cost control)
        gen_summary = run_generation_eval(
            str(golden_path),
            output_path=str(results_dir / "generation_results.json"),
            limit=limit,
        )
        gen_elapsed = time.time() - t0
        report["generation"] = gen_summary
        report["generation_elapsed_s"] = round(gen_elapsed, 1)

        print(f"\n生成评估完成 ({gen_elapsed:.1f}s)")
        print(f"  评估数: {gen_summary['num_evaluated']}")
        print(f"  平均 Faithfulness: {gen_summary['average_faithfulness']}/5")
        print(f"  平均 Relevancy: {gen_summary['average_relevancy']}/5")

    # 4. Write summary report
    overall_elapsed = time.time() - overall_start
    report["total_elapsed_s"] = round(overall_elapsed, 1)

    report_path = results_dir / "summary_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"  评估全部完成! 总耗时: {overall_elapsed:.1f}s")
    print(f"  报告: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

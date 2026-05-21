#!/usr/bin/env python
"""Command-line script for querying the knowledge base.

Usage:
    python scripts/query.py --query "做CT增强前需要注意什么"
    python scripts/query.py --query "放射科在几号楼" --top-k 5 --verbose
    python scripts/query.py --query "MRI禁忌症" --no-rerank
    python scripts/query.py --interactive          # v1.5 multi-turn chat
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.query_engine.hybrid_search import HybridSearch
from src.core.query_engine.reranker import RerankerOrchestrator
from src.core.settings import load_settings
from src.observability.logger import get_logger

_log = get_logger("query")


def main():
    parser = argparse.ArgumentParser(description="Query the knowledge base")
    parser.add_argument("--query", default=None, help="Query text")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Start interactive multi-turn conversation (v1.5)")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results (default 10)")
    parser.add_argument("--collection", default=None, help="Collection name (default from settings)")
    parser.add_argument("--verbose", action="store_true", help="Show detailed retrieval info")
    parser.add_argument("--no-rerank", action="store_true", help="Skip reranking")
    args = parser.parse_args()

    if args.interactive:
        _run_interactive(args.top_k if not args.no_rerank else None)
        return

    if not args.query:
        parser.error("Either --query or --interactive is required")

    settings = load_settings()
    hybrid = HybridSearch(settings)
    reranker = RerankerOrchestrator(settings) if not args.no_rerank else None

    print(f"\nQuery: {args.query}")
    print("-" * 60)

    # Search
    results = hybrid.search(args.query, top_k=args.top_k)

    if not results:
        print("\nNo results found. Please run ingest.py first to index documents.")
        return

    # Optional rerank
    if reranker:
        results = reranker.rerank(args.query, results, top_k=args.top_k)

    # Display results
    print(f"\nTop {len(results)} results:\n")
    for i, r in enumerate(results, 1):
        source = r.metadata.get("source_path", "unknown")
        title = r.metadata.get("title", "")
        chunk_idx = r.metadata.get("chunk_index", "?")
        text_preview = r.text[:200].replace("\n", " ")

        print(f"  [{i}] score={r.score:.4f}  |  {Path(source).name}  (chunk {chunk_idx})")
        if title:
            print(f"      title: {title}")
        print(f"      {text_preview}...")
        print()

    if args.verbose:
        print("\n--- Metadata detail ---")
        for i, r in enumerate(results, 1):
            print(f"\n  [{i}] id={r.chunk_id}")
            for k, v in r.metadata.items():
                if k not in ("images", "image_refs"):
                    print(f"      {k}: {str(v)[:120]}")


def _run_interactive(top_k: int | None = None) -> None:
    """Run multi-turn interactive conversation (v1.5)."""
    from src.core.conversation import ConversationalRAG, generate_session_id

    settings = load_settings()
    rag = ConversationalRAG(settings)
    sid = generate_session_id()
    k = top_k or 5

    print("\n" + "=" * 60)
    print("  智能导诊系统 — 多轮对话模式 (v1.5)")
    print(f"  会话ID: {sid}")
    print("  输入 /help 查看帮助, /quit 退出")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n会话结束。")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("会话结束。")
            rag.end_session(sid)
            break

        if user_input == "/help":
            print("\n命令:")
            print("  /quit    — 结束当前对话")
            print("  /new     — 开始新对话")
            print("  /help    — 显示此帮助\n")
            continue

        if user_input == "/new":
            rag.end_session(sid)
            sid = generate_session_id()
            print(f"\n新会话ID: {sid}\n")
            continue

        # Generate response
        result = rag.chat(sid, user_input, top_k=k)

        if result["is_clarification"]:
            print(f"\n助手(反问): {result['answer']}\n")
        else:
            if result["rewritten_query"] != user_input:
                print(f"\n[改写: {result['rewritten_query']}]")
            print(f"\n助手: {result['answer']}\n")
            if result["sources"]:
                print(f"来源: {len(result['sources'])} 个片段\n")


if __name__ == "__main__":
    main()

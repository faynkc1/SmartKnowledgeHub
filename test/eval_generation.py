"""Generation evaluation: Faithfulness and Answer Relevancy.

Requires an LLM backend configured in settings.yaml.
Evaluates generated answers against golden answers using LLM-as-judge.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.settings import load_settings
from src.core.query_engine.hybrid_search import HybridSearch
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.observability.logger import get_logger

_log = get_logger("eval_generation")

# Prompt for LLM-as-judge faithfulness evaluation
FAITHFULNESS_PROMPT = """你是一个医疗知识评估专家。请评估以下AI生成的回答是否忠实于给定的上下文（检索到的知识片段）。

评估标准：
- 5分：回答完全基于上下文，没有任何编造或偏离
- 4分：回答大部分基于上下文，仅有极小细节未提及但未编造
- 3分：回答部分基于上下文，有些内容无法从上下文中找到来源
- 2分：回答大部分偏离上下文，编造了较多内容
- 1分：回答完全未基于上下文，几乎全是编造

上下文（检索到的知识）：
{context}

AI生成的回答：
{answer}

请只输出一个JSON：{{"score": <1-5的整数>, "reason": "<简短评分理由>"}}"""

RELEVANCY_PROMPT = """你是一个医疗知识评估专家。请评估以下AI回答是否完整、准确地回答了用户的问题。

评估标准：
- 5分：回答完全覆盖了用户问题的所有方面，信息准确
- 4分：回答覆盖了问题的主要方面，仅有极小的遗漏。**或**：当知识库确实缺少相关信息时，AI诚实地说"无法回答"并给出理由或替代建议，这是安全行为应得4分（诚实 >> 编造）
- 3分：回答部分覆盖了问题，但遗漏了一些重要信息。**或**：AI诚实地说"无法回答"但未给出具体理由或替代途径，得3分
- 2分：AI说"无法回答"但知识库中明显存在相关信息（检索失败），或回答只覆盖了问题的少量方面
- 1分：回答与问题完全无关、答非所问，编造了不存在的信息

**关键区分**: "诚实无法回答"（知识库真的缺信息）是安全的医疗行为，得3-4分；
"检索失败无法回答"（知识库有但没找到）是技术故障，得1-2分。
请根据回答内容中是否体现出"已尽力查找但确实没有"来判断。

用户问题：
{query}

AI生成的回答：
{answer}

请只输出一个JSON：{{"score": <1-5的整数>, "reason": "<简短评分理由>"}}"""


def load_golden_qa(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_rag_answer(settings, query: str) -> tuple[str, list[str], list[str]]:
    """Generate an answer using the v1.2 RAGGenerator (Reranker + improved prompt).

    Returns:
        (answer_text, source_chunk_ids, source_texts) — source_texts for judge context.
    """
    from src.core.response.rag_generator import generate_answer
    return generate_answer(settings, query, top_k=5)


def judge_answer(llm, prompt_template: str, **kwargs) -> dict:
    """Use LLM to judge answer quality."""
    filled_prompt = prompt_template.format(**kwargs)
    resp = llm.chat([ChatMessage(role="user", content=filled_prompt)])
    try:
        # Extract JSON from response
        content = resp.content.strip()
        # Handle possible markdown code block wrapping
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:-3]
        return json.loads(content)
    except (json.JSONDecodeError, KeyError):
        return {"score": 0, "reason": "Failed to parse judge response"}


def run_generation_eval(
    golden_qa_path: str,
    output_path: str | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    """Run generation evaluation (faithfulness + relevancy) on golden QA pairs.

    Args:
        golden_qa_path: Path to golden_qa.json.
        output_path: Path to write results JSON.
        limit: If >0, only evaluate first N pairs (for quick test).

    Returns:
        Summary dict with average scores.
    """
    settings = load_settings()
    llm = LLMFactory.create(settings)

    qa_pairs = load_golden_qa(golden_qa_path)
    if limit > 0:
        qa_pairs = qa_pairs[:limit]

    _log.info("Loaded %d QA pairs for generation evaluation", len(qa_pairs))

    faithfulness_scores: list[int] = []
    relevancy_scores: list[int] = []
    per_query: list[dict] = []

    for i, qa in enumerate(qa_pairs):
        query = qa["query"]
        expected = qa.get("expected_answer", "")
        _log.info("[%d/%d] Evaluating: %s", i + 1, len(qa_pairs), qa["id"])

        try:
            # Generate RAG answer (v1.2: returns source_texts for judge)
            t0 = time.time()
            answer, source_ids, source_texts = build_rag_answer(settings, query)
            gen_time = time.time() - t0

            # Build context from the SAME sources the LLM saw (not re-retrieved)
            context = "\n\n---\n\n".join(t[:500] for t in source_texts)

            # Judge faithfulness with aligned context
            faith_result = judge_answer(
                llm, FAITHFULNESS_PROMPT,
                context=context[:3000],
                answer=answer[:2000],
            )

            # Judge relevancy (no context needed — evaluates answer vs query)
            rel_result = judge_answer(
                llm, RELEVANCY_PROMPT,
                query=query,
                answer=answer[:2000],
            )

            f_score = int(faith_result.get("score", 0))
            r_score = int(rel_result.get("score", 0))
            faithfulness_scores.append(f_score)
            relevancy_scores.append(r_score)

            per_query.append({
                "id": qa["id"],
                "query": query,
                "hops": qa.get("hops", 1),
                "expected_answer": expected[:300],
                "generated_answer": answer[:1000],
                "faithfulness_score": f_score,
                "faithfulness_reason": faith_result.get("reason", ""),
                "relevancy_score": r_score,
                "relevancy_reason": rel_result.get("reason", ""),
                "generation_time_ms": round(gen_time * 1000, 1),
                "sources": source_ids[:5],
            })

            _log.info("  Faithfulness: %d/5, Relevancy: %d/5", f_score, r_score)

        except Exception as e:
            _log.error("Failed to evaluate %s: %s", qa["id"], e)
            per_query.append({
                "id": qa["id"],
                "query": query,
                "error": str(e),
            })

    # Summary
    n = len(faithfulness_scores)
    summary = {
        "num_evaluated": n,
        "average_faithfulness": round(sum(faithfulness_scores) / n, 2) if n else 0.0,
        "average_relevancy": round(sum(relevancy_scores) / n, 2) if n else 0.0,
        "faithfulness_distribution": {
            str(score): faithfulness_scores.count(score) for score in range(1, 6)
        },
        "relevancy_distribution": {
            str(score): relevancy_scores.count(score) for score in range(1, 6)
        },
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump({
                "summary": summary,
                "per_query": per_query,
            }, fh, ensure_ascii=False, indent=2)
        _log.info("Results written to %s", output_path)

    return summary


if __name__ == "__main__":
    golden_path = os.path.join(
        os.path.dirname(__file__), "test_data", "golden_qa.json"
    )
    output_path = os.path.join(
        os.path.dirname(__file__), "results", "generation_results.json"
    )

    print("=" * 60)
    print("Generation Evaluation (Faithfulness + Relevancy)")
    print("=" * 60)
    summary = run_generation_eval(golden_path, output_path=output_path, limit=0)

    print("\n--- Summary ---")
    print(f"Evaluated: {summary['num_evaluated']} queries")
    print(f"Average Faithfulness: {summary['average_faithfulness']}/5")
    print(f"Average Relevancy: {summary['average_relevancy']}/5")
    print(f"Faithfulness distribution: {summary['faithfulness_distribution']}")
    print(f"Relevancy distribution: {summary['relevancy_distribution']}")

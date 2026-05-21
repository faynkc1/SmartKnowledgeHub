"""RAG Generator: synthesizes answers from retrieved context with improved prompting.

v1.2 (P0): Added LLM Reranker in the retrieval pipeline (coarse recall → fine rank).
v1.1: Upgraded prompt with multi-source synthesis, partial-knowledge handling,
      sub-question decomposition, and chunk-level citation.
v1.7: Replaced IntentRouter with QueryPlanner (LLM-driven task decomposition).
v1.6: Added IntentRouter + StructuredQueryEngine for mixed structured/unstructured queries.
"""

from __future__ import annotations

from src.core.query_engine.hybrid_search import HybridSearch
from src.core.query_engine.query_planner import PlanTask, QueryPlanner
from src.core.query_engine.reranker import RerankerOrchestrator
from src.core.query_engine.structured_query_engine import StructuredQueryEngine
from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.libs.llm.base_llm import ChatMessage, ChatResponse, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_RAG_SYSTEM_PROMPT = (
    "你是一个医院放射科智能导诊助手。你的任务是根据知识库内容回答患者的问题。"
    "\n\n"
    "核心原则：\n"
    "1. **主动综合**：知识库可能由多个分散的片段组成。"
    "你需要主动从不同片段中提取相关信息并综合成一个完整的回答。"
    "不要因为信息分散在不同片段中就放弃回答。\n"
    "2. **部分知识**：如果你只能回答问题的部分内容（例如知道CT的价格但不知道MRI的），"
    "请先给出你能回答的部分，然后说明哪部分信息缺失。"
    "这比直接说\"无法回答\"更有帮助。\n"
    "3. **多子问题处理**：如果用户同时问了多个问题，请逐一回答每个子问题。\n"
    "4. **诚实边界**：只有在反复检查所有知识片段后，确认完全没有任何相关信息时，"
    "才可以说\"根据现有资料，该问题暂无法回答\"。\n"
    "5. **简洁准确**：回答简洁明了，使用中文。涉及数字、时间、价格的回答要精确。\n"
    "6. **引用标注**：每个关键事实后面标注来源片段编号，格式如 [片段1]。"
    "如果你使用了来自你自身训练数据的常识性补充（而非知识库内容），请注明'此为补充说明，非知识库内容'。\n"
    "7. **结构化数据优先**：当同时提供结构化查询结果和知识库片段时，优先使用结构化查询结果中的精确数据。"
)


class RAGGenerator:
    """Generates answers by synthesizing retrieved context with an LLM.

    v1.7: Replaced IntentRouter with QueryPlanner (LLM-driven task decomposition).
    v1.6: Added IntentRouter + StructuredQueryEngine for mixed intent queries.
    v1.2 (P0): Added LLM Reranker between hybrid search and generation.
    v1.1: Upgraded prompt with multi-source synthesis and sub-question handling.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._hybrid = HybridSearch(settings)
        self._reranker = RerankerOrchestrator(settings)
        self._llm = LLMFactory.create(settings)
        self._query_planner = QueryPlanner(settings)
        self._structured_engine = StructuredQueryEngine(settings)

    def generate(
        self,
        query: str,
        top_k: int = 5,
        stream: bool = False,
        conversation_history: list[ChatMessage] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Generate a RAG answer for a user query.

        v1.7 pipeline: QueryPlanner → route tasks → fuse → generate.
            Tasks can be typed structured (Text-to-SQL) or unstructured (HybridSearch).
        """
        # Step 0: Plan — LLM decomposes query into typed sub-tasks
        plan = self._query_planner.plan(query)

        structured_contexts: list[str] = []
        unstructured_chunks: list[RetrievalResult] = []
        all_sources: list[str] = []
        all_source_texts: list[str] = []

        ret = self._settings.retrieval

        for task in plan.tasks:
            if task.type == "structured":
                s_result = self._structured_engine.execute(task.description)
                if s_result.formatted_text:
                    structured_contexts.append(s_result.formatted_text)
                _log.info(
                    "RAGGenerator: task %s (structured) '%s' → success=%s, rows=%d",
                    task.id, task.description[:60], s_result.success, len(s_result.rows or []),
                )
            else:
                candidates = self._hybrid.search(task.description, top_k=ret.final_top_k)
                reranked = self._reranker.rerank(task.description, candidates, top_k=top_k)
                for r in reranked:
                    if r.chunk_id not in all_sources:
                        unstructured_chunks.append(r)
                        all_sources.append(r.chunk_id)
                        all_source_texts.append(r.text)
                _log.info(
                    "RAGGenerator: task %s (unstructured) '%s' → %d chunks",
                    task.id, task.description[:60], len(reranked),
                )

        # Step 2: Fuse contexts from both paths
        context_parts: list[str] = []

        for sc in structured_contexts:
            context_parts.append(sc)

        if unstructured_chunks:
            chunk_context = self._build_chunk_context(unstructured_chunks)
            context_parts.append(chunk_context)

        context = "\n\n---\n\n".join(context_parts)

        # Step 3: Build prompt with mixed-intent awareness
        user_prompt = self._build_user_prompt(
            query=query,
            context=context,
            chunk_count=len(unstructured_chunks),
            has_structured=len(structured_contexts) > 0,
            is_mixed=plan.is_mixed,
            conversation_history=conversation_history,
        )

        messages = [ChatMessage(role="system", content=_RAG_SYSTEM_PROMPT)]
        if conversation_history:
            messages.extend(conversation_history)
        messages.append(ChatMessage(role="user", content=user_prompt))

        _log.info(
            "RAGGenerator.generate: query=%s, tasks=%d, structured=%d, unstructured=%d, mixed=%s",
            query[:80], len(plan.tasks), len(structured_contexts), len(unstructured_chunks), plan.is_mixed,
        )
        resp = self._llm.chat(messages)
        return resp.content, all_sources, all_source_texts

    @staticmethod
    def _build_chunk_context(chunks: list[RetrievalResult]) -> str:
        """Format unstructured chunks into the legacy segment-marked format."""
        parts = ["知识库检索结果：", ""]
        for i, r in enumerate(chunks):
            snippet = r.text.strip()
            source_name = r.metadata.get("source_path", "未知")[:60]
            parts.append(f"[片段{i+1}] (来源: {source_name})\n{snippet}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _build_user_prompt(
        query: str,
        context: str,
        chunk_count: int,
        has_structured: bool = False,
        is_mixed: bool = False,
        conversation_history: list[ChatMessage] | None = None,
    ) -> str:
        """Build the user prompt with contextual hints."""
        prompt_parts = []

        if has_structured:
            prompt_parts.append("以下包含结构化查询结果和知识库检索片段，请综合回答：")
            prompt_parts.append("")
        else:
            prompt_parts.append(f"知识库内容（共{chunk_count}个相关片段，已按相关性排序）：")

        prompt_parts.append(context)
        prompt_parts.append("")
        prompt_parts.append(f"用户当前问题：{query}")
        prompt_parts.append("")
        prompt_parts.append("请根据以上信息回答用户问题。注意：")

        if has_structured:
            prompt_parts.append("- 结构化查询结果包含精确数据，请优先使用")
            prompt_parts.append("- 如果结构化查询失败或返回空，请结合知识库片段补充")
        if is_mixed:
            prompt_parts.append("- 这是一个包含多个子问题的提问，请逐一回答每个子问题")
        if chunk_count > 0:
            prompt_parts.append("- 如果多个片段包含相关信息，请综合它们")
            prompt_parts.append("- 标注信息来源片段编号，如 [片段1]")
        prompt_parts.append("- 如果只能部分回答，请说明哪些回答了、哪些缺失")
        prompt_parts.append("- 诚实回答，不确定的信息不要编造")

        if conversation_history:
            prompt_parts.append("- 这是多轮对话的后续问题，请结合前面的对话上下文来理解和回答")

        return "\n".join(prompt_parts)


def generate_answer(
    settings: Settings, query: str, top_k: int = 5,
    conversation_history: list[ChatMessage] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Convenience function: generate a RAG answer from settings and query.

    Returns:
        (answer_text, source_chunk_ids, source_texts)
    """
    gen = RAGGenerator(settings)
    return gen.generate(query, top_k=top_k, conversation_history=conversation_history)

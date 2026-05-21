"""RAG Generator: synthesizes answers from retrieved context with improved prompting.

v1.2 (P0): Added LLM Reranker in the retrieval pipeline (coarse recall → fine rank).
v1.1: Upgraded prompt with multi-source synthesis, partial-knowledge handling,
      sub-question decomposition, and chunk-level citation.
"""

from __future__ import annotations

from src.core.query_engine.hybrid_search import HybridSearch
from src.core.query_engine.reranker import RerankerOrchestrator
from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, ChatResponse, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

# v1.2: Added chunk citation rule (principle 6)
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
    "如果你使用了来自你自身训练数据的常识性补充（而非知识库内容），请注明'此为补充说明，非知识库内容'。"
)


class RAGGenerator:
    """Generates answers by synthesizing retrieved context with an LLM.

    v1.2 (P0): Added LLM Reranker between hybrid search and generation.
        Pipeline: HybridSearch(top_k=20) → Reranker(top_20→top_5) → Generate.
    v1.1: Upgraded prompt with multi-source synthesis and sub-question handling.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._hybrid = HybridSearch(settings)
        self._reranker = RerankerOrchestrator(settings)
        self._llm = LLMFactory.create(settings)

    def generate(
        self,
        query: str,
        top_k: int = 5,
        stream: bool = False,
        conversation_history: list[ChatMessage] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Generate a RAG answer for a user query.

        v1.2 pipeline: hybrid(20) → rerank(5) → generate.
        v1.5: Added conversation_history for multi-turn support.

        Args:
            query: User's question.
            top_k: Final number of chunks for generation context (after reranking).
            stream: If True, return a generator (not yet implemented for this LLM).
            conversation_history: Prior user/assistant turns for multi-turn context.

        Returns:
            Tuple of (answer_text, source_chunk_ids, source_texts).
        """
        ret = self._settings.retrieval

        # Stage 1: Coarse recall (HybridSearch → top-20 candidates)
        candidates = self._hybrid.search(
            query,
            top_k=ret.final_top_k,
        )

        # Stage 2: Fine ranking (Reranker → top-k)
        reranked = self._reranker.rerank(
            query,
            candidates,
            top_k=top_k,
        )

        sources = [r.chunk_id for r in reranked]
        source_texts = [r.text for r in reranked]

        # Build context with clear segment markers
        context_parts = []
        for i, r in enumerate(reranked):
            snippet = r.text.strip()
            source_name = r.metadata.get("source_path", "未知")[:60]
            context_parts.append(
                f"[片段{i+1}] (来源: {source_name})\n{snippet}"
            )

        context = "\n\n---\n\n".join(context_parts)

        # Build user prompt with sub-question hints
        user_prompt = self._build_user_prompt(query, context, len(reranked), conversation_history)

        messages = [ChatMessage(role="system", content=_RAG_SYSTEM_PROMPT)]
        if conversation_history:
            messages.extend(conversation_history)
        messages.append(ChatMessage(role="user", content=user_prompt))

        _log.info(
            "RAGGenerator.generate: query=%s, candidates=%d, reranked=%d",
            query[:80], len(candidates), len(reranked),
        )
        resp = self._llm.chat(messages)
        return resp.content, sources, source_texts

    @staticmethod
    def _build_user_prompt(query: str, context: str, chunk_count: int,
                           conversation_history: list[ChatMessage] | None = None) -> str:
        """Build the user prompt with contextual hints."""
        prompt_parts = [
            f"知识库内容（共{chunk_count}个相关片段，已按相关性排序）：",
            context,
            "",
            f"用户当前问题：{query}",
            "",
            "请根据以上知识片段回答用户问题。注意：",
            "- 如果多个片段包含相关信息，请综合它们",
            "- 如果问题包含多个子问题，请逐一回答",
            "- 如果只能部分回答，请说明哪些回答了、哪些缺失",
            "- 标注信息来源片段编号，如 [片段1]",
        ]

        if conversation_history:
            prompt_parts.append(
                "- 这是多轮对话的后续问题，请结合前面的对话上下文来理解和回答"
            )

        # Detect multi-hop: if query contains multiple question marks
        question_marks = query.count("？") + query.count("?")
        if question_marks >= 2:
            prompt_parts.append(
                "- 检测到这是一个包含多个子问题的提问，请务必逐个回答每个子问题"
            )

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

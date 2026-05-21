"""ConversationalRAG: top-level orchestrator for multi-turn RAG (v1.5).

Wires together session management, query rewriting, and RAG generation
into a single chat() entry point.
"""

from __future__ import annotations

from src.core.conversation.query_rewriter import QueryRewriter, RewriterResult
from src.core.conversation.session_manager import ConversationManager, generate_session_id
from src.core.response.rag_generator import RAGGenerator
from src.core.settings import Settings
from src.observability.logger import get_logger

_log = get_logger(__name__)


class ConversationalRAG:
    """Multi-turn RAG orchestrator.

    Usage:
        rag = ConversationalRAG(settings)
        result = rag.chat(session_id, "MRI平扫多少钱？")
        result = rag.chat(session_id, "那增强呢？")  # auto-rewritten
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._session_manager = ConversationManager(settings.conversation)
        self._rewriter = QueryRewriter(settings)
        self._rag_generator = RAGGenerator(settings)
        self._session_manager.start_background_cleanup()

    def chat(self, session_id: str, query: str, top_k: int = 5) -> dict:
        """Handle one turn of a multi-turn conversation.

        Args:
            session_id: Unique session identifier.
            query: Raw user input.
            top_k: Number of chunks for generation context.

        Returns:
            dict with keys:
                answer: str              — response text
                sources: list[str]       — chunk IDs used
                source_texts: list[str]  — chunk texts used
                rewritten_query: str     — query used for retrieval
                is_clarification: bool   — True if answer is a clarifying question
        """
        query = query.strip()
        if not query:
            return {
                "answer": "请输入您的问题。",
                "sources": [],
                "source_texts": [],
                "rewritten_query": query,
                "is_clarification": False,
            }

        # Step 1: Get or create session
        session = self._session_manager.get_or_create_session(session_id)
        turn_count = session.get_turn_count()

        # Step 2: LLM-based query understanding (detect + rewrite + clarify)
        history_text = session.get_history_text(
            self._settings.conversation.max_history_turns
        )
        rewriter_result = self._rewriter.process(query, history_text, turn_count)

        # Step 3: Clarification path — no retrieval needed
        if rewriter_result.action == "clarify":
            clarification = rewriter_result.result_text
            session.add_turn(query, query, clarification)
            return {
                "answer": clarification,
                "sources": [],
                "source_texts": [],
                "rewritten_query": query,
                "is_clarification": True,
            }

        # Step 4: Rewritten query (or original if use_as_is)
        rewritten_query = rewriter_result.result_text

        # Step 5: RAG generation with conversation history
        history_messages = session.get_history_messages(
            self._settings.conversation.max_history_turns
        )
        answer, sources, source_texts = self._rag_generator.generate(
            rewritten_query,
            top_k=top_k,
            conversation_history=history_messages if history_messages else None,
        )

        # Step 6: Store the turn
        session.add_turn(query, rewritten_query, answer)

        return {
            "answer": answer,
            "sources": sources,
            "source_texts": source_texts,
            "rewritten_query": rewritten_query,
            "is_clarification": False,
        }

    def end_session(self, session_id: str) -> None:
        self._session_manager.end_session(session_id)

    def new_session(self) -> str:
        sid = generate_session_id()
        self._session_manager.get_or_create_session(sid)
        return sid

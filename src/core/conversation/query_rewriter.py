"""QueryRewriter: LLM-based query understanding for multi-turn conversations (v1.5).

Combines ambiguity detection + query rewriting + clarification into a single
LLM call. The LLM receives conversation history + current query and outputs
a JSON decision: use_as_is, rewrite, or clarify.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_JSON_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}")


@dataclass
class RewriterResult:
    action: str       # "use_as_is" | "rewrite" | "clarify"
    result_text: str  # rewritten query / clarification text / original query


class QueryRewriter:
    """LLM-based query understanding: detect ambiguity + rewrite or clarify.

    A single LLM call per turn handles the full decision pipeline.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._enabled = settings.conversation.enable_query_rewriting
        self._llm = LLMFactory.create(settings)
        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "query_rewriting.txt"
        )
        self._prompt_template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
        if not self._prompt_template:
            _log.warning("QueryRewriter: prompt template not found, rewriting disabled")

    def process(self, query: str, history_text: str, turn_count: int) -> RewriterResult:
        """Process a user query with conversation context.

        Args:
            query: Raw user input.
            history_text: Formatted conversation history (empty string if no history).
            turn_count: Number of prior turns (0 for first message).

        Returns:
            RewriterResult with action and result_text.
        """
        if not self._enabled or not self._prompt_template:
            return RewriterResult(action="use_as_is", result_text=query)

        try:
            prompt = self._prompt_template.format(history=history_text, query=query)
            resp = self._llm.chat(
                [ChatMessage(role="user", content=prompt)],
                temperature=0.0,
            )
            result = self._parse_response(resp.content, query)
            _log.info(
                "QueryRewriter: action=%s query='%s' -> '%s'",
                result.action, query[:60], result.result_text[:80],
            )
            return result
        except Exception as e:
            _log.warning("QueryRewriter failed, using original query: %s", e)
            return RewriterResult(action="use_as_is", result_text=query)

    @staticmethod
    def _parse_response(raw: str, original_query: str) -> RewriterResult:
        """Parse the LLM JSON response. Falls back to use_as_is on failure."""
        cleaned = raw.strip()

        # Strip markdown code blocks
        _FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
        m = _FENCE_RE.search(cleaned)
        if m:
            cleaned = m.group(1).strip()

        # Try direct parse
        try:
            data = json.loads(cleaned)
            return QueryRewriter._build_result(data, original_query)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON object with regex
        m = _JSON_RE.search(cleaned)
        if m:
            try:
                data = json.loads(m.group())
                return QueryRewriter._build_result(data, original_query)
            except json.JSONDecodeError:
                pass

        # Last resort: look for action keywords in raw text
        lowered = cleaned.lower()
        if '"rewrite"' in lowered or "'rewrite'" in lowered or '改写' in cleaned:
            # Try to find the rewritten query text
            text_match = re.search(r'"text"\s*:\s*"([^"]+)"', cleaned)
            if text_match:
                return RewriterResult(action="rewrite", result_text=text_match.group(1))
        if '"clarify"' in lowered or "'clarify'" in lowered or '反问' in cleaned:
            text_match = re.search(r'"text"\s*:\s*"([^"]+)"', cleaned)
            if text_match:
                return RewriterResult(action="clarify", result_text=text_match.group(1))

        _log.warning("QueryRewriter: could not parse response: %s", raw[:200])
        return RewriterResult(action="use_as_is", result_text=original_query)

    @staticmethod
    def _build_result(data: dict, original_query: str) -> RewriterResult:
        action = data.get("action", "use_as_is")
        text = data.get("text", original_query)

        if action not in ("use_as_is", "rewrite", "clarify"):
            action = "use_as_is"

        if not text or not isinstance(text, str):
            text = original_query

        return RewriterResult(action=action, result_text=text)

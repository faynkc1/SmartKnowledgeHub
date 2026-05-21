"""LLM-based reranker that reads the rerank prompt template."""

from __future__ import annotations

import re
from pathlib import Path

from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.libs.reranker.base_reranker import BaseReranker, RankedResult, RerankerFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class LLMReranker(BaseReranker):
    """Reranker that uses an LLM to score and order candidates."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = LLMFactory.create(settings)
        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "rerank.txt"
        )
        self._prompt_template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    def rerank(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int = 10,
    ) -> list[RankedResult]:
        if not candidates:
            return []

        # Build candidate listing
        candidate_text = ""
        for i, c in enumerate(candidates):
            snippet = c.text[:300].replace("\n", " ")
            candidate_text += f"[{i}] id={c.id} text={snippet}\n"

        prompt = self._prompt_template.format(query=query, candidates=candidate_text)
        if not prompt.strip():
            _log.warning("LLMReranker: empty prompt, falling back to original order")
            return candidates[:top_k]

        try:
            resp = self._llm.chat([ChatMessage(role="user", content=prompt)])
            ranked = self._parse_response(resp.content, candidates)
            return ranked[:top_k]
        except Exception as e:
            _log.error("LLMReranker failed: %s, returning original order", e)
            return candidates[:top_k]

    @staticmethod
    def _parse_response(
        content: str, candidates: list[RankedResult]
    ) -> list[RankedResult]:
        """Parse LLM output like 'candidate_id | score | reason' lines."""
        id_map = {c.id: c for c in candidates}
        ranked = []
        for line in content.strip().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Try "id | score | reason" format
            parts = re.split(r"\s*\|\s*", line, maxsplit=2)
            cid = parts[0].strip()
            score = float(parts[1].strip()) if len(parts) > 1 else 0.0
            if cid in id_map:
                ranked.append(RankedResult(id=cid, score=score, text=id_map[cid].text, metadata=id_map[cid].metadata))
        # Sort by score descending
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked or candidates  # fallback: original order


RerankerFactory.register("llm", LLMReranker)

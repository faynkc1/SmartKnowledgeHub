"""ChunkRefiner: rule-based denoising + optional LLM refinement."""

from __future__ import annotations

import re
from pathlib import Path

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.base_transform import BaseTransform
from src.observability.logger import get_logger

_log = get_logger(__name__)


class ChunkRefiner(BaseTransform):
    """Refines chunks: rule-based denoising, optional LLM rewriting."""

    def __init__(self, settings: Settings):
        self._use_llm = settings.ingestion.chunk_refiner.use_llm
        self._settings = settings
        self._llm = None
        self._prompt_template = ""

        if self._use_llm:
            try:
                from src.libs.llm.base_llm import LLMFactory
                self._llm = LLMFactory.create(settings)
            except Exception as e:
                _log.warning("ChunkRefiner: LLM init failed, using rule-only: %s", e)
                self._use_llm = False

        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "chunk_refinement.txt"
        )
        if prompt_path.exists():
            self._prompt_template = prompt_path.read_text(encoding="utf-8")

    def transform(self, chunks: list[Chunk], trace: TraceContext | None = None) -> list[Chunk]:
        refined = []
        for chunk in chunks:
            try:
                refined_chunk = self._refine_one(chunk)
                refined.append(refined_chunk)
            except Exception as e:
                _log.warning("ChunkRefiner: chunk %s failed, keeping original: %s", chunk.id, e)
                refined.append(chunk)

        if trace:
            trace.record_stage("chunk_refiner", count=len(chunks), use_llm=self._use_llm)
        return refined

    def _refine_one(self, chunk: Chunk) -> Chunk:
        text = self._rule_based_refine(chunk.text)
        method = "rule"

        if self._use_llm and self._llm:
            llm_result = self._llm_refine(text)
            if llm_result:
                text = llm_result
                method = "llm"

        chunk.text = text
        chunk.metadata["refined_by"] = method
        return chunk

    # ------------------------------------------------------------------
    # Rule-based cleaning
    # ------------------------------------------------------------------

    _page_header_re = re.compile(r"^.{,3}\d{1,4}\s*$", re.MULTILINE)
    _page_footer_re = re.compile(r"^[-–—]+\s*\d+\s*[-–—]+$", re.MULTILINE)
    _format_marker_re = re.compile(r"<!--.*?-->|<[^>]+>", re.DOTALL)

    def _rule_based_refine(self, text: str) -> str:
        # Collapse excessive whitespace (but keep paragraph breaks)
        text = re.sub(r"[ \t]{3,}", "  ", text)
        text = re.sub(r"\n{4,}", "\n\n\n", text)

        # Remove obvious page number lines
        text = self._page_header_re.sub("", text)

        # Remove HTML/XML artifacts
        text = self._format_marker_re.sub("", text)

        # Strip leading/trailing whitespace per line but keep structure
        text = text.strip()
        return text

    # ------------------------------------------------------------------
    # LLM refinement
    # ------------------------------------------------------------------

    def _llm_refine(self, text: str) -> str | None:
        if not self._prompt_template or not self._llm:
            return None
        try:
            from src.libs.llm.base_llm import ChatMessage
            prompt = self._prompt_template.replace("{text}", text)
            resp = self._llm.chat([ChatMessage(role="user", content=prompt)])
            return resp.content.strip() or None
        except Exception as e:
            _log.warning("ChunkRefiner._llm_refine failed: %s", e)
            return None

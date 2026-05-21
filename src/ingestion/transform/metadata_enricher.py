"""MetadataEnricher: rule-based + optional LLM metadata enrichment (title/summary/tags)."""

from __future__ import annotations

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.base_transform import BaseTransform
from src.observability.logger import get_logger

_log = get_logger(__name__)


class MetadataEnricher(BaseTransform):
    """Enriches chunk metadata with title, summary, and tags.

    Default: rule-based (first line as title, first 200 chars as summary).
    Optional: LLM-based enrichment for higher quality.
    """

    def __init__(self, settings: Settings):
        self._use_llm = settings.ingestion.chunk_refiner.use_llm  # reuse same flag
        self._llm = None
        if self._use_llm:
            try:
                from src.libs.llm.base_llm import LLMFactory
                self._llm = LLMFactory.create(settings)
            except Exception as e:
                _log.warning("MetadataEnricher: LLM init failed: %s", e)
                self._use_llm = False

    def transform(self, chunks: list[Chunk], trace: TraceContext | None = None) -> list[Chunk]:
        for chunk in chunks:
            try:
                title, summary, tags = self._rule_enrich(chunk.text)

                if self._use_llm and self._llm:
                    llm_title, llm_summary, llm_tags = self._llm_enrich(chunk.text)
                    if llm_title:
                        title = llm_title
                        summary = llm_summary or summary
                        tags = llm_tags or tags
                        chunk.metadata["enriched_by"] = "llm"
                    else:
                        chunk.metadata["enriched_by"] = "rule"
                else:
                    chunk.metadata["enriched_by"] = "rule"

                chunk.metadata["title"] = title
                chunk.metadata["summary"] = summary
                if tags:
                    chunk.metadata["tags"] = tags

            except Exception as e:
                _log.warning("MetadataEnricher: chunk %s failed: %s", chunk.id, e)
                chunk.metadata.setdefault("title", "")
                chunk.metadata.setdefault("summary", "")
                chunk.metadata.setdefault("tags", [])

        if trace:
            trace.record_stage("metadata_enricher", count=len(chunks), use_llm=self._use_llm)
        return chunks

    # ------------------------------------------------------------------
    # Rule-based
    # ------------------------------------------------------------------

    @staticmethod
    def _rule_enrich(text: str) -> tuple[str, str, list[str]]:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        title = lines[0][:120] if lines else ""
        summary = text[:200].replace("\n", " ").strip()
        # Simple keyword-based tags
        tags = []
        if "CT" in text or "计算机体层" in text:
            tags.append("CT")
        if "MR" in text or "磁共振" in text:
            tags.append("MRI")
        if "X线" in text or "DR" in text:
            tags.append("X线")
        if "对比剂" in text or "造影" in text:
            tags.append("对比剂")
        if "医保" in text:
            tags.append("医保")
        if "价格" in text or "费用" in text:
            tags.append("费用")
        if "检查" in text:
            tags.append("检查")
        if "预约" in text:
            tags.append("预约")
        if "报告" in text:
            tags.append("报告")
        return title, summary, tags[:5]

    # ------------------------------------------------------------------
    # LLM-based
    # ------------------------------------------------------------------

    def _llm_enrich(self, text: str) -> tuple[str | None, str | None, list[str] | None]:
        if not self._llm:
            return None, None, None
        try:
            from src.libs.llm.base_llm import ChatMessage
            prompt = (
                "你是一个医学知识库的元数据标注助手。对以下文本片段，请提取：\n"
                "1. 标题 (title)：一个简短的标题\n"
                "2. 摘要 (summary)：一句话概括内容\n"
                "3. 标签 (tags)：3-5个关键词标签\n\n"
                "请用JSON格式回复：{\"title\": \"...\", \"summary\": \"...\", \"tags\": [\"...\"]}\n\n"
                f"文本：\n{text[:1000]}"
            )
            resp = self._llm.chat([ChatMessage(role="user", content=prompt)])
            import json
            data = json.loads(resp.content)
            return data.get("title"), data.get("summary"), data.get("tags", [])
        except Exception as e:
            _log.warning("MetadataEnricher._llm_enrich failed: %s", e)
            return None, None, None

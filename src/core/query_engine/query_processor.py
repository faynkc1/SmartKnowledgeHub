"""QueryProcessor: extracts keywords, expands queries, and parses metadata filters.

v1.3: Added LLM-based query expansion for synonym/paraphrase coverage.
v1.1: jieba Chinese word segmentation.
"""

from __future__ import annotations

import re

from src.observability.logger import get_logger

_log = get_logger(__name__)

_STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "哪",
    "怎么", "什么", "如何", "为什么", "可以", "吗", "呢", "吧", "啊",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
}

_EN_NUM_RE = re.compile(r"[a-zA-Z0-9]+")

# -- Medical synonym mapping (v1.3) --
_MEDICAL_SYNONYMS: dict[str, list[str]] = {
    "ct": ["CT", "计算机体层", "计算机断层"],
    "mri": ["磁共振", "MR", "核磁", "MRI"],
    "平扫": ["非增强", "不打药"],
    "增强": ["增强扫描", "打药", "对比剂"],
    "价格": ["费用", "多少钱", "定价", "收费"],
    "医保": ["报销", "医保支付", "乙类", "甲类"],
    "预约": ["挂号", "约检查", "签到"],
    "报告": ["取报告", "结果", "出结果"],
    "禁食": ["空腹", "不吃东西", "禁食禁饮"],
    "对比剂": ["造影剂", "碘对比剂", "钆对比剂"],
    "备孕": ["怀孕准备", "准备怀孕", "孕前"],
}


class ProcessedQuery:
    """Result of query preprocessing."""

    def __init__(self, original: str, keywords: list[str], filters: dict | None = None,
                 expanded_queries: list[str] | None = None):
        self.original = original
        self.keywords = keywords
        self.filters = filters or {}
        self.expanded_queries = expanded_queries or []


class QueryProcessor:
    """Preprocesses user queries for retrieval.

    v1.3: Added LLM-based query expansion and rule-based synonym injection.
    v1.1: jieba Chinese keyword extraction.
    """

    def process(self, query: str, filters: dict | None = None,
                expand: bool = True) -> ProcessedQuery:
        """Extract keywords and optionally expand the query.

        Args:
            query: Raw user query string.
            filters: Optional explicit metadata filters.
            expand: If True, generate expanded query variants.

        Returns:
            ProcessedQuery with keywords and optional expanded_queries.
        """
        keywords = self._extract_keywords(query)
        expanded = []
        if expand:
            expanded = self._expand_query(query, keywords)
        _log.info("QueryProcessor: query=%s, keywords=%d, expanded=%d",
                  query[:80], len(keywords), len(expanded))
        return ProcessedQuery(
            original=query, keywords=keywords, filters=filters,
            expanded_queries=expanded,
        )

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        query_lower = query.lower()
        try:
            import jieba
            en_spans: list[tuple[int, int, str]] = []
            for m in _EN_NUM_RE.finditer(query_lower):
                en_spans.append((m.start(), m.end(), m.group()))
            placeholder_idx = 0
            protected = query_lower
            for start, end, word in en_spans:
                placeholder = f" __EN{placeholder_idx}__ "
                protected = protected[:start] + placeholder + protected[end:]
                placeholder_idx += 1
            raw_tokens = jieba.lcut(protected)
            placeholder_map = {f"__en{i}__": w for i, (_, _, w) in enumerate(en_spans)}
            seen = set()
            result = []
            for t in raw_tokens:
                t = t.strip()
                if not t:
                    continue
                t_lower = t.lower()
                if t_lower in placeholder_map:
                    word = placeholder_map[t_lower]
                    if word not in _STOPWORDS and word not in seen:
                        seen.add(word)
                        result.append(word)
                elif t not in _STOPWORDS and t not in seen and len(t) > 1:
                    seen.add(t)
                    result.append(t)
            return result
        except ImportError:
            _FALLBACK_RE = re.compile(r"[一-鿿]+|[a-zA-Z0-9]+")
            tokens = _FALLBACK_RE.findall(query_lower)
            seen = set()
            result = []
            for t in tokens:
                if t not in _STOPWORDS and t not in seen and len(t) > 1:
                    seen.add(t)
                    result.append(t)
            return result

    @staticmethod
    def _expand_query(query: str, keywords: list[str]) -> list[str]:
        """Generate expanded query variants using rule-based synonym substitution.

        For each keyword that has known synonyms, creates query variants
        by substituting the synonym. This improves recall without API cost.
        """
        variants: list[str] = []

        # Rule-based: for each keyword with synonyms, create a variant
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in _MEDICAL_SYNONYMS:
                for syn in _MEDICAL_SYNONYMS[kw_lower]:
                    variant = query.replace(kw, syn)
                    if variant != query and variant not in variants:
                        variants.append(variant)

        # Also add a version without question words (more keyword-like)
        clean = query.replace("？", "").replace("?", "").replace("吗", "").replace("呢", "")
        if clean != query:
            variants.append(clean.strip())

        _log.info("QueryProcessor._expand_query: %d variants from '%s'",
                  len(variants), query[:50])
        return variants[:3]  # Cap at 3 variants to avoid query explosion

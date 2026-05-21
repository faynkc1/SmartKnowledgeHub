"""SparseEncoder: computes term statistics for BM25 indexing.

v1.1: Added jieba Chinese word segmentation (was regex-based).
"""

from __future__ import annotations

import re
from collections import Counter

from src.core.types import Chunk
from src.observability.logger import get_logger

_log = get_logger(__name__)

# English + number tokenization (complements jieba for Chinese)
_EN_NUM_RE = re.compile(r"[a-zA-Z0-9]+")

# Lazy-loaded jieba instance
_jieba_loaded = False


def _get_tokenizer():
    """Return the best available tokenizer (jieba > regex fallback)."""
    global _jieba_loaded
    if not _jieba_loaded:
        try:
            import jieba
            _jieba_loaded = True
            return jieba
        except ImportError:
            _log.warning("jieba not installed, falling back to regex tokenizer. "
                         "Install: pip install jieba")
            _jieba_loaded = True
            return None
    try:
        import jieba
        return jieba
    except ImportError:
        return None


class SparseEncoder:
    """Computes term frequency vectors for chunks (BM25 preparation).

    v1.1: Uses jieba for accurate Chinese word segmentation.
    Falls back to regex tokenizer if jieba is not installed.
    """

    def encode(self, chunks: list[Chunk]) -> list[dict[str, float]]:
        """Compute term statistics for each chunk.

        Args:
            chunks: List of Chunk objects.

        Returns:
            List of dicts mapping term -> term_frequency (per chunk).
        """
        results = []
        for chunk in chunks:
            terms = self._tokenize(chunk.text)
            if not terms:
                results.append({})
                continue
            total = len(terms)
            tf = {term: count / total for term, count in Counter(terms).items()}
            results.append(tf)
        _log.info("SparseEncoder.encode: %d chunks processed", len(results))
        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        if not text:
            return []

        text_lower = text.lower()
        tokens: list[str] = []

        jieba = _get_tokenizer()
        if jieba is not None:
            # Use jieba for Chinese segmentation
            # First extract English/numbers to protect them from being split
            en_spans: list[tuple[int, int, str]] = []
            for m in _EN_NUM_RE.finditer(text_lower):
                en_spans.append((m.start(), m.end(), m.group()))

            # Replace English/numbers with placeholders
            placeholder_idx = 0
            protected = text_lower
            for start, end, word in en_spans:
                placeholder = f" __EN{placeholder_idx}__ "
                protected = protected[:start] + placeholder + protected[end:]
                placeholder_idx += 1

            # Segment Chinese portions
            raw_tokens = jieba.lcut(protected)

            # Restore English/numbers and filter
            placeholder_map = {f"__en{i}__": w for i, (_, _, w) in enumerate(en_spans)}
            for t in raw_tokens:
                t = t.strip()
                if not t:
                    continue
                t_lower = t.lower()
                if t_lower in placeholder_map:
                    tokens.append(placeholder_map[t_lower])
                elif len(t) > 1:
                    tokens.append(t)
        else:
            # Fallback: regex-based tokenizer (original behaviour)
            _FALLBACK_RE = re.compile(r"[一-鿿]+|[a-zA-Z0-9]+")
            for t in _FALLBACK_RE.findall(text_lower):
                if len(t) > 1:
                    tokens.append(t)

        return tokens

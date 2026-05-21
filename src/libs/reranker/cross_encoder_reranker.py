"""Cross-Encoder reranker implementation (local model or API-based)."""

from __future__ import annotations

from src.core.settings import Settings
from src.libs.reranker.base_reranker import BaseReranker, RankedResult, RerankerFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)


class CrossEncoderReranker(BaseReranker):
    """Reranker using a cross-encoder model for pairwise scoring.

    Attempts to load a sentence-transformers CrossEncoder model.
    Falls back to original order on failure.
    """

    def __init__(self, settings: Settings):
        self._settings = settings.reranker
        self._model_name = self._settings.model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self._model = None
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
            _log.info("CrossEncoderReranker loaded: %s", self._model_name)
        except Exception as e:
            _log.warning("CrossEncoderReranker init failed: %s, will fallback", e)

    def rerank(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int = 10,
    ) -> list[RankedResult]:
        if not candidates or self._model is None:
            return candidates[:top_k]

        try:
            pairs = [(query, c.text[:500]) for c in candidates]
            scores = self._model.predict(pairs)
            scored = list(zip(candidates, scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            result = []
            for c, s in scored:
                result.append(RankedResult(id=c.id, score=float(s), text=c.text, metadata=c.metadata))
            return result[:top_k]
        except Exception as e:
            _log.error("CrossEncoderReranker.rerank failed: %s", e)
            return candidates[:top_k]


RerankerFactory.register("cross_encoder", CrossEncoderReranker)

"""Abstract base class for chunk transformation steps."""

from abc import ABC, abstractmethod

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk


class BaseTransform(ABC):
    """A transformation step in the ingestion pipeline that mutates/enriches chunks."""

    @abstractmethod
    def transform(self, chunks: list[Chunk], trace: TraceContext | None = None) -> list[Chunk]:
        """Apply transformation to a list of chunks.

        Args:
            chunks: Input chunks to transform.
            trace: Optional trace context for recording stage data.

        Returns:
            Transformed list of chunks (may be same length or different).
        """
        ...

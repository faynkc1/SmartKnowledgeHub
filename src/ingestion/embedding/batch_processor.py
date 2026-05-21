"""BatchProcessor: splits chunks into batches for efficient encoding."""

from __future__ import annotations

import time
from typing import Callable

from src.core.types import Chunk
from src.observability.logger import get_logger

_log = get_logger(__name__)


class BatchProcessor:
    """Processes chunks in batches, driving dense/sparse encoding.

    Supports progress callbacks for pipeline observability.
    """

    def __init__(self, batch_size: int = 32):
        self._batch_size = batch_size

    def process(
        self,
        chunks: list[Chunk],
        dense_fn: Callable[[list[Chunk]], list],
        sparse_fn: Callable[[list[Chunk]], list],
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[list, list]:
        """Process all chunks in batches.

        Args:
            chunks: List of Chunk objects.
            dense_fn: Function to compute dense embeddings for a batch.
            sparse_fn: Function to compute sparse vectors for a batch.
            on_progress: Optional callback(stage_name, current, total).

        Returns:
            Tuple of (dense_results, sparse_results), each a list matching input chunks.
        """
        total = len(chunks)
        dense_results = []
        sparse_results = []

        for i in range(0, total, self._batch_size):
            batch = chunks[i:i + self._batch_size]
            batch_num = i // self._batch_size + 1
            total_batches = (total + self._batch_size - 1) // self._batch_size
            t0 = time.time()

            dense = dense_fn(batch) if dense_fn else [[] for _ in batch]
            sparse = sparse_fn(batch) if sparse_fn else [{} for _ in batch]

            dense_results.extend(dense)
            sparse_results.extend(sparse)

            elapsed = (time.time() - t0) * 1000
            _log.info("BatchProcessor: batch %d/%d (%d chunks) in %.0fms", batch_num, total_batches, len(batch), elapsed)

            if on_progress:
                on_progress("embed", min(i + self._batch_size, total), total)

        return dense_results, sparse_results

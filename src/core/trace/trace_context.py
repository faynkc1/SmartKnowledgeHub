"""Trace context for observability — records pipeline stage timing.

Minimal implementation for Phase C; enhanced in Phase F.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageRecord:
    name: str
    started_at: float
    finished_at: float | None = None
    elapsed_ms: float = 0.0
    details: dict = field(default_factory=dict)


class TraceContext:
    """Lightweight trace context for recording pipeline stage data."""

    def __init__(self, trace_type: str = "query"):
        self.trace_id = str(uuid.uuid4())[:8]
        self.trace_type = trace_type
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.stages: list[StageRecord] = []

    def record_stage(self, name: str, **details: Any) -> None:
        """Record a completed stage with timing and details."""
        now = time.time()
        stage = StageRecord(
            name=name,
            started_at=now,
            finished_at=now,
            elapsed_ms=0,
            details=details,
        )
        self.stages.append(stage)

    def start_stage(self, name: str) -> str:
        """Begin timing a stage; returns a token (the stage name)."""
        self._current_stage_start = time.time()
        self._current_stage_name = name
        return name

    def end_stage(self, name: str, **details: Any) -> None:
        """End timing for a stage."""
        now = time.time()
        elapsed = (now - getattr(self, "_current_stage_start", now)) * 1000
        stage = StageRecord(
            name=name,
            started_at=getattr(self, "_current_stage_start", now),
            finished_at=now,
            elapsed_ms=round(elapsed, 2),
            details=details,
        )
        self.stages.append(stage)

    def finish(self) -> None:
        self.finished_at = time.time()

    def elapsed_ms(self, stage_name: str | None = None) -> float:
        if stage_name:
            for s in self.stages:
                if s.name == stage_name:
                    return s.elapsed_ms
            return 0.0
        if self.finished_at:
            return round((self.finished_at - self.started_at) * 1000, 2)
        return round((time.time() - self.started_at) * 1000, 2)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "trace_type": self.trace_type,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_elapsed_ms": self.elapsed_ms(),
            "stages": [
                {
                    "name": s.name,
                    "elapsed_ms": s.elapsed_ms,
                    "details": s.details,
                }
                for s in self.stages
            ],
        }

"""Structured logging for Smart Knowledge Hub.

Provides get_logger for module-level logging and write_trace for JSON Lines persistence.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Standard logger
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a logger configured for stderr output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# JSON Lines trace persistence (F2)
# ---------------------------------------------------------------------------

_log = get_logger(__name__)


def write_trace(trace_dict: dict, log_dir: str = "logs") -> str:
    """Persist a trace dict as one JSON line in logs/traces.jsonl.

    Args:
        trace_dict: TraceContext.to_dict() output.
        log_dir: Directory for log files.

    Returns:
        Path to the traces file.
    """
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "traces.jsonl")

    # Add write timestamp
    trace_dict["_written_at"] = datetime.now(timezone.utc).isoformat()

    with open(file_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(trace_dict, ensure_ascii=False) + "\n")

    return file_path


def read_traces(log_dir: str = "logs", trace_type: str | None = None, limit: int = 100) -> list[dict]:
    """Read recent traces from the JSON Lines log file.

    Args:
        log_dir: Directory containing traces.jsonl.
        trace_type: Optional filter by trace_type ("query" or "ingestion").
        limit: Max number of traces to return.

    Returns:
        List of trace dicts, most recent first.
    """
    file_path = os.path.join(log_dir, "traces.jsonl")
    if not os.path.exists(file_path):
        return []

    traces = []
    with open(file_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                trace = json.loads(line)
                if trace_type and trace.get("trace_type") != trace_type:
                    continue
                traces.append(trace)
            except json.JSONDecodeError:
                continue

    # Return most recent first
    traces.sort(key=lambda t: t.get("started_at", 0), reverse=True)
    return traces[:limit]

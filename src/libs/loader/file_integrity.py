"""File integrity checker using SHA256 + SQLite for incremental ingestion."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time

from src.observability.logger import get_logger

_log = get_logger(__name__)

_DB_DIR = os.path.join("data", "db")
_DB_PATH = os.path.join(_DB_DIR, "ingestion_history.db")


def _ensure_db() -> None:
    os.makedirs(_DB_DIR, exist_ok=True)


def _get_conn() -> sqlite3.Connection:
    _ensure_db()
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ingestion_history (
            file_hash TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            file_size INTEGER,
            status TEXT NOT NULL CHECK(status IN ('success', 'failed', 'processing')),
            processed_at REAL,
            error_msg TEXT,
            chunk_count INTEGER
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON ingestion_history(status)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_processed ON ingestion_history(processed_at)")
    conn.commit()
    return conn


def compute_sha256(path: str) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def should_skip(file_hash: str) -> bool:
    """Check if file with given hash was already processed successfully."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT status FROM ingestion_history WHERE file_hash = ?",
        (file_hash,),
    ).fetchone()
    conn.close()
    return row is not None and row[0] == "success"


def mark_processing(file_hash: str, file_path: str, file_size: int) -> None:
    conn = _get_conn()
    conn.execute(
        """INSERT OR REPLACE INTO ingestion_history
           (file_hash, file_path, file_size, status, processed_at)
           VALUES (?, ?, ?, 'processing', ?)""",
        (file_hash, file_path, file_size, time.time()),
    )
    conn.commit()
    conn.close()


def mark_success(file_hash: str, file_path: str, file_size: int, chunk_count: int = 0) -> None:
    conn = _get_conn()
    conn.execute(
        """INSERT OR REPLACE INTO ingestion_history
           (file_hash, file_path, file_size, status, processed_at, chunk_count, error_msg)
           VALUES (?, ?, ?, 'success', ?, ?, NULL)""",
        (file_hash, file_path, file_size, time.time(), chunk_count),
    )
    conn.commit()
    conn.close()
    _log.info("mark_success: %s (%d chunks)", file_path, chunk_count)


def mark_failed(file_hash: str, error_msg: str, file_path: str = "") -> None:
    conn = _get_conn()
    conn.execute(
        """INSERT OR REPLACE INTO ingestion_history
           (file_hash, file_path, status, processed_at, error_msg)
           VALUES (?, ?, 'failed', ?, ?)""",
        (file_hash, file_path or "unknown", time.time(), error_msg),
    )
    conn.commit()
    conn.close()
    _log.error("mark_failed: %s — %s", file_hash, error_msg)


def list_processed() -> list[dict]:
    """Return all successfully processed file records."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT file_hash, file_path, file_size, processed_at, chunk_count "
        "FROM ingestion_history WHERE status='success' ORDER BY processed_at DESC"
    ).fetchall()
    conn.close()
    return [
        {"file_hash": r[0], "file_path": r[1], "file_size": r[2], "processed_at": r[3], "chunk_count": r[4]}
        for r in rows
    ]


def remove_record(file_hash: str) -> bool:
    """Remove a record from ingestion history. Returns True if deleted."""
    conn = _get_conn()
    cur = conn.execute("DELETE FROM ingestion_history WHERE file_hash = ?", (file_hash,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted

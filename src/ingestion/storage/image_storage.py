"""ImageStorage: manages image file storage and SQLite-based index."""

from __future__ import annotations

import os
import sqlite3
import time

from src.observability.logger import get_logger

_log = get_logger(__name__)

_DB_DIR = os.path.join("data", "db")
_DB_PATH = os.path.join(_DB_DIR, "image_index.db")


def _ensure_db() -> None:
    os.makedirs(_DB_DIR, exist_ok=True)


def _get_conn() -> sqlite3.Connection:
    _ensure_db()
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS image_index (
            image_id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            collection TEXT,
            doc_hash TEXT,
            page_num INTEGER,
            created_at REAL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_collection ON image_index(collection)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_doc_hash ON image_index(doc_hash)")
    conn.commit()
    return conn


def save_image(image_id: str, file_path: str, collection: str = "default", doc_hash: str = "", page_num: int = 0) -> None:
    """Register an image in the index."""
    conn = _get_conn()
    conn.execute(
        """INSERT OR REPLACE INTO image_index (image_id, file_path, collection, doc_hash, page_num, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (image_id, file_path, collection, doc_hash, page_num, time.time()),
    )
    conn.commit()
    conn.close()


def get_image_path(image_id: str) -> str | None:
    """Look up the file path for an image ID."""
    conn = _get_conn()
    row = conn.execute("SELECT file_path FROM image_index WHERE image_id = ?", (image_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def list_images(collection: str | None = None) -> list[dict]:
    """List all images, optionally filtered by collection."""
    conn = _get_conn()
    if collection:
        rows = conn.execute(
            "SELECT image_id, file_path, collection, doc_hash, page_num, created_at FROM image_index WHERE collection = ? ORDER BY created_at DESC",
            (collection,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT image_id, file_path, collection, doc_hash, page_num, created_at FROM image_index ORDER BY created_at DESC"
        ).fetchall()
    conn.close()
    return [
        {"image_id": r[0], "file_path": r[1], "collection": r[2], "doc_hash": r[3], "page_num": r[4], "created_at": r[5]}
        for r in rows
    ]


def delete_by_doc_hash(doc_hash: str) -> int:
    """Delete all images belonging to a document hash."""
    conn = _get_conn()
    cur = conn.execute("DELETE FROM image_index WHERE doc_hash = ?", (doc_hash,))
    conn.commit()
    deleted = cur.rowcount
    conn.close()
    return deleted

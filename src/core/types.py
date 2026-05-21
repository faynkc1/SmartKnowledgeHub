"""Core data types shared across ingestion and retrieval pipelines.

v1.3: Added doc_category to metadata conventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """Represents a parsed document ready for chunking."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    # metadata conventions:
    #   source_path: str        — original file path
    #   doc_type: str           — "pdf" | "docx" | "xlsx" | "md"
    #   doc_category: str       — v1.3: "nursing_manual"|"faq"|"pricing"|"equipment"|...
    #   title: str              — document title
    #   page_count: int         — number of pages (if applicable)
    #   images: List[dict]      — image references


@dataclass
class Chunk:
    """A single text chunk produced by DocumentChunker."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    start_offset: int = 0
    end_offset: int = 0
    source_ref: str = ""  # references Document.id


@dataclass
class ChunkRecord:
    """A fully encoded chunk ready for storage (dense + sparse vectors)."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    dense_vector: list[float] | None = None
    sparse_vector: dict[str, float] | None = None


@dataclass
class RetrievalResult:
    """A single retrieval result returned from search."""

    chunk_id: str
    score: float
    text: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ImageRef:
    """Reference to an extracted image."""

    id: str
    path: str
    page: int = 0
    text_offset: int = 0
    text_length: int = 0
    position: dict = field(default_factory=dict)

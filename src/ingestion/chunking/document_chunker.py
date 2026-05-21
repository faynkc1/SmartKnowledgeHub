"""DocumentChunker: adapts libs.splitter to produce Chunk objects from Documents.

v1.4: Row-based chunking for table-structured documents (pricing, equipment, faq).
      Detects Markdown tables and plain-text numbered rows, keeps each row atomic.
"""

from __future__ import annotations

import hashlib
import re

from src.core.settings import Settings
from src.core.types import Document, Chunk
from src.libs.splitter.base_splitter import SplitterFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_IMAGE_PLACEHOLDER_RE = re.compile(r"\[IMAGE:\s*(\S+)\]")

# -- Row detection patterns (v1.4) --

# Markdown table row: starts and ends with |
_MD_TABLE_ROW = re.compile(r"^\|.+\|$")

# Plain-text numbered pricing row: digit(s) + space + 10+ digit project code
# Example: "1 012301010010000 X线摄影成像 ..."
_PRICING_ROW = re.compile(r"^(\d{1,3})\s+(\d{8,})\s")

# Section header (## title)
_SECTION_HEADER = re.compile(r"^#{1,3}\s+")

# Categories that use row-based chunking
ROW_BASED_CATEGORIES = {"pricing", "equipment", "faq"}


class DocumentChunker:
    """Splits a Document into Chunk objects using the configured Splitter.

    v1.4: Row-based chunking for table documents.
          Prose documents continue using RecursiveSplitter.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._splitter = SplitterFactory.create(settings)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split_document(self, document: Document) -> list[Chunk]:
        """Split a Document into a list of Chunk objects.

        v1.4: Routes to row-based or recursive splitting based on doc_category.
        """
        category = document.metadata.get("doc_category", "")
        if category in ROW_BASED_CATEGORIES:
            return self._split_rows(document)
        return self._split_recursive(document)

    # ------------------------------------------------------------------
    # Recursive splitting (prose documents)
    # ------------------------------------------------------------------

    def _split_recursive(self, document: Document) -> list[Chunk]:
        texts = self._splitter.split_text(document.text)
        chunks = []
        offset = 0
        for idx, text in enumerate(texts):
            chunk_id = self._generate_chunk_id(document.id, idx, text)
            metadata = self._inherit_metadata(document, idx, text)
            chunks.append(
                Chunk(
                    id=chunk_id, text=text, metadata=metadata,
                    start_offset=offset, end_offset=offset + len(text),
                    source_ref=document.id,
                )
            )
            offset += len(text)
        _log.info("DocumentChunker._split_recursive: %d chunks from %s", len(chunks), document.id)
        return chunks

    # ------------------------------------------------------------------
    # Row-based splitting (table documents — v1.4)
    # ------------------------------------------------------------------

    def _split_rows(self, document: Document) -> list[Chunk]:
        """Split a table-structured document row-by-row.

        Detects two table formats:
        1. Markdown tables (| col1 | col2 |) — each data row gets its own chunk
        2. Plain-text numbered rows (1 012301010010000 X线摄影成像 ...) —
           each logical row (possibly spanning multiple physical lines) gets a chunk

        Non-table prose sections within the document are split with RecursiveSplitter.
        """
        text = document.text
        lines = text.split("\n")

        # Phase 1: Detect which strategy to use
        md_table_count = sum(1 for line in lines if _MD_TABLE_ROW.match(line.strip()))
        pricing_row_count = sum(1 for line in lines if _PRICING_ROW.match(line.strip()))

        if md_table_count > 5:
            chunks = self._split_markdown_table(document, lines)
        elif pricing_row_count > 3:
            chunks = self._split_pricing_rows(document, lines)
        else:
            # Fallback — few or no table rows detected, use recursive
            chunks = self._split_recursive(document)

        _log.info(
            "DocumentChunker._split_rows: %d chunks from %s (md_rows=%d, pricing_rows=%d)",
            len(chunks), document.id, md_table_count, pricing_row_count,
        )
        return chunks

    # ------------------------------------------------------------------
    # Strategy 1: Markdown table rows (equipment, faq)
    # ------------------------------------------------------------------

    def _split_markdown_table(self, document: Document, lines: list[str]) -> list[Chunk]:
        """Split Markdown table documents row-by-row.

        Each data row becomes a chunk with header context.
        Non-table lines are grouped and split recursively.
        """
        chunks = []
        header_lines: list[str] = []
        prose_buffer: list[str] = []
        in_table = False
        separator_seen = False
        chunk_idx = 0

        def flush_prose():
            nonlocal chunk_idx
            if not prose_buffer:
                return
            prose_text = "\n".join(prose_buffer)
            for sub_text in self._splitter.split_text(prose_text):
                cid = self._generate_chunk_id(document.id, chunk_idx, sub_text)
                meta = self._inherit_metadata(document, chunk_idx, sub_text)
                chunks.append(Chunk(id=cid, text=sub_text, metadata=meta, source_ref=document.id))
                chunk_idx += 1
            prose_buffer.clear()

        for line in lines:
            stripped = line.strip()

            # Detect table row
            if _MD_TABLE_ROW.match(stripped):
                flush_prose()
                # Check if separator row
                if re.match(r"^\|[\s\-:|]+\|$", stripped):
                    separator_seen = True
                    continue
                if not separator_seen:
                    # Table header
                    header_lines.append(stripped)
                else:
                    # Data row — create chunk with header context
                    header_text = "\n".join(header_lines) if header_lines else ""
                    row_text = f"{header_text}\n{stripped}" if header_text else stripped
                    cid = self._generate_chunk_id(document.id, chunk_idx, row_text)
                    meta = self._inherit_metadata(document, chunk_idx, row_text)
                    chunks.append(Chunk(id=cid, text=row_text, metadata=meta, source_ref=document.id))
                    chunk_idx += 1
                in_table = True
                continue

            # Not a table row
            if in_table and not stripped:
                # Empty line after table — end table section
                in_table = False
                separator_seen = False
                header_lines.clear()
                continue

            if not in_table:
                prose_buffer.append(line)

        # Flush remaining prose
        flush_prose()

        return chunks

    # ------------------------------------------------------------------
    # Strategy 2: Plain-text numbered rows (pricing MD/PDF)
    # ------------------------------------------------------------------

    def _split_pricing_rows(self, document: Document, lines: list[str]) -> list[Chunk]:
        """Split pricing documents by detecting numbered rows.

        A logical row starts with a line matching `^\d+\s+\d{10,}` and
        continues until the next such line (may span multiple physical lines).
        """
        chunks = []
        chunk_idx = 0
        current_row_lines: list[str] = []
        preamble_lines: list[str] = []

        # Collect preamble (everything before first numbered row)
        row_started = False

        for line in lines:
            stripped = line.strip()
            is_row_start = bool(_PRICING_ROW.match(stripped))

            if is_row_start:
                # Flush previous row
                if current_row_lines:
                    row_text = self._merge_row_lines(current_row_lines)
                    cid = self._generate_chunk_id(document.id, chunk_idx, row_text)
                    meta = self._inherit_metadata(document, chunk_idx, row_text)
                    chunks.append(Chunk(id=cid, text=row_text, metadata=meta, source_ref=document.id))
                    chunk_idx += 1

                if not row_started:
                    # Flush preamble as prose chunks
                    row_started = True
                    if preamble_lines:
                        preamble_text = "\n".join(preamble_lines)
                        for sub_text in self._splitter.split_text(preamble_text):
                            cid = self._generate_chunk_id(document.id, chunk_idx, sub_text)
                            meta = self._inherit_metadata(document, chunk_idx, sub_text)
                            chunks.append(Chunk(id=cid, text=sub_text, metadata=meta, source_ref=document.id))
                            chunk_idx += 1
                        preamble_lines.clear()

                current_row_lines = [line]
            elif row_started:
                # Check if this is a section header (starts a new non-table section)
                if _SECTION_HEADER.match(stripped) and len(stripped) < 100:
                    # Flush current row and treat as new section
                    if current_row_lines:
                        row_text = self._merge_row_lines(current_row_lines)
                        cid = self._generate_chunk_id(document.id, chunk_idx, row_text)
                        meta = self._inherit_metadata(document, chunk_idx, row_text)
                        chunks.append(Chunk(id=cid, text=row_text, metadata=meta, source_ref=document.id))
                        chunk_idx += 1
                        current_row_lines = []
                    row_started = False
                    preamble_lines.append(line)
                else:
                    # Continuation of current logical row
                    current_row_lines.append(line)
            else:
                preamble_lines.append(line)

        # Flush last row
        if current_row_lines:
            row_text = self._merge_row_lines(current_row_lines)
            cid = self._generate_chunk_id(document.id, chunk_idx, row_text)
            meta = self._inherit_metadata(document, chunk_idx, row_text)
            chunks.append(Chunk(id=cid, text=row_text, metadata=meta, source_ref=document.id))
            chunk_idx += 1

        # Flush trailing prose
        if preamble_lines:
            preamble_text = "\n".join(preamble_lines)
            for sub_text in self._splitter.split_text(preamble_text):
                cid = self._generate_chunk_id(document.id, chunk_idx, sub_text)
                meta = self._inherit_metadata(document, chunk_idx, sub_text)
                chunks.append(Chunk(id=cid, text=sub_text, metadata=meta, source_ref=document.id))
                chunk_idx += 1

        return chunks

    @staticmethod
    def _merge_row_lines(lines: list[str]) -> str:
        """Merge multiple physical lines of a logical table row into one text.

        Removes excessive whitespace but preserves the column structure.
        """
        parts = []
        for line in lines:
            stripped = line.strip()
            if stripped:
                parts.append(stripped)
        return " ".join(parts)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_chunk_id(doc_id: str, index: int, text: str) -> str:
        text_hash = hashlib.sha256(text.encode()).hexdigest()[:8]
        return f"{doc_id}_{index:04d}_{text_hash}"

    @staticmethod
    def _inherit_metadata(document: Document, chunk_index: int, chunk_text: str) -> dict:
        meta = dict(document.metadata)
        meta["chunk_index"] = chunk_index
        doc_images = document.metadata.get("images", [])
        if doc_images:
            found_ids = set(m.group(1) for m in _IMAGE_PLACEHOLDER_RE.finditer(chunk_text))
            chunk_images = [img for img in doc_images if img["id"] in found_ids]
            if chunk_images:
                meta["images"] = chunk_images
                meta["image_refs"] = [img["id"] for img in chunk_images]
        return meta

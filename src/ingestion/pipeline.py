"""Ingestion Pipeline: orchestrates the full document ingestion workflow."""

from __future__ import annotations

import os
from pathlib import Path

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Document, Chunk
from src.ingestion.chunking.document_chunker import DocumentChunker
from src.ingestion.embedding.batch_processor import BatchProcessor
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.image_storage import save_image
from src.ingestion.storage.vector_upserter import VectorUpserter
from src.ingestion.transform.chunk_refiner import ChunkRefiner
from src.ingestion.transform.image_captioner import ImageCaptioner
from src.ingestion.transform.metadata_enricher import MetadataEnricher
from src.libs.loader.file_integrity import (
    compute_sha256,
    mark_failed,
    mark_processing,
    mark_success,
    should_skip,
)
from src.observability.logger import get_logger

_log = get_logger(__name__)


class IngestionPipeline:
    """Orchestrates the full ingestion workflow:

    integrity check → load → split → transform (refine + enrich + caption)
    → encode (dense + sparse) → store (vector + BM25 + images)
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._chunker = DocumentChunker(settings)
        self._refiner = ChunkRefiner(settings)
        self._enricher = MetadataEnricher(settings)
        self._captioner = ImageCaptioner(settings)
        self._dense_encoder = DenseEncoder(settings)
        self._sparse_encoder = SparseEncoder()
        self._batch_processor = BatchProcessor(settings.ingestion.batch_size)
        self._bm25_indexer = BM25Indexer()
        self._vector_upserter = VectorUpserter(settings)

    def run(
        self,
        file_path: str,
        collection: str = "default",
        force: bool = False,
        on_progress: callable | None = None,
    ) -> dict:
        """Run the full ingestion pipeline on a single file.

        Args:
            file_path: Path to the document file.
            collection: Collection name for vector store / BM25 index.
            force: If True, re-ingest even if SHA256 hasn't changed.
            on_progress: Optional callback(stage_name, current, total).

        Returns:
            Dict with summary: {file, chunks, vectors, status}.
        """
        trace = TraceContext(trace_type="ingestion")
        summary = {"file": file_path, "chunks": 0, "status": "unknown"}

        try:
            # --- Integrity check ---
            abs_path = os.path.abspath(file_path)
            if not os.path.exists(abs_path):
                raise FileNotFoundError(f"File not found: {abs_path}")

            file_hash = compute_sha256(abs_path)
            file_size = os.path.getsize(abs_path)

            if not force and should_skip(file_hash):
                _log.info("Pipeline: skipping unchanged file %s", abs_path)
                summary["status"] = "skipped"
                trace.finish()
                return summary

            mark_processing(file_hash, abs_path, file_size)
            if on_progress:
                on_progress("integrity", 1, 1)

            # --- Load ---
            trace.start_stage("load")
            document = self._load_document(abs_path)
            trace.end_stage("load", method=self._detect_loader(abs_path), source=abs_path)
            if on_progress:
                on_progress("load", 1, 1)

            # --- Split ---
            trace.start_stage("split")
            chunks = self._chunker.split_document(document)
            trace.end_stage("split", method="recursive", chunk_count=len(chunks))
            if on_progress:
                on_progress("split", len(chunks), len(chunks))

            # --- Transform ---
            trace.start_stage("transform")
            chunks = self._refiner.transform(chunks, trace)
            chunks = self._enricher.transform(chunks, trace)
            chunks = self._captioner.transform(chunks, trace)
            trace.end_stage("transform", chunk_count=len(chunks))
            if on_progress:
                on_progress("transform", len(chunks), len(chunks))

            # --- Encode ---
            trace.start_stage("embed")
            chunk_ids = [c.id for c in chunks]
            dense_vecs, sparse_vecs = self._batch_processor.process(
                chunks,
                dense_fn=lambda batch: self._dense_encoder.encode(batch),
                sparse_fn=lambda batch: self._sparse_encoder.encode(batch),
                on_progress=on_progress,
            )
            trace.end_stage("embed", dense_count=len(dense_vecs), sparse_count=len(sparse_vecs))

            # --- Store (vector) ---
            trace.start_stage("upsert_vector")
            self._vector_upserter.upsert(chunks, dense_vecs)
            trace.end_stage("upsert_vector", method="chroma", count=len(chunks))

            # --- Store (BM25) ---
            trace.start_stage("upsert_bm25")
            # Load existing index first so we accumulate across files
            self._bm25_indexer.load(collection)
            self._bm25_indexer.add(chunk_ids, sparse_vecs)
            self._bm25_indexer.save(collection)
            trace.end_stage("upsert_bm25", count=len(chunks))

            # --- Store (images) ---
            doc_images = document.metadata.get("images", [])
            if doc_images:
                trace.start_stage("store_images")
                for img in doc_images:
                    save_image(img["id"], img["path"], collection, document.id, img.get("page", 0))
                trace.end_stage("store_images", count=len(doc_images))

            # --- Success ---
            mark_success(file_hash, abs_path, file_size, len(chunks))
            summary["chunks"] = len(chunks)
            summary["vectors"] = len(dense_vecs)
            summary["images"] = len(doc_images)
            summary["status"] = "success"
            trace.finish()

        except Exception as e:
            _log.error("Pipeline failed for %s: %s", file_path, e)
            try:
                mark_failed(file_hash, str(e), abs_path)
            except Exception:
                pass
            summary["status"] = "failed"
            summary["error"] = str(e)
            trace.finish()

        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_document(path: str) -> Document:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            from src.libs.loader.pdf_loader import PdfLoader
            doc = PdfLoader().load(path)
        elif ext in (".docx", ".doc"):
            from src.libs.loader.docx_loader import DocxLoader
            doc = DocxLoader().load(path)
        elif ext in (".xlsx", ".xls"):
            from src.libs.loader.xlsx_loader import XlsxLoader
            doc = XlsxLoader().load(path)
        elif ext in (".md", ".txt"):
            from src.libs.loader.md_loader import MarkdownLoader
            doc = MarkdownLoader().load(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        # v1.3: Inject document category for metadata pre-filtering
        doc.metadata["doc_category"] = IngestionPipeline._classify_document(path)
        return doc

    @staticmethod
    def _classify_document(path: str) -> str:
        """Classify a document into a category based on filename."""
        fname = Path(path).stem.lower()
        if "护理" in fname and ("手册" in fname or "工作" in fname):
            return "nursing_manual"
        if "设备" in fname or "分布" in fname:
            return "equipment"
        if "文化墙" in fname or "文化" in fname:
            return "culture"
        if "风险告知" in fname or "植入物" in fname or "磁共振检查" in fname:
            return "risk_consent"
        if "学科简介" in fname or "学科" in fname:
            return "expert_intro"
        if "日常素材" in fname or "综合组" in fname or "问答" in fname:
            return "faq"
        if "医保" in fname:
            return "pricing"
        return "general"

    @staticmethod
    def _detect_loader(path: str) -> str:
        ext = Path(path).suffix.lower()
        return {".pdf": "pdf_loader", ".docx": "docx_loader", ".doc": "docx_loader",
                ".xlsx": "xlsx_loader", ".xls": "xlsx_loader",
                ".md": "md_loader", ".txt": "md_loader"}.get(ext, "unknown")

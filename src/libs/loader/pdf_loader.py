"""PDF document loader using PyMuPDF (fitz) for text extraction."""

import hashlib
import os
import re
from pathlib import Path

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.observability.logger import get_logger

_log = get_logger(__name__)


class PdfLoader(BaseLoader):
    """Load PDF documents, extracting text and embedded images."""

    def __init__(self, extract_images: bool = True):
        self._extract_images = extract_images

    def load(self, path: str) -> Document:
        import fitz  # pymupdf

        _log.info("PdfLoader.load: %s", path)
        doc_id = hashlib.sha256(path.encode()).hexdigest()[:16]
        doc = fitz.open(path)

        full_text_parts = []
        images_meta = []
        page_count = len(doc)

        for page_idx, page in enumerate(doc):
            page_text = page.get_text("text")
            full_text_parts.append(page_text)

            # Extract embedded images
            if self._extract_images:
                for img_idx, img in enumerate(page.get_images(full=True)):
                    xref = img[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        img_ext = base_image["ext"]
                        img_hash = hashlib.sha256(image_bytes).hexdigest()[:12]
                        img_id = f"{doc_id}_{page_idx}_{img_hash}"

                        img_dir = os.path.join("data", "images", doc_id)
                        os.makedirs(img_dir, exist_ok=True)
                        img_path = os.path.join(img_dir, f"{img_id}.{img_ext}")
                        with open(img_path, "wb") as fh:
                            fh.write(image_bytes)

                        # Insert placeholder in text
                        placeholder = f"\n[IMAGE: {img_id}]\n"
                        images_meta.append({
                            "id": img_id,
                            "path": img_path,
                            "page": page_idx,
                            "text_offset": 0,  # will be set after full_text assembly
                            "text_length": len(placeholder),
                            "position": {"page": page_idx, "xref": xref},
                        })
                    except Exception as e:
                        _log.warning("PdfLoader: failed to extract image xref=%d: %s", xref, e)

        doc.close()

        # Assemble full text with image placeholders
        # For simplicity, append image placeholders after each page's text
        full_text = ""
        for page_idx, page_text in enumerate(full_text_parts):
            full_text += page_text + "\n"
            # Add placeholders for images found on this page
            for img_meta in images_meta:
                if img_meta["page"] == page_idx:
                    placeholder = f"[IMAGE: {img_meta['id']}]"
                    img_meta["text_offset"] = len(full_text)
                    full_text += placeholder + "\n"

        # Clean up excessive whitespace
        full_text = re.sub(r"\n{4,}", "\n\n\n", full_text)
        full_text = re.sub(r" {3,}", "  ", full_text)

        # Extract title from first non-empty line
        lines = [l.strip() for l in full_text.split("\n") if l.strip()]
        title = lines[0][:100] if lines else Path(path).stem

        return Document(
            id=doc_id,
            text=full_text,
            metadata={
                "source_path": str(path),
                "doc_type": "pdf",
                "title": title,
                "page_count": page_count,
                "images": images_meta,
            },
        )

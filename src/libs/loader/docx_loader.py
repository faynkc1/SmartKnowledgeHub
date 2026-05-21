"""DOCX document loader."""

import hashlib
from pathlib import Path

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.observability.logger import get_logger

_log = get_logger(__name__)


class DocxLoader(BaseLoader):
    """Load DOCX documents using python-docx."""

    def load(self, path: str) -> Document:
        _log.info("DocxLoader.load: %s", path)
        doc_id = hashlib.sha256(path.encode()).hexdigest()[:16]

        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(path)
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    # Preserve heading structure
                    if para.style.name.startswith("Heading"):
                        level = para.style.name.split()[-1]
                        try:
                            level_num = int(level)
                            prefix = "#" * level_num
                        except ValueError:
                            prefix = "##"
                        paragraphs.append(f"{prefix} {para.text.strip()}")
                    else:
                        paragraphs.append(para.text.strip())

            # Also extract tables
            for table in doc.tables:
                table_text = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    table_text.append(" | ".join(cells))
                paragraphs.append("\n" + "\n".join(table_text) + "\n")

            full_text = "\n\n".join(paragraphs)

            title = Path(path).stem
            if doc.paragraphs and doc.paragraphs[0].text.strip():
                title = doc.paragraphs[0].text.strip()[:100]

            return Document(
                id=doc_id,
                text=full_text,
                metadata={
                    "source_path": str(path),
                    "doc_type": "docx",
                    "title": title,
                },
            )
        except ImportError:
            raise ImportError("python-docx package is required for DOCX loading. Install: pip install python-docx")

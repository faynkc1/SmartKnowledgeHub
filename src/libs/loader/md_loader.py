"""Markdown / plain-text document loader."""

import hashlib
from pathlib import Path

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.observability.logger import get_logger

_log = get_logger(__name__)


class MarkdownLoader(BaseLoader):
    """Load Markdown and plain-text files directly."""

    def load(self, path: str) -> Document:
        _log.info("MarkdownLoader.load: %s", path)
        doc_id = hashlib.sha256(path.encode()).hexdigest()[:16]

        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()

        # Extract title from first heading or filename
        title = Path(path).stem
        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()[:100]
                break

        return Document(
            id=doc_id,
            text=text,
            metadata={
                "source_path": str(path),
                "doc_type": "md",
                "title": title,
            },
        )

"""XLSX document loader for structured spreadsheet data.

For the hospital FAQ dataset, converts each sheet into a markdown table.
"""

import hashlib
from pathlib import Path

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.observability.logger import get_logger

_log = get_logger(__name__)


class XlsxLoader(BaseLoader):
    """Load XLSX spreadsheets, converting each sheet to Markdown."""

    def load(self, path: str) -> Document:
        _log.info("XlsxLoader.load: %s", path)
        doc_id = hashlib.sha256(path.encode()).hexdigest()[:16]

        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportError("openpyxl package required. Install: pip install openpyxl")

        wb = load_workbook(path, data_only=True)
        all_parts = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            # Add sheet header
            all_parts.append(f"## {sheet_name}\n")

            # Convert to markdown table
            # Filter out fully empty rows
            valid_rows = [row for row in rows if any(cell is not None and str(cell).strip() for cell in row)]

            if not valid_rows:
                continue

            # Header row
            header = valid_rows[0]
            header_cells = [str(c) if c is not None else "" for c in header]
            all_parts.append("| " + " | ".join(header_cells) + " |")
            all_parts.append("| " + " | ".join(["---"] * len(header_cells)) + " |")

            # Data rows
            for row in valid_rows[1:]:
                cells = [str(c).replace("\n", " ") if c is not None else "" for c in row]
                # Pad to header length
                while len(cells) < len(header_cells):
                    cells.append("")
                all_parts.append("| " + " | ".join(cells[:len(header_cells)]) + " |")

            all_parts.append("")

        wb.close()

        full_text = "\n".join(all_parts)
        title = Path(path).stem

        return Document(
            id=doc_id,
            text=full_text,
            metadata={
                "source_path": str(path),
                "doc_type": "xlsx",
                "title": title,
                "sheets": wb.sheetnames,
            },
        )

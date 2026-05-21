"""Extract table schema information from structured data files (XLSX / DOCX tables)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.observability.logger import get_logger

_log = get_logger(__name__)


@dataclass
class ColumnSchema:
    name: str
    dtype: str = "VARCHAR"
    nullable: bool = True
    sample_values: list[str] = field(default_factory=list)
    description: str = ""
    non_null_count: int = 0
    total_rows: int = 0


@dataclass
class TableSchema:
    table_name: str
    columns: list[ColumnSchema] = field(default_factory=list)
    sample_rows: list[list[str]] = field(default_factory=list)
    source_file: str = ""
    row_count: int = 0
    description: str = ""
    primary_key: str = ""


_SUPPORTED_EXTS = {".xlsx", ".xls", ".docx"}

# Patterns for identifying fully empty rows / placeholder merged-cell dividers
_EMPTY_ROW_RE = re.compile(r"^\s*$")
_MERGED_DIVIDER_RE = re.compile(r"^.*(?:楼栋|楼层|设备|厂商|型号|规格|内线电话).*$")


def _infer_dtype(values: list[str]) -> str:
    """Infer SQL data type from sample string values."""
    int_count = 0
    float_count = 0
    str_count = 0
    for v in values:
        if not v or v.strip() == "":
            continue
        v = v.strip()
        try:
            int(v)
            int_count += 1
        except ValueError:
            try:
                float(v)
                float_count += 1
            except ValueError:
                str_count += 1
    if str_count == 0:
        if float_count > int_count:
            return "DECIMAL"
        return "INT"
    if len(max(values, key=len)) > 200 if values else False:
        return "TEXT"
    return "VARCHAR(255)"


def _is_merged_separator_row(row: list[str]) -> bool:
    """Detect rows that are just merged-cell separators, not real data."""
    non_empty = [c for c in row if c and c.strip()]
    if len(non_empty) == 0:
        return True
    # If only one cell is non-empty and it spans the whole row (merged cell divider)
    if len(non_empty) == 1 and len(row) > 3:
        return True
    return False


class SchemaExtractor:
    """Extract table schemas from structured data files."""

    def extract_from_file(self, file_path: str) -> list[TableSchema]:
        ext = Path(file_path).suffix.lower()
        if ext in (".xlsx", ".xls"):
            return self._extract_xlsx(file_path)
        elif ext == ".docx":
            return self._extract_docx(file_path)
        else:
            raise ValueError(f"Unsupported structured file type: {ext}")

    def extract_from_directory(self, dir_path: str) -> list[TableSchema]:
        all_schemas: list[TableSchema] = []
        for root, _dirs, files in Path(dir_path).walk():
            for fname in files:
                ext = Path(fname).suffix.lower()
                if ext in _SUPPORTED_EXTS:
                    fpath = str(Path(root) / fname)
                    try:
                        schemas = self.extract_from_file(fpath)
                        all_schemas.extend(schemas)
                        _log.info("Extracted %d table(s) from %s", len(schemas), fname)
                    except Exception as e:
                        _log.warning("Failed to extract schema from %s: %s", fname, e)
        return all_schemas

    # ------------------------------------------------------------------
    # XLSX
    # ------------------------------------------------------------------

    def _extract_xlsx(self, file_path: str) -> list[TableSchema]:
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportError("openpyxl package required")

        wb = load_workbook(file_path, data_only=True)
        schemas: list[TableSchema] = []
        fname = Path(file_path).stem

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            # Filter to valid data rows
            str_rows: list[list[str]] = []
            for row in rows:
                str_row = [str(c) if c is not None else "" for c in row]
                if _is_merged_separator_row(str_row):
                    continue
                str_rows.append(str_row)

            if len(str_rows) < 2:
                continue

            # Detect header row (first non-separator)
            header = str_rows[0]
            # Normalize empty header names
            header = [h if h.strip() else f"col_{i}" for i, h in enumerate(header)]

            data_rows = str_rows[1:]
            # Remove trailing empty rows
            while data_rows and all(c.strip() == "" for c in data_rows[-1]):
                data_rows.pop()

            if not data_rows:
                continue

            # Build column schemas
            columns: list[ColumnSchema] = []
            for col_idx, col_name in enumerate(header):
                values = []
                for row in data_rows:
                    if col_idx < len(row):
                        values.append(row[col_idx].strip())
                    else:
                        values.append("")

                non_empty = [v for v in values if v]
                dtype = _infer_dtype(non_empty[:20])  # sample first 20
                sample_vals = non_empty[:5]
                nullable = len(non_empty) < len(values)

                columns.append(
                    ColumnSchema(
                        name=col_name,
                        dtype=dtype,
                        nullable=nullable,
                        sample_values=list(dict.fromkeys(sample_vals)),  # dedup, preserve order
                        non_null_count=len(non_empty),
                        total_rows=len(values),
                    )
                )

            table_name = self._sanitize_table_name(f"{fname}_{sheet_name}")
            primary_key = self._guess_primary_key(columns, header)

            # Sample rows for description generation
            sample_rows = [row[:len(header)] for row in data_rows[:3]]

            schemas.append(
                TableSchema(
                    table_name=table_name,
                    columns=columns,
                    sample_rows=sample_rows,
                    source_file=str(file_path),
                    row_count=len(data_rows),
                    primary_key=primary_key,
                )
            )

        wb.close()
        return schemas

    # ------------------------------------------------------------------
    # DOCX
    # ------------------------------------------------------------------

    def _extract_docx(self, file_path: str) -> list[TableSchema]:
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("python-docx package required")

        doc = DocxDocument(file_path)
        fname = Path(file_path).stem
        schemas: list[TableSchema] = []

        for table_idx, table in enumerate(doc.tables):
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            if not rows or len(rows) < 2:
                continue

            # Detect multi-level headers — if first 1-3 rows look like headers, merge them
            header_row_idx = 0
            header = rows[0]
            # Simple heuristic: if first row cells are short strings, it's a header
            data_start = 1
            # Check if row 2 also looks like a sub-header (short cell text pattern)
            if len(rows) > 2:
                row1_text = "".join(rows[1])
                if len(row1_text) < 80 or all(len(c) < 20 for c in rows[1] if c):
                    # Rows 0 and 1 might both be headers — merge them
                    merged_header = []
                    for c0, c1 in zip(header, rows[1]):
                        c0s = c0.strip()
                        c1s = c1.strip()
                        if c0s and c1s:
                            merged_header.append(f"{c0s}_{c1s}")
                        elif c1s:
                            merged_header.append(c1s)
                        else:
                            merged_header.append(c0s)
                    # Pad
                    while len(merged_header) < len(header):
                        merged_header.append(header[len(merged_header)] if len(merged_header) < len(header) else "")
                    header = merged_header
                    data_start = 2

            # Normalize header names
            header = [h if h.strip() else f"col_{i}" for i, h in enumerate(header)]
            data_rows = rows[data_start:]

            # Remove trailing empty rows
            while data_rows and all(c.strip() == "" for c in data_rows[-1]):
                data_rows.pop()

            if not data_rows:
                continue

            columns: list[ColumnSchema] = []
            for col_idx, col_name in enumerate(header):
                values = []
                for row in data_rows:
                    if col_idx < len(row):
                        values.append(row[col_idx].strip())
                    else:
                        values.append("")
                non_empty = [v for v in values if v]
                dtype = _infer_dtype(non_empty[:20])
                sample_vals = non_empty[:5]
                nullable = len(non_empty) < len(values)
                columns.append(
                    ColumnSchema(
                        name=col_name,
                        dtype=dtype,
                        nullable=nullable,
                        sample_values=list(dict.fromkeys(sample_vals)),
                        non_null_count=len(non_empty),
                        total_rows=len(values),
                    )
                )

            table_name = self._sanitize_table_name(f"{fname}_table_{table_idx + 1}")
            primary_key = self._guess_primary_key(columns, header)
            sample_rows = [row[:len(header)] for row in data_rows[:3]]

            schemas.append(
                TableSchema(
                    table_name=table_name,
                    columns=columns,
                    sample_rows=sample_rows,
                    source_file=str(file_path),
                    row_count=len(data_rows),
                    primary_key=primary_key,
                )
            )

        return schemas

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_table_name(name: str) -> str:
        """Convert a file+sheet name into a valid MySQL table name."""
        # Remove extension-like patterns, replace non-alphanumeric with _
        name = re.sub(r"[^\w]", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return name[:64]

    @staticmethod
    def _guess_primary_key(columns: list[ColumnSchema], header: list[str]) -> str:
        """Guess the primary key column."""
        for col in columns:
            low = col.name.lower()
            if low in ("id", "编号", "序号", "no", "number"):
                return col.name
        # Look for columns with all-unique non-null integer values
        # (hard to check from samples alone, fall back to first column)
        if columns:
            return columns[0].name
        return "id"

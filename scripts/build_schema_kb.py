#!/usr/bin/env python
"""Build the Schema Knowledge Base from structured data files.

Extracts table schemas from XLSX / DOCX tables in the dataset directory,
generates table-level and column-level chunks with business descriptions,
and stores them in the schema_knowledge ChromaDB collection.

Usage:
    python scripts/build_schema_kb.py --path dataset/
    python scripts/build_schema_kb.py --path dataset/ --no-llm
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.settings import load_settings
from src.ingestion.schema_kb.schema_extractor import SchemaExtractor
from src.ingestion.schema_kb.schema_kb_builder import SchemaKBBuilder
from src.observability.logger import get_logger

_log = get_logger("build_schema_kb")


def main():
    parser = argparse.ArgumentParser(description="Build Schema Knowledge Base from structured files")
    parser.add_argument("--path", required=True, help="Path to a file or directory of structured data")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM description generation (rule-based only)")
    args = parser.parse_args()

    settings = load_settings()
    use_llm = not args.no_llm

    # Extract
    extractor = SchemaExtractor()
    target = Path(args.path)
    if target.is_file():
        schemas = extractor.extract_from_file(str(target))
    else:
        schemas = extractor.extract_from_directory(str(target))

    if not schemas:
        print("No structured tables found.")
        return 0

    print(f"Extracted {len(schemas)} table(s):")
    for s in schemas:
        cols = ", ".join(f"{c.name}({c.dtype})" for c in s.columns)
        print(f"  - {s.table_name} ({s.row_count} rows, {len(s.columns)} cols)")
        print(f"    Columns: {cols}")

    # Build
    builder = SchemaKBBuilder(settings, use_llm=use_llm)
    total = builder.build(schemas)

    print(f"\nSchema KB built: {total} chunks in collection '{settings.schema_kb.collection_name}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())

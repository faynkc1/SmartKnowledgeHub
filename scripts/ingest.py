#!/usr/bin/env python
"""Command-line script to ingest documents into the knowledge base.

Usage:
    python scripts/ingest.py --path dataset/ --collection hospital_knowledge
    python scripts/ingest.py --path dataset/file.pdf --force
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.settings import load_settings
from src.ingestion.pipeline import IngestionPipeline
from src.observability.logger import get_logger

_log = get_logger("ingest")


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base")
    parser.add_argument("--path", required=True, help="Path to a file or directory of documents")
    parser.add_argument("--collection", default="hospital_knowledge", help="Collection name")
    parser.add_argument("--force", action="store_true", help="Force re-ingestion even if unchanged")
    args = parser.parse_args()

    settings = load_settings()
    pipeline = IngestionPipeline(settings)

    target = os.path.abspath(args.path)
    if not os.path.exists(target):
        _log.error("Path not found: %s", target)
        sys.exit(1)

    # Collect files
    supported_ext = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".md", ".txt"}
    files = []
    if os.path.isfile(target):
        ext = os.path.splitext(target)[1].lower()
        if ext not in supported_ext:
            _log.error("Unsupported file type: %s", ext)
            sys.exit(1)
        files.append(target)
    else:
        for root, _dirs, filenames in os.walk(target):
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in supported_ext:
                    files.append(os.path.join(root, fname))

    _log.info("Found %d file(s) to ingest", len(files))

    total = len(files)
    for i, fpath in enumerate(files, 1):
        print(f"\n[{i}/{total}] Ingesting: {os.path.basename(fpath)}")
        t0 = time.time()
        result = pipeline.run(
            fpath,
            collection=args.collection,
            force=args.force,
            on_progress=lambda stage, cur, tot: print(f"  [{stage}] {cur}/{tot}"),
        )
        elapsed = time.time() - t0
        status = result.get("status", "unknown")
        if status == "success":
            print(f"  OK: {result.get('chunks', 0)} chunks in {elapsed:.1f}s")
        elif status == "skipped":
            print(f"  SKIPPED (unchanged)")
        else:
            print(f"  FAILED: {result.get('error', 'unknown error')}")

    print("\nDone.")


if __name__ == "__main__":
    main()

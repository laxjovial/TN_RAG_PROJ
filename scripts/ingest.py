"""CLI script to ingest Markdown documents and build/refresh persistent indexes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline import RAGPipeline
from config.settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or refresh Markdown RAG indexes.")
    parser.add_argument("--force", action="store_true", help="Force full re-indexing and re-embedding.")
    args = parser.parse_args()

    settings = load_settings(PROJECT_ROOT)
    pipeline = RAGPipeline(settings=settings)
    try:
        metadata = pipeline.ensure_ready(force_rebuild=args.force)
        print(
            f"Index ready: documents={len(metadata.doc_hashes)}, "
            f"chunks={metadata.chunk_count}, "
            f"model={metadata.embedding_model} ({metadata.embedding_dimension}d), "
            f"kb_version={metadata.kb_version[:12]}"
        )
        return 0
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())

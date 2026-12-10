"""CLI script to ingest Markdown documents and build/refresh persistent indexes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.errors import RAGError
from app.pipeline import RAGPipeline
from config.settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or refresh Markdown RAG indexes.")
    parser.add_argument("--force", action="store_true", help="Force full re-indexing and re-embedding.")
    args = parser.parse_args()

    pipeline = None
    try:
        settings = load_settings(PROJECT_ROOT)
        pipeline = RAGPipeline(settings=settings)
        metadata = pipeline.ensure_ready(force_rebuild=args.force)
    except RAGError as exc:
        print(f"Error: {exc.user_message}", file=sys.stderr)
        print(f"Details: {exc.technical_message}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print("Error: The application configuration is invalid.", file=sys.stderr)
        print(f"Details: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print("Error: Failed to build the document index.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if pipeline is not None:
            pipeline.close()

    print(
        f"Index ready: documents={len(metadata.doc_hashes)}, "
        f"chunks={metadata.chunk_count}, "
        f"model={metadata.embedding_model} ({metadata.embedding_dimension}d), "
        f"kb_version={metadata.kb_version[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

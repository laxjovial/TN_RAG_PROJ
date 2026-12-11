"""Index lifecycle manager that builds, validates, and reloads persistent indexes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading

from app.errors import KnowledgeBaseError, KnowledgeIndexError
from app.indexing.bm25_index import BM25Index
from app.indexing.embedder import EmbeddingBackend
from app.indexing.vector_store import VectorStore
from app.ingestion.chunker import chunk_documents
from app.ingestion.kb_version import compute_kb_fingerprint, scan_markdown_hashes
from app.ingestion.markdown_loader import load_markdown_directory
from app.models import DocumentRecord, IndexMetadata


# Bump when parsing/chunking behaviour changes in a way that should invalidate
# persisted indexes even though the source Markdown files are unchanged.
PARSER_SCHEMA_VERSION = "2"


class IndexManager:
    """Coordinates document ingestion, embedding consistency, and index persistence."""

    def __init__(
        self,
        documents_dir: Path,
        index_dir: Path,
        embedder: EmbeddingBackend,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
    ) -> None:
        self.documents_dir = documents_dir
        self.index_dir = index_dir
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store: VectorStore | None = None
        self.bm25_index: BM25Index | None = None
        self._lock = threading.RLock()

    def _salt(self) -> str:
        return f"{self.chunk_size}:{self.chunk_overlap}:parser-{PARSER_SCHEMA_VERSION}"

    def current_kb_version(self) -> str:
        """Compute current knowledge-base version fingerprint from Markdown files."""
        doc_hashes = scan_markdown_hashes(self.documents_dir)
        return compute_kb_fingerprint(doc_hashes, extra_salt=self._salt())

    def _is_store_compatible(self, store: VectorStore, expected_kb_version: str) -> bool:
        """Ensure stored index matches both current documents and configured embedding model."""
        meta = store.metadata
        if meta.kb_version != expected_kb_version:
            return False
        if meta.embedding_model != self.embedder.model_name:
            return False
        if meta.embedding_dimension != self.embedder.dimension:
            return False
        if meta.chunk_count != len(store.chunks):
            return False
        return True

    def ensure_ready(self, force_rebuild: bool = False) -> VectorStore:
        """Load existing indexes if compatible, otherwise rebuild and persist them."""
        with self._lock:
            doc_hashes = scan_markdown_hashes(self.documents_dir)
            if not doc_hashes:
                raise KnowledgeBaseError(
                    f"No non-empty Markdown documents found in {self.documents_dir}",
                    user_message="No policy documents are available yet. Please contact the administrator.",
                )

            expected_kb_version = compute_kb_fingerprint(
                doc_hashes,
                extra_salt=self._salt(),
            )

            if not force_rebuild:
                if self.vector_store is not None and self._is_store_compatible(
                    self.vector_store, expected_kb_version
                ):
                    if self.bm25_index is None:
                        self.bm25_index = BM25Index(self.vector_store.chunks)
                    return self.vector_store

                loaded = VectorStore.load(self.index_dir)
                if loaded is not None and self._is_store_compatible(loaded, expected_kb_version):
                    self.vector_store = loaded
                    self.bm25_index = BM25Index(loaded.chunks)
                    return loaded

            return self.rebuild()

    def rebuild(self) -> VectorStore:
        """Re-parse all Markdown documents, re-embed chunks, and persist new indexes."""
        with self._lock:
            documents = load_markdown_directory(self.documents_dir)
            doc_hashes = {doc.doc_id: doc.content_hash for doc in documents}
            kb_version = compute_kb_fingerprint(
                doc_hashes,
                extra_salt=self._salt(),
            )

            chunks = chunk_documents(
                documents,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            if not chunks:
                raise KnowledgeBaseError(
                    "Document chunking produced zero chunks.",
                    user_message="No readable policy content was found in the documents.",
                )

            vectors = self.embedder.embed_texts([chunk.text for chunk in chunks])
            metadata = IndexMetadata(
                kb_version=kb_version,
                embedding_model=self.embedder.model_name,
                embedding_dimension=self.embedder.dimension,
                chunk_count=len(chunks),
                doc_hashes=doc_hashes,
                created_at=datetime.now(timezone.utc).isoformat(),
            )

            store = VectorStore(chunks=chunks, vectors=vectors, metadata=metadata)
            try:
                store.save(self.index_dir)
            except OSError as exc:
                raise KnowledgeIndexError(f"Failed to persist index to {self.index_dir}: {exc}") from exc
            self.vector_store = store
            self.bm25_index = BM25Index(chunks)
            return store

    def load_documents(self) -> list[DocumentRecord]:
        """Load parsed document records for metadata-only operations such as overviews."""
        with self._lock:
            return load_markdown_directory(self.documents_dir)

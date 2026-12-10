"""Index lifecycle manager that builds, validates, and reloads persistent indexes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.indexing.bm25_index import BM25Index
from app.indexing.embedder import EmbeddingBackend
from app.indexing.vector_store import VectorStore
from app.ingestion.chunker import chunk_documents
from app.ingestion.kb_version import compute_kb_fingerprint, scan_markdown_hashes
from app.ingestion.markdown_loader import load_markdown_directory
from app.models import IndexMetadata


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

    def current_kb_version(self) -> str:
        """Compute current knowledge-base version fingerprint from Markdown files."""
        doc_hashes = scan_markdown_hashes(self.documents_dir)
        salt = f"{self.chunk_size}:{self.chunk_overlap}"
        return compute_kb_fingerprint(doc_hashes, extra_salt=salt)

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
        doc_hashes = scan_markdown_hashes(self.documents_dir)
        if not doc_hashes:
            raise ValueError(f"No non-empty Markdown documents found in {self.documents_dir}")

        expected_kb_version = compute_kb_fingerprint(
            doc_hashes,
            extra_salt=f"{self.chunk_size}:{self.chunk_overlap}",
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
        documents = load_markdown_directory(self.documents_dir)
        doc_hashes = {doc.doc_id: doc.content_hash for doc in documents}
        kb_version = compute_kb_fingerprint(
            doc_hashes,
            extra_salt=f"{self.chunk_size}:{self.chunk_overlap}",
        )

        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document chunking produced zero chunks.")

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
        store.save(self.index_dir)
        self.vector_store = store
        self.bm25_index = BM25Index(chunks)
        return store

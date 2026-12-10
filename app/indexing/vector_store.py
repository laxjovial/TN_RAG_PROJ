"""Persistent exact cosine-similarity vector store for chunk embeddings."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path

from app.models import IndexMetadata, TextChunk


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


def _exact_cosine_similarities(query_vec: list[float], matrix: list[list[float]]) -> list[float]:
    """Compute exact cosine similarity between a query vector and all stored vectors."""
    if not matrix:
        return []
    try:
        import numpy as np

        mat = np.asarray(matrix, dtype=np.float32)
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return [0.0] * len(matrix)
        q = q / q_norm
        mat_norms = np.linalg.norm(mat, axis=1, keepdims=True)
        safe_norms = np.where(mat_norms == 0.0, 1.0, mat_norms)
        mat = mat / safe_norms
        sims = mat @ q
        return [float(s) for s in sims.tolist()]
    except ImportError:
        q_norm_vec = _l2_normalize(query_vec)
        scores: list[float] = []
        for row in matrix:
            row_norm_vec = _l2_normalize(row)
            scores.append(sum(a * b for a, b in zip(q_norm_vec, row_norm_vec)))
        return scores


class VectorStore:
    """Persistent exact-search vector store backed by JSON files on disk."""

    def __init__(self, chunks: list[TextChunk], vectors: list[list[float]], metadata: IndexMetadata) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")
        self.chunks = chunks
        self.vectors = [_l2_normalize(v) for v in vectors]
        self.metadata = metadata

    def search(self, query_vector: list[float], top_k: int = 10) -> list[tuple[int, float]]:
        """Perform exact cosine similarity search over all stored vectors."""
        if not self.chunks or top_k <= 0:
            return []
        if len(query_vector) != self.metadata.embedding_dimension:
            raise ValueError(
                f"Query embedding dimension {len(query_vector)} does not match "
                f"index dimension {self.metadata.embedding_dimension}."
            )
        scores = _exact_cosine_similarities(query_vector, self.vectors)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def save(self, index_dir: Path) -> None:
        """Persist chunks, vectors, and metadata to index_dir."""
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "metadata.json").write_text(
            json.dumps(asdict(self.metadata), indent=2),
            encoding="utf-8",
        )
        (index_dir / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        (index_dir / "vectors.json").write_text(
            json.dumps(self.vectors),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore | None":
        """Load a persisted VectorStore if all index artifacts exist and are valid."""
        meta_path = index_dir / "metadata.json"
        chunks_path = index_dir / "chunks.json"
        vectors_path = index_dir / "vectors.json"
        if not (meta_path.is_file() and chunks_path.is_file() and vectors_path.is_file()):
            return None
        try:
            meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
            chunks_raw = json.loads(chunks_path.read_text(encoding="utf-8"))
            vectors_raw = json.loads(vectors_path.read_text(encoding="utf-8"))
            metadata = IndexMetadata(**meta_raw)
            chunks = [TextChunk(**item) for item in chunks_raw]
            return cls(chunks=chunks, vectors=vectors_raw, metadata=metadata)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

"""Configurable embedding backend using Sentence Transformers."""

from __future__ import annotations

from typing import Protocol, Sequence


class EmbeddingBackend(Protocol):
    """Protocol for pluggable text embedding providers."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Vector dimensionality produced by this backend."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages into dense embedding vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Encode a single user query using the same model."""
        ...


class SentenceTransformerEmbedder:
    """Local embedding generator backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model = None
        self._dimension: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for local embeddings. "
                "Install dependencies from requirements.txt."
            ) from exc
        self._model = SentenceTransformer(self._model_name)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self._model_name}")
        self._dimension = int(dim)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passage texts into L2-normalized float vectors."""
        if not texts:
            return []
        self._ensure_loaded()
        assert self._model is not None
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a query string with the same model and normalization."""
        return self.embed_texts([query])[0]

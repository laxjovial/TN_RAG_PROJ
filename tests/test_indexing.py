"""Tests for BM25 indexing, exact vector search, and model-change index rebuilding."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.indexing.bm25_index import BM25Index
from app.indexing.index_manager import IndexManager
from app.models import TextChunk


class FakeEmbedder:
    """Deterministic lightweight embedder for testing without downloading HF models."""

    def __init__(self, model_name: str = "fake-mini-v1", dimension: int = 4) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.embed_calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts):
        self.embed_calls += 1
        vectors = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 if "hotel" in low or "travel" in low else 0.1,
                1.0 if "paternity" in low or "leave" in low else 0.1,
                1.0 if "remote" in low or "home" in low else 0.1,
                float((len(low) % 7) + 1) * 0.05,
            ]
            vectors.append(v[: self._dimension])
        return vectors

    def embed_query(self, query: str):
        return self.embed_texts([query])[0]


class IndexingTests(unittest.TestCase):
    def test_bm25_matches_exact_numbers_and_keywords(self) -> None:
        chunks = [
            TextChunk("c1", "01_leave", "2", "Annual Leave", "Employees receive 20 days annual leave.", "20 days", 0, 7, "20 days"),
            TextChunk("c2", "04_travel", "4", "Accommodation", "Domestic hotels: maximum NGN 80,000 per night.", "NGN 80,000", 0, 10, "NGN 80,000"),
        ]
        bm25 = BM25Index(chunks)
        results = bm25.search("NGN 80,000 hotel limit", top_k=2)
        self.assertEqual(results[0][0], 1)

    def test_index_manager_reuses_persisted_index_and_rebuilds_on_model_or_doc_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "policies"
            index_dir = root / "index"
            docs_dir.mkdir()
            (docs_dir / "01_leave.md").write_text("# Leave Policy\n\n## 1. Paternity\nFive days of paid paternity leave.", encoding="utf-8")

            embedder_v1 = FakeEmbedder(model_name="model-a", dimension=4)
            mgr = IndexManager(docs_dir, index_dir, embedder_v1)
            store1 = mgr.ensure_ready()
            self.assertEqual(embedder_v1.embed_calls, 1)
            self.assertEqual(store1.metadata.embedding_model, "model-a")

            # Second load with unchanged docs and model must reuse persisted index without re-embedding.
            embedder_v1_reload = FakeEmbedder(model_name="model-a", dimension=4)
            mgr_reload = IndexManager(docs_dir, index_dir, embedder_v1_reload)
            store2 = mgr_reload.ensure_ready()
            self.assertEqual(embedder_v1_reload.embed_calls, 0)
            self.assertEqual(store2.metadata.kb_version, store1.metadata.kb_version)

            # Changing embedding model must force rebuild and re-embedding.
            embedder_v2 = FakeEmbedder(model_name="model-b", dimension=4)
            mgr_v2 = IndexManager(docs_dir, index_dir, embedder_v2)
            store3 = mgr_v2.ensure_ready()
            self.assertEqual(embedder_v2.embed_calls, 1)
            self.assertEqual(store3.metadata.embedding_model, "model-b")

            # Modifying a document must force rebuild and change kb_version.
            (docs_dir / "01_leave.md").write_text("# Leave Policy\n\n## 1. Paternity\nTen days of paid paternity leave.", encoding="utf-8")
            store4 = mgr_v2.ensure_ready()
            self.assertEqual(embedder_v2.embed_calls, 2)
            self.assertNotEqual(store4.metadata.kb_version, store3.metadata.kb_version)


if __name__ == "__main__":
    unittest.main()

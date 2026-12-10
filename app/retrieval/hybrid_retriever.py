"""Hybrid retrieval combining BM25 keyword search and exact semantic vector search."""

from __future__ import annotations

from app.indexing.bm25_index import BM25Index
from app.indexing.embedder import EmbeddingBackend
from app.indexing.vector_store import VectorStore
from app.models import RetrievedCandidate


class HybridRetriever:
    """Combines full-collection BM25 and exact cosine vector search via RRF."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        embedder: EmbeddingBackend,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievedCandidate]:
        """Retrieve and fuse top candidates from both semantic and BM25 indexes."""
        if not query.strip() or not self.vector_store.chunks:
            return []

        candidate_pool = max(top_k * 2, 12)
        query_vector = self.embedder.embed_query(query)
        semantic_hits = self.vector_store.search(query_vector, top_k=candidate_pool)
        bm25_hits = self.bm25_index.search(query, top_k=candidate_pool)

        max_bm25 = max((score for _, score in bm25_hits), default=0.0)
        semantic_by_idx = {idx: max(0.0, score) for idx, score in semantic_hits}
        bm25_by_idx = {
            idx: (score / max_bm25 if max_bm25 > 0.0 else 0.0)
            for idx, score in bm25_hits
        }

        rrf_scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(semantic_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.semantic_weight / (self.rrf_k + rank)

        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.bm25_weight / (self.rrf_k + rank)

        candidates: list[RetrievedCandidate] = []
        for idx, rrf_score in rrf_scores.items():
            # Reward chunks found by both meaning-based and keyword-based retrieval.
            both_bonus = 0.015 if (idx in semantic_by_idx and idx in bm25_by_idx) else 0.0
            candidates.append(
                RetrievedCandidate(
                    chunk=self.vector_store.chunks[idx],
                    bm25_score=bm25_by_idx.get(idx, 0.0),
                    semantic_score=semantic_by_idx.get(idx, 0.0),
                    hybrid_score=rrf_score + both_bonus,
                    matched_subqueries=(query,),
                )
            )

        candidates.sort(key=lambda item: item.hybrid_score, reverse=True)
        return candidates[:top_k]

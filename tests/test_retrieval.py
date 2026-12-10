"""Tests for hybrid retrieval, answer-relevance reranking, and adaptive investigation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.indexing.index_manager import IndexManager
from app.retrieval.evidence_investigator import EvidenceInvestigator, decompose_question
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import rerank_candidates


class SemanticTestEmbedder:
    """Deterministic bag-of-concept embedder for testing retrieval quality."""

    _TOPICS = (
        "annual", "leave", "paternity", "days", "request", "advance",
        "portal", "hotel", "domestic", "remote", "work", "dog", "pet",
        "exception", "eligibility", "months", "approval",
    )

    @property
    def model_name(self) -> str:
        return "test-concept-embedder"

    @property
    def dimension(self) -> int:
        return len(self._TOPICS)

    def embed_texts(self, texts):
        vecs = []
        for text in texts:
            low = text.lower()
            vec = [1.0 if topic in low else 0.0 for topic in self._TOPICS]
            if sum(vec) == 0.0:
                vec[0] = 0.01
            vecs.append(vec)
        return vecs

    def embed_query(self, query: str):
        return self.embed_texts([query])[0]


class RetrievalTests(unittest.TestCase):
    def _build_investigator(self, docs: dict[str, str]) -> tuple[tempfile.TemporaryDirectory, EvidenceInvestigator]:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        docs_dir = root / "policies"
        index_dir = root / "index"
        docs_dir.mkdir()
        for name, content in docs.items():
            (docs_dir / f"{name}.md").write_text(content, encoding="utf-8")

        embedder = SemanticTestEmbedder()
        mgr = IndexManager(docs_dir, index_dir, embedder, chunk_size=300, chunk_overlap=40)
        store = mgr.ensure_ready()
        assert mgr.bm25_index is not None
        retriever = HybridRetriever(store, mgr.bm25_index, embedder)
        investigator = EvidenceInvestigator(retriever, retrieval_top_k=6, final_evidence_k=4, min_rerank_score=0.20)
        return tmp, investigator

    def test_reranker_prefers_answer_passage_over_same_topic_passage(self) -> None:
        tmp, investigator = self._build_investigator(
            {
                "01_annual_leave_policy": (
                    "# Annual Leave Policy\n\n"
                    "## 1. Entitlement\n"
                    "Full-time employees receive 20 days of paid annual leave per year.\n\n"
                    "## 2. Advance Notice\n"
                    "Employees must submit annual leave requests at least 14 days before the intended leave date.\n\n"
                    "## 3. Paternity Leave\n"
                    "Eligible employees receive 5 days of paid paternity leave.\n"
                )
            }
        )
        with tmp:
            pkg = investigator.investigate("How early must I request annual leave?")
            self.assertEqual(pkg.status, "sufficient")
            self.assertEqual(pkg.candidates[0].chunk.section, "2")
            self.assertIn("14 days before", pkg.candidates[0].chunk.raw_text)

    def test_unanswerable_topic_triggers_insufficient_evidence(self) -> None:
        tmp, investigator = self._build_investigator(
            {
                "04_business_travel_policy": (
                    "# Business Travel Policy\n\n"
                    "## 4. Accommodation\n"
                    "Domestic hotels: maximum **NGN 80,000 per night**.\n"
                )
            }
        )
        with tmp:
            pkg = investigator.investigate("Can I bring my dog to the office?")
            self.assertEqual(pkg.status, "insufficient")

    def test_discovers_exception_in_different_document_without_trigger_words_in_primary(self) -> None:
        tmp, investigator = self._build_investigator(
            {
                "01_annual_leave_policy": (
                    "# Annual Leave Policy\n\n"
                    "## 1. Entitlement\n"
                    "Full-time employees receive 20 days of annual leave each calendar year.\n\n"
                    "## 2. Carry Forward\n"
                    "Employees may carry forward up to 5 days of annual leave into the next year.\n\n"
                    "## 3. Booking Window\n"
                    "Employees should plan their annual leave early in each quarter.\n\n"
                    "## 4. Public Holidays\n"
                    "Public holidays do not count toward annual leave days.\n"
                ),
                "09_probation_rules": (
                    "# Probation Rules\n\n"
                    "## 3. Leave Restrictions\n"
                    "New staff in their first 6 months cannot take annual leave without written HR approval.\n"
                ),
            }
        )
        investigator.final_evidence_k = 3
        with tmp:
            pkg = investigator.investigate("How many days of annual leave do employees receive?")
            docs_found = {c.chunk.doc_id for c in pkg.candidates}
            self.assertIn("01_annual_leave_policy", docs_found)
            self.assertIn("09_probation_rules", docs_found)

    def test_multi_part_question_decomposition(self) -> None:
        parts = decompose_question("How many days of paternity leave do I get and how do I apply?")
        self.assertGreaterEqual(len(parts), 2)

    def test_rerank_handles_empty_candidates(self) -> None:
        self.assertEqual(rerank_candidates("Any question?", []), [])


if __name__ == "__main__":
    unittest.main()

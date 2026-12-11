"""Tests for hybrid retrieval, answer-relevance reranking, and adaptive investigation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.indexing.index_manager import IndexManager
from app.models import RetrievedCandidate, TextChunk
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

    @staticmethod
    def _candidate(
        chunk_id: str,
        doc_id: str,
        section: str,
        heading_title: str,
        text: str,
        rerank_score: float,
    ) -> RetrievedCandidate:
        chunk = TextChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            section=section,
            heading_title=heading_title,
            text=text,
            raw_text=text,
            start_char=0,
            end_char=len(text),
            parent_section_text=text,
        )
        return RetrievedCandidate(
            chunk=chunk,
            bm25_score=1.0,
            semantic_score=1.0,
            hybrid_score=1.0,
            rerank_score=rerank_score,
            matched_subqueries=(),
        )

    def test_qualifier_reservation_keeps_directly_relevant_primary_section(self) -> None:
        """A lower-scoring cross-document qualifier must not displace primary evidence."""
        primary_equipment = self._candidate(
            "equipment_policy__s1__c0",
            "equipment_policy",
            "1",
            "Equipment",
            "Each employee receives a laptop for work.",
            0.60,
        )
        primary_loss = self._candidate(
            "equipment_policy__s2__c0",
            "equipment_policy",
            "2",
            "Lost equipment",
            "A lost laptop must be reported to the service desk.",
            0.55,
        )
        unrelated = self._candidate(
            "leave_policy__s5__c0",
            "leave_policy",
            "5",
            "Carrying over leave",
            "Unused leave may be carried over.",
            0.50,
        )
        qualifier = self._candidate(
            "approval_policy__s3__c0",
            "approval_policy",
            "3",
            "Approvals",
            "Laptop loss requires manager approval.",
            0.40,
        )

        investigator = EvidenceInvestigator(
            retriever=None,  # Selection does not use the retriever.
            final_evidence_k=2,
            min_rerank_score=0.20,
        )
        selected = investigator._select_diverse_evidence(
            [primary_equipment, primary_loss, unrelated, qualifier],
            ["lost", "work", "laptop"],
        )
        selected_ids = {candidate.chunk.chunk_id for candidate in selected}

        self.assertIn(primary_loss.chunk.chunk_id, selected_ids)
        self.assertIn(qualifier.chunk.chunk_id, selected_ids)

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

    def test_incident_question_prefers_the_reporting_section_over_equipment_intro(self) -> None:
        equipment = self._candidate(
            "it__s1",
            "06_it_policy",
            "1",
            "Equipment",
            "Each employee receives a company laptop.",
            0.0,
        )
        equipment = RetrievedCandidate(
            chunk=equipment.chunk,
            bm25_score=1.0,
            semantic_score=0.68,
            hybrid_score=1.0,
        )
        loss = self._candidate(
            "it__s2",
            "06_it_policy",
            "2",
            "Loss or theft",
            "Report a lost or stolen device to IT Support within 24 hours.",
            0.0,
        )
        loss = RetrievedCandidate(
            chunk=loss.chunk,
            bm25_score=0.43,
            semantic_score=0.48,
            hybrid_score=0.9,
        )
        incidental = self._candidate(
            "leave__s5",
            "01_leave_policy",
            "5",
            "Carrying over leave",
            "Any carried-over days not used by then are lost unless an exception is approved.",
            0.0,
        )
        incidental = RetrievedCandidate(
            chunk=incidental.chunk,
            bm25_score=0.38,
            semantic_score=0.20,
            hybrid_score=0.1,
        )

        reranked = rerank_candidates(
            "What happens if I lose my company laptop?",
            [equipment, loss, incidental],
        )
        self.assertEqual(reranked[0].chunk.chunk_id, "it__s2")
        self.assertEqual(reranked[1].chunk.chunk_id, "it__s1")
        # Incidental "lost" in an unrelated policy must not receive the incident boost.
        self.assertEqual(reranked[-1].chunk.chunk_id, "leave__s5")

    def test_qualifier_selection_prefers_clause_relevant_approval_over_higher_scoring_noise(self) -> None:
        travel = self._candidate(
            "travel__s4",
            "04_business_travel_policy",
            "4",
            "Accommodation",
            "Domestic hotels: maximum NGN 80,000 per night.",
            0.80,
        )
        claims = self._candidate(
            "expense__s2",
            "05_expense_policy",
            "2",
            "Submitting claims",
            "Submit claims in the expense tool within 30 days.",
            0.60,
        )
        unrelated_repayment = self._candidate(
            "learning__s4",
            "07_learning_policy",
            "4",
            "Repayment",
            "If you resign within 12 months, repay 50% of the NGN 200,000 cost.",
            0.70,
        )
        approvals = self._candidate(
            "expense__s3",
            "05_expense_policy",
            "3",
            "Approvals",
            "Items above NGN 50,000 in a claim need line manager and Finance approval.",
            0.50,
        )

        investigator = EvidenceInvestigator(
            retriever=None,
            final_evidence_k=2,
            min_rerank_score=0.20,
        )
        selected = investigator._select_diverse_evidence(
            [travel, claims, unrelated_repayment, approvals],
            ["hotel", "ngn", "limit", "approve", "claim"],
        )
        selected_ids = {candidate.chunk.chunk_id for candidate in selected}
        self.assertIn("expense__s3", selected_ids)
        self.assertNotIn("learning__s4", selected_ids)

    def test_generic_leave_question_focuses_on_annual_leave_document(self) -> None:
        tmp, investigator = self._build_investigator(
            {
                "01_annual_leave_policy": (
                    "# Annual Leave Policy\n\n"
                    "## 2. Eligibility\n"
                    "All permanent employees are entitled to annual leave.\n\n"
                    "## 3. Entitlement\n"
                    "Full-time employees receive 20 working days of paid annual leave per year.\n"
                    "Employees with more than 5 years of service receive 25 working days.\n\n"
                    "## 5. Carrying over leave\n"
                    "Up to 5 unused days may be carried over.\n"
                ),
                "08_parental_leave_policy": (
                    "# Parental Leave Policy\n\n"
                    "## 1. Maternity leave\n"
                    "Employees receive 12 weeks of maternity leave.\n\n"
                    "## 2. Paternity leave\n"
                    "Fathers receive 10 working days of paternity leave.\n"
                ),
                "07_learning_policy": (
                    "# Learning and Development Policy\n\n"
                    "## 3. Study leave\n"
                    "Employees receive 3 paid study days per year.\n"
                ),
            }
        )
        with tmp:
            pkg = investigator.investigate("How much leave do I get?")
            self.assertTrue(pkg.notes.lower().startswith("the question uses generic 'leave'"))
            doc_ids = {c.chunk.doc_id for c in pkg.candidates}
            self.assertEqual(doc_ids, {"01_annual_leave_policy"})
            headings = [c.chunk.heading_title for c in pkg.candidates[:2]]
            self.assertIn("Entitlement", headings)


if __name__ == "__main__":
    unittest.main()

"""Tests for grounded generation, citation verification, and refusal enforcement."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.generation.answer_service import AnswerService
from app.generation.citation_verifier import verify_citations
from app.generation.gemini_client import GeneratorError, RawGenerationOutput, parse_llm_json
from app.indexing.index_manager import IndexManager
from app.models import RetrievedCandidate, TextChunk
from app.retrieval.evidence_investigator import EvidenceInvestigator
from app.retrieval.hybrid_retriever import HybridRetriever
from tests.test_retrieval import SemanticTestEmbedder


class FakeGenerator:
    """Configurable stub generator for testing verification and error paths."""

    def __init__(self, output: RawGenerationOutput | None = None, configured: bool = True) -> None:
        self._output = output
        self._configured = configured
        self.calls = 0

    def ensure_configured(self) -> None:
        if not self._configured:
            raise GeneratorError("Missing API key")

    def generate(self, evidence) -> RawGenerationOutput:
        self.calls += 1
        assert self._output is not None
        return self._output


class GenerationTests(unittest.TestCase):
    def test_verify_citations_recovers_markdown_formatted_quote(self) -> None:
        chunk = TextChunk(
            chunk_id="c1",
            doc_id="04_business_travel_policy",
            section="4",
            heading_title="Accommodation",
            text="Domestic hotels: maximum **NGN 80,000 per night**.",
            raw_text="Domestic hotels: maximum **NGN 80,000 per night**.",
            start_char=0,
            end_char=50,
            parent_section_text="Domestic hotels: maximum **NGN 80,000 per night**.",
        )
        evidence_map = {"E1": RetrievedCandidate(chunk=chunk)}
        verified = verify_citations(
            [{"evidence_id": "E1", "quote": "Domestic hotels: maximum NGN 80,000 per night."}],
            evidence_map,
        )
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified[0].doc_id, "04_business_travel_policy")
        self.assertEqual(verified[0].section, "4")
        self.assertEqual(verified[0].quote, "Domestic hotels: maximum **NGN 80,000 per night**.")

    def test_verify_citations_rejects_fabricated_quote(self) -> None:
        chunk = TextChunk(
            chunk_id="c1",
            doc_id="04_business_travel_policy",
            section="4",
            heading_title="Accommodation",
            text="Domestic hotels: maximum **NGN 80,000 per night**.",
            raw_text="Domestic hotels: maximum **NGN 80,000 per night**.",
            start_char=0,
            end_char=50,
            parent_section_text="Domestic hotels: maximum **NGN 80,000 per night**.",
        )
        verified = verify_citations(
            [{"evidence_id": "E1", "quote": "Employees can spend NGN 500,000 per night."}],
            {"E1": RetrievedCandidate(chunk=chunk)},
        )
        self.assertEqual(verified, [])

    def test_verify_citations_rejects_mixed_valid_and_invalid_citations(self) -> None:
        chunk = TextChunk(
            chunk_id="c1",
            doc_id="04_business_travel_policy",
            section="4",
            heading_title="Accommodation",
            text="Domestic hotels: maximum **NGN 80,000 per night**.",
            raw_text="Domestic hotels: maximum **NGN 80,000 per night**.",
            start_char=0,
            end_char=50,
            parent_section_text="Domestic hotels: maximum **NGN 80,000 per night**.",
        )
        evidence_map = {"E1": RetrievedCandidate(chunk=chunk)}

        # Unknown evidence_id alongside a valid one must reject all citations.
        mixed_unknown = verify_citations(
            [
                {"evidence_id": "E1", "quote": "Domestic hotels: maximum NGN 80,000 per night."},
                {"evidence_id": "E99", "quote": "Anything"},
            ],
            evidence_map,
        )
        self.assertEqual(mixed_unknown, [])

        # Fabricated quote alongside a valid one must reject all citations.
        mixed_bad_quote = verify_citations(
            [
                {"evidence_id": "E1", "quote": "Domestic hotels: maximum NGN 80,000 per night."},
                {"evidence_id": "E1", "quote": "Company pays NGN 500,000 for suites."},
            ],
            evidence_map,
        )
        self.assertEqual(mixed_bad_quote, [])

    def test_verify_citations_multiline_markdown_returns_exact_source_text(self) -> None:
        source = (
            "- Domestic hotels:\n"
            "  maximum **NGN 80,000 per night** with receipts.\n"
            "- Meals: NGN 15,000 per day."
        )
        chunk = TextChunk(
            chunk_id="c1",
            doc_id="04_business_travel_policy",
            section="4",
            heading_title="Accommodation",
            text=source,
            raw_text=source,
            start_char=0,
            end_char=len(source),
            parent_section_text=source,
        )
        model_quote = "Domestic hotels: maximum NGN 80,000 per night with receipts."
        verified = verify_citations(
            [{"evidence_id": "E1", "quote": model_quote}],
            {"E1": RetrievedCandidate(chunk=chunk)},
        )
        self.assertEqual(len(verified), 1)
        self.assertNotEqual(verified[0].quote, model_quote)
        self.assertIn(verified[0].quote, source)
        self.assertIn("**NGN 80,000 per night**", verified[0].quote)

    def test_answer_service_refuses_when_any_citation_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "policies"
            docs_dir.mkdir()
            (docs_dir / "03_remote_work_policy.md").write_text(
                "# Remote Work\n\n## 2. Limits\nEmployees may work remotely for up to three days per week.\n",
                encoding="utf-8",
            )
            embedder = SemanticTestEmbedder()
            mgr = IndexManager(docs_dir, root / "index", embedder)
            store = mgr.ensure_ready()
            assert mgr.bm25_index is not None
            investigator = EvidenceInvestigator(
                HybridRetriever(store, mgr.bm25_index, embedder),
                min_rerank_score=0.2,
            )
            fake_gen = FakeGenerator(
                output=RawGenerationOutput(
                    status="answered",
                    answer="Employees may work remotely up to three days per week, plus free laptops.",
                    citations=[
                        {"evidence_id": "E1", "quote": "Employees may work remotely for up to three days per week."},
                        {"evidence_id": "E9", "quote": "Free laptops are provided."},
                    ],
                )
            )
            svc = AnswerService(investigator, fake_gen, kb_version=store.metadata.kb_version)
            result = svc.answer_question("Can employees work remotely?")
            self.assertFalse(result.answered)
            self.assertEqual(result.citations, ())

    def test_answer_service_refuses_when_model_citation_cannot_be_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "policies"
            docs_dir.mkdir()
            (docs_dir / "03_remote_work_policy.md").write_text(
                "# Remote Work\n\n## 2. Limits\nEmployees may work remotely for up to three days per week.\n",
                encoding="utf-8",
            )
            embedder = SemanticTestEmbedder()
            mgr = IndexManager(docs_dir, root / "index", embedder)
            store = mgr.ensure_ready()
            assert mgr.bm25_index is not None
            investigator = EvidenceInvestigator(
                HybridRetriever(store, mgr.bm25_index, embedder),
                min_rerank_score=0.2,
            )
            fake_gen = FakeGenerator(
                output=RawGenerationOutput(
                    status="answered",
                    answer="Employees may work remotely five days per week.",
                    citations=[{"evidence_id": "E1", "quote": "Five days per week is allowed."}],
                )
            )
            svc = AnswerService(investigator, fake_gen, kb_version=store.metadata.kb_version)
            result = svc.answer_question("Can employees work remotely five days a week?")
            self.assertFalse(result.answered)
            self.assertEqual(result.citations, ())

    def test_answer_service_raises_when_generator_unconfigured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "policies"
            docs_dir.mkdir()
            (docs_dir / "01_leave.md").write_text("# Leave\n\n## 1. Days\n20 days.", encoding="utf-8")
            embedder = SemanticTestEmbedder()
            mgr = IndexManager(docs_dir, root / "index", embedder)
            store = mgr.ensure_ready()
            assert mgr.bm25_index is not None
            investigator = EvidenceInvestigator(HybridRetriever(store, mgr.bm25_index, embedder))
            svc = AnswerService(investigator, FakeGenerator(configured=False))
            with self.assertRaises(GeneratorError):
                svc.answer_question("Can I bring my dog?")

    def test_parse_llm_json_handles_markdown_fences(self) -> None:
        parsed = parse_llm_json('```json\n{"status": "answered", "answer": "No.", "citations": [{"evidence_id": "E1", "quote": "Up to three days."}]}\n```')
        self.assertEqual(parsed.status, "answered")
        self.assertEqual(parsed.citations[0]["evidence_id"], "E1")


if __name__ == "__main__":
    unittest.main()

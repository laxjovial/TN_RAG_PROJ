"""Tests for grounded generation, citation verification, and refusal enforcement."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from app.generation.answer_service import AnswerService
from app.generation.citation_verifier import verify_citations
from app.generation.gemini_client import (
    GeminiGenerator,
    GeneratorError,
    RawGenerationOutput,
    build_grounded_prompt,
    classify_provider_exception,
    parse_llm_json,
)
from app.indexing.index_manager import IndexManager
from app.models import EvidencePackage, RetrievedCandidate, TextChunk
from app.query_understanding import analyze_question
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

    def generate(self, evidence, interpretation_note: str = "") -> RawGenerationOutput:
        self.calls += 1
        assert self._output is not None
        return self._output


class _StaticInvestigator:
    """Return a fixed evidence package so ambiguity handling can be isolated."""

    def __init__(self, evidence: EvidencePackage) -> None:
        self.evidence = evidence

    def investigate(self, question: str, understanding=None) -> EvidencePackage:
        return self.evidence


def _leave_evidence() -> EvidencePackage:
    text = "Full-time employees receive 20 working days of paid annual leave per year."
    chunk = TextChunk(
        chunk_id="leave__s3",
        doc_id="01_annual_leave_policy",
        section="3",
        heading_title="Entitlement",
        text=text,
        raw_text=text,
        start_char=0,
        end_char=len(text),
        parent_section_text=text,
    )
    return EvidencePackage(
        question="How much leave do I get?",
        subqueries=("How much leave do I get?",),
        candidates=(RetrievedCandidate(chunk=chunk, semantic_score=0.9),),
        status="sufficient",
    )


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

    def test_answer_service_raises_when_any_citation_is_invalid(self) -> None:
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
            # Invalid citations are a grounding failure (HTTP 500), never a refusal.
            with self.assertRaises(GeneratorError) as ctx:
                svc.answer_question("Can employees work remotely?")
            self.assertEqual(ctx.exception.status_code, 500)

    def test_answer_service_raises_when_model_citation_cannot_be_verified(self) -> None:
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
            with self.assertRaises(GeneratorError):
                svc.answer_question("Can employees work remotely five days a week?")

    def test_answer_service_raises_on_empty_model_answer(self) -> None:
        generator = FakeGenerator(
            output=RawGenerationOutput(
                status="answered",
                answer="   ",
                citations=[
                    {
                        "evidence_id": "E1",
                        "quote": "Full-time employees receive 20 working days of paid annual leave per year.",
                    }
                ],
            )
        )
        service = AnswerService(_StaticInvestigator(_leave_evidence()), generator, kb_version="v1")
        with self.assertRaises(GeneratorError):
            service.answer_question("How much leave do I get?")

    def test_answer_service_keeps_genuine_refusal_when_no_evidence(self) -> None:
        empty = EvidencePackage(
            question="What is the vesting schedule for stock options?",
            subqueries=("What is the vesting schedule for stock options?",),
            candidates=(),
            status="insufficient",
        )
        generator = FakeGenerator(output=None)
        service = AnswerService(_StaticInvestigator(empty), generator, kb_version="v1")

        result = service.answer_question("What is the vesting schedule for stock options?")

        self.assertFalse(result.answered)
        self.assertEqual(result.citations, ())
        self.assertEqual(generator.calls, 0)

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

    def test_ambiguous_leave_answer_appends_clarification_when_model_does_not_ask(self) -> None:
        understanding = analyze_question("How much leave do I get?")
        self.assertTrue(understanding.ambiguous_leave)
        generator = FakeGenerator(
            output=RawGenerationOutput(
                status="answered",
                answer="Full-time employees receive 20 working days of paid annual leave per year.",
                citations=[
                    {
                        "evidence_id": "E1",
                        "quote": "Full-time employees receive 20 working days of paid annual leave per year.",
                    }
                ],
            )
        )
        service = AnswerService(_StaticInvestigator(_leave_evidence()), generator, kb_version="v1")
        result = service.answer_question("How much leave do I get?", understanding=understanding)

        self.assertTrue(result.answered)
        self.assertIn(understanding.clarification, result.answer)
        self.assertEqual(result.clarification, understanding.clarification)

    def test_ambiguous_leave_answer_does_not_duplicate_a_model_clarification(self) -> None:
        understanding = analyze_question("How much leave do I get?")
        self.assertTrue(understanding.ambiguous_leave)
        generator = FakeGenerator(
            output=RawGenerationOutput(
                status="answered",
                answer=(
                    "Which employment type applies? Full-time employees receive 20 working days "
                    "of paid annual leave per year."
                ),
                citations=[
                    {
                        "evidence_id": "E1",
                        "quote": "Full-time employees receive 20 working days of paid annual leave per year.",
                    }
                ],
            )
        )
        service = AnswerService(_StaticInvestigator(_leave_evidence()), generator, kb_version="v1")
        result = service.answer_question("How much leave do I get?", understanding=understanding)

        self.assertTrue(result.answered)
        self.assertNotIn(understanding.clarification, result.answer)
        self.assertEqual(result.clarification, understanding.clarification)


class _ProviderFailure(Exception):
    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class _FakeModels:
    def __init__(self, outcomes: list[object], on_call=None) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0
        self.on_call = on_call

    def generate_content(self, **_kwargs):
        self.calls += 1
        if self.on_call is not None:
            self.on_call()
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class _FakeClient:
    def __init__(self, outcomes: list[object], on_call=None) -> None:
        self.models = _FakeModels(outcomes, on_call=on_call)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _SequenceClock:
    """Return scripted readings, then keep repeating the final one."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = list(readings)
        self._last = readings[-1]

    def __call__(self) -> float:
        if len(self._readings) > 1:
            return self._readings.pop(0)
        return self._last


def _generation_evidence() -> EvidencePackage:
    text = "Report a lost or stolen device to IT Support within 24 hours."
    chunk = TextChunk(
        chunk_id="c1",
        doc_id="06_it_policy",
        section="2",
        heading_title="Loss or theft",
        text=text,
        raw_text=text,
        start_char=0,
        end_char=len(text),
        parent_section_text=text,
    )
    candidate = RetrievedCandidate(chunk=chunk, semantic_score=0.9)
    return EvidencePackage(
        question="What happens if I lose my laptop?",
        subqueries=("What happens if I lose my laptop?",),
        candidates=(candidate,),
        status="sufficient",
    )


_VALID_GENERATION_JSON = (
    '{"status": "answered", "answer": "Report it to IT Support within 24 hours.", '
    '"citations": [{"evidence_id": "E1", "quote": "Report a lost or stolen device to IT Support within 24 hours."}]}'
)


class ProviderFailureHandlingTests(unittest.TestCase):
    def _generator(
        self,
        outcomes: list[object],
        max_retries: int = 2,
        on_call=None,
        timeout_seconds: int = 30,
        total_deadline_seconds: float = 40.0,
        clock: _FakeClock | None = None,
    ) -> tuple[GeminiGenerator, _FakeClient]:
        client = _FakeClient(outcomes, on_call=on_call)
        generator = GeminiGenerator(
            api_key="secret-key",
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_base_delay_seconds=0.0,
            total_deadline_seconds=total_deadline_seconds,
            sleep_fn=lambda _seconds: None,
            clock=clock or _FakeClock(),
        )
        generator._client = client
        return generator, client

    def test_transient_provider_failure_is_retried_then_succeeds(self) -> None:
        generator, client = self._generator(
            [
                _ProviderFailure(503, "UNAVAILABLE", "temporarily unavailable"),
                _VALID_GENERATION_JSON,
            ]
        )
        output = generator.generate(_generation_evidence())
        self.assertEqual(output.status, "answered")
        self.assertEqual(client.models.calls, 2)

    def test_permanent_not_found_is_not_retried(self) -> None:
        generator, client = self._generator(
            [_ProviderFailure(404, "NOT_FOUND", "model no longer available")]
        )
        with self.assertRaises(GeneratorError) as ctx:
            generator.generate(_generation_evidence())
        self.assertEqual(client.models.calls, 1)
        self.assertIn("not fully configured", ctx.exception.user_message)

    def test_provider_message_never_exposes_api_key(self) -> None:
        generator, _client = self._generator(
            [_ProviderFailure(503, "UNAVAILABLE", "bad request for secret-key")],
            max_retries=0,
        )
        with self.assertRaises(GeneratorError) as ctx:
            generator.generate(_generation_evidence())
        self.assertNotIn("secret-key", ctx.exception.technical_message)
        self.assertIn("[REDACTED]", ctx.exception.technical_message)

    def test_invalid_model_json_is_retried_within_the_same_bound(self) -> None:
        generator, client = self._generator(["not json at all", _VALID_GENERATION_JSON])
        output = generator.generate(_generation_evidence())
        self.assertEqual(output.status, "answered")
        self.assertEqual(client.models.calls, 2)

    def test_classification_distinguishes_transient_and_permanent_errors(self) -> None:
        transient, transient_message = classify_provider_exception(
            _ProviderFailure(503, "UNAVAILABLE", "down")
        )
        permanent, permanent_message = classify_provider_exception(
            _ProviderFailure(401, "UNAUTHENTICATED", "bad key")
        )
        self.assertTrue(transient)
        self.assertIn("temporarily unable", transient_message)
        self.assertFalse(permanent)
        self.assertIn("not fully configured", permanent_message)

    def test_total_deadline_stops_retries_without_becoming_a_refusal(self) -> None:
        clock = _FakeClock()
        generator, client = self._generator(
            [
                _ProviderFailure(503, "UNAVAILABLE", "down"),
                _ProviderFailure(503, "UNAVAILABLE", "down"),
                _ProviderFailure(503, "UNAVAILABLE", "down"),
            ],
            max_retries=2,
            on_call=lambda: clock.advance(9.0),
            timeout_seconds=9,
            total_deadline_seconds=10,
            clock=clock,
        )

        with self.assertRaises(GeneratorError) as ctx:
            generator.generate(_generation_evidence())

        self.assertEqual(client.models.calls, 1)
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("deadline", ctx.exception.technical_message.lower())
        self.assertNotIn("do not contain information", ctx.exception.user_message)

    def test_no_attempt_starts_when_the_deadline_is_already_spent(self) -> None:
        # First reading starts the budget; the next shows it is already spent.
        clock = _SequenceClock([0.0, 9.0])
        generator, client = self._generator(
            [_VALID_GENERATION_JSON],
            timeout_seconds=9,
            total_deadline_seconds=10.0,
            clock=clock,
        )
        with self.assertRaises(GeneratorError):
            generator.generate(_generation_evidence())
        self.assertEqual(client.models.calls, 0)

    def test_prompt_contains_numerical_and_context_grounding_rules(self) -> None:
        prompt, evidence_map = build_grounded_prompt(
            _generation_evidence(),
            interpretation_note="INTERPRETATION-MARKER",
        )
        self.assertIn("E1", evidence_map)
        self.assertIn("Numerical reasoning", prompt)
        self.assertIn("Show the arithmetic", prompt)
        self.assertIn("Prior conversation is not evidence", prompt)
        self.assertIn("INTERPRETATION-MARKER", prompt)


if __name__ == "__main__":
    unittest.main()

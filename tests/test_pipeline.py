"""End-to-end tests for the complete RAGPipeline (ingestion -> retrieval -> generation -> cache -> invalidation)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.generation.gemini_client import RawGenerationOutput
from app.pipeline import RAGPipeline
from config.settings import Settings
from tests.test_retrieval import SemanticTestEmbedder


class ScriptedGenerator:
    """Deterministic generator returning grounded answers based on retrieved evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def ensure_configured(self) -> None:
        return None

    def generate(self, evidence, interpretation_note: str = "") -> RawGenerationOutput:
        self.calls += 1
        top = evidence.candidates[0].chunk
        if "three days" in top.raw_text.lower():
            return RawGenerationOutput(
                status="answered",
                answer="No. Employees may work remotely for up to three days per week.",
                citations=[
                    {
                        "evidence_id": "E1",
                        "quote": "Employees may work remotely for up to three days per week.",
                    }
                ],
            )
        if "four days" in top.raw_text.lower():
            return RawGenerationOutput(
                status="answered",
                answer="No. Employees may work remotely for up to four days per week.",
                citations=[
                    {
                        "evidence_id": "E1",
                        "quote": "Employees may work remotely for up to four days per week.",
                    }
                ],
            )
        return RawGenerationOutput(
            status="insufficient",
            answer="The policy documents do not contain information about this.",
            citations=[],
        )


class EvidenceEchoGenerator:
    """Grounded stub that quotes the top retrieved passage verbatim."""

    def __init__(self) -> None:
        self.calls = 0
        self.seen_questions: list[str] = []
        self.seen_notes: list[str] = []

    def ensure_configured(self) -> None:
        return None

    def generate(self, evidence, interpretation_note: str = "") -> RawGenerationOutput:
        self.calls += 1
        self.seen_questions.append(evidence.question)
        self.seen_notes.append(interpretation_note)
        top = evidence.candidates[0].chunk
        quote = top.raw_text
        return RawGenerationOutput(
            status="answered",
            answer=f"Grounded answer: {quote}",
            citations=[{"evidence_id": "E1", "quote": quote}],
        )


class PipelineIntegrationTests(unittest.TestCase):
    def _make_settings(self, root: Path) -> Settings:
        return Settings(
            project_root=root,
            host="127.0.0.1",
            port=8000,
            gemini_api_key="test-key",
            gemini_model="gemini-3.5-flash-lite",
            gemini_timeout_seconds=10,
            embedding_model="test-concept-embedder",
            documents_dir=root / "policies",
            index_dir=root / "data" / "index",
            db_path=root / "data" / "rag.db",
            chunk_size_chars=400,
            chunk_overlap_chars=60,
            retrieval_top_k=6,
            final_evidence_k=4,
            min_rerank_score=0.20,
            cache_max_entries=100,
            cache_ttl_seconds=3600,
        )

    def test_end_to_end_answer_cache_and_kb_update_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policies = root / "policies"
            policies.mkdir()
            policy_file = policies / "03_remote_work_policy.md"
            policy_file.write_text(
                "# Remote Work Policy\n\n"
                "## 2. Weekly Allowance\n"
                "Employees may work remotely for up to three days per week.\n",
                encoding="utf-8",
            )

            gen = ScriptedGenerator()
            pipeline = RAGPipeline(
                settings=self._make_settings(root),
                embedder=SemanticTestEmbedder(),
                generator=gen,
            )
            try:
                q = "Can employees work remotely five days a week?"
                res1 = pipeline.ask(q)
                self.assertTrue(res1.answered)
                self.assertIn("three days", res1.answer)
                self.assertEqual(res1.citations[0].doc_id, "03_remote_work_policy")
                self.assertEqual(res1.citations[0].section, "2")
                self.assertEqual(gen.calls, 1)

                # Second identical question must be served from SQLite cache without calling LLM again.
                res2 = pipeline.ask("  can employees work remotely five days a week? ")
                self.assertTrue(res2.from_cache)
                self.assertEqual(res2.question, "  can employees work remotely five days a week? ")
                self.assertEqual(gen.calls, 1)

                # Policy update must rebuild index, invalidate cache, and produce updated answer.
                policy_file.write_text(
                    "# Remote Work Policy\n\n"
                    "## 2. Weekly Allowance\n"
                    "Employees may work remotely for up to four days per week.\n",
                    encoding="utf-8",
                )
                res3 = pipeline.ask(q)
                self.assertFalse(res3.from_cache)
                self.assertIn("four days", res3.answer)
                self.assertEqual(gen.calls, 2)

                # Unrelated question must be refused cleanly.
                refusal = pipeline.ask("Can I bring my dog to the office?")
                self.assertFalse(refusal.answered)
                self.assertEqual(refusal.citations, ())
            finally:
                pipeline.close()

            # Changing embedding model must trigger index rebuild AND invalidate old cache entries.
            class AlternateModelEmbedder(SemanticTestEmbedder):
                @property
                def model_name(self) -> str:
                    return "test-concept-embedder-v2"

            pipeline_v2 = RAGPipeline(
                settings=self._make_settings(root),
                embedder=AlternateModelEmbedder(),
                generator=gen,
            )
            try:
                res4 = pipeline_v2.ask(q)
                self.assertFalse(res4.from_cache)
                self.assertEqual(gen.calls, 3)
                self.assertEqual(pipeline_v2.index_manager.vector_store.metadata.embedding_model, "test-concept-embedder-v2")
            finally:
                pipeline_v2.close()

    def test_conversation_follow_up_is_resolved_and_isolated_by_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policies = root / "policies"
            policies.mkdir()
            (policies / "06_it_policy.md").write_text(
                "# IT Equipment and Security Policy\n\n"
                "## 1. Equipment\n"
                "Each employee receives a company laptop.\n\n"
                "## 2. Loss or theft\n"
                "Report a lost or stolen device to IT Support within 24 hours.\n",
                encoding="utf-8",
            )
            generator = EvidenceEchoGenerator()
            pipeline = RAGPipeline(
                settings=self._make_settings(root),
                embedder=SemanticTestEmbedder(),
                generator=generator,
            )
            try:
                first = pipeline.ask(
                    "What happens if I lose my company laptop?",
                    session_id="session-a",
                )
                self.assertTrue(first.answered)
                self.assertEqual(first.session_id, "session-a")
                self.assertEqual(generator.calls, 1)

                follow_up = pipeline.ask("What if it was stolen?", session_id="session-a")
                self.assertTrue(follow_up.answered)
                self.assertEqual(follow_up.question, "What if it was stolen?")
                self.assertIn("laptop", follow_up.resolved_question)
                self.assertEqual(generator.calls, 2)

                # A new session cannot resolve the pronoun and asks for clarification
                # without calling the generator.
                isolated = pipeline.ask("What if it was stolen?", session_id="session-b")
                self.assertFalse(isolated.answered)
                self.assertTrue(isolated.clarification)
                self.assertEqual(generator.calls, 2)
            finally:
                pipeline.close()

    def test_knowledge_base_overview_is_built_from_metadata_without_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policies = root / "policies"
            policies.mkdir()
            (policies / "01_annual_leave_policy.md").write_text(
                "# Annual Leave Policy\n\n## 1. Entitlement\n20 days of annual leave.\n",
                encoding="utf-8",
            )
            (policies / "06_it_policy.md").write_text(
                "# IT Equipment and Security Policy\n\n## 1. Equipment\nCompany laptops.\n",
                encoding="utf-8",
            )
            generator = EvidenceEchoGenerator()
            pipeline = RAGPipeline(
                settings=self._make_settings(root),
                embedder=SemanticTestEmbedder(),
                generator=generator,
            )
            try:
                result = pipeline.ask("Outline the policies in the knowledge base.")
                self.assertTrue(result.answered)
                self.assertIn("2 indexed document(s)", result.answer)
                self.assertIn("01_annual_leave_policy", result.answer)
                self.assertIn("06_it_policy", result.answer)
                self.assertEqual(len(result.citations), 2)
                self.assertEqual(generator.calls, 0)
            finally:
                pipeline.close()


if __name__ == "__main__":
    unittest.main()

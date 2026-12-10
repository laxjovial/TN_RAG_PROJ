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

    def generate(self, evidence) -> RawGenerationOutput:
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


class PipelineIntegrationTests(unittest.TestCase):
    def _make_settings(self, root: Path) -> Settings:
        return Settings(
            project_root=root,
            host="127.0.0.1",
            port=8000,
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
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
            request_timeout_seconds=30,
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


if __name__ == "__main__":
    unittest.main()

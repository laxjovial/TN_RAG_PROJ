"""Tests for the interactive terminal interface (no live model or API server needed)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app import cli
from app.errors import ConfigurationError, KnowledgeBaseError, QuestionValidationError
from app.generation.gemini_client import GeneratorError
from app.models import AnswerResult, Citation, IndexMetadata
from app.pipeline import RAGPipeline
from config.settings import Settings
from tests.test_pipeline import ScriptedGenerator
from tests.test_retrieval import SemanticTestEmbedder


METADATA = IndexMetadata(
    kb_version="abcdef1234567890",
    embedding_model="stub-embedder",
    embedding_dimension=4,
    chunk_count=3,
    doc_hashes={"01_leave": "hash"},
    created_at="2026-01-01T00:00:00+00:00",
)

ANSWER = AnswerResult(
    question="How much annual leave do I get?",
    answered=True,
    answer="Employees receive 20 days of paid annual leave per year.",
    citations=(Citation("01_leave", "2", "20 days of paid annual leave per year."),),
    evidence_status="sufficient",
    kb_version="abcdef1234567890",
)

REFUSAL = AnswerResult(
    question="Can I bring my dog?",
    answered=False,
    answer="The policy documents do not contain information about this.",
    citations=(),
    evidence_status="insufficient",
    kb_version="abcdef1234567890",
)


def _input_from(values: list[str]):
    iterator = iter(values)

    def read(_prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    return read


class FakePipeline:
    """Pipeline stub that returns queued results or raises queued exceptions."""

    def __init__(self, responses=None, ready_error: Exception | None = None) -> None:
        self.responses = list(responses or [])
        self.ready_error = ready_error
        self.questions: list[str] = []
        self.session_ids: list[str | None] = []
        self.closed = False

    def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
        if self.ready_error is not None:
            raise self.ready_error
        return METADATA

    def ask(self, question: str, session_id: str | None = None) -> AnswerResult:
        self.questions.append(question)
        self.session_ids.append(session_id)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class CliTests(unittest.TestCase):
    def _run(self, values: list[str], pipeline: FakePipeline) -> tuple[int, str]:
        outputs: list[str] = []
        code = cli.main(
            pipeline_factory=lambda: pipeline,
            input_fn=_input_from(values),
            output_fn=outputs.append,
        )
        return code, "\n".join(outputs)

    def test_startup_prints_banner_index_summary_and_closes(self) -> None:
        pipeline = FakePipeline()
        code, output = self._run(["exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("DOCUMENT RAG ASSISTANT", output)
        self.assertIn("Knowledge base: 1 document(s), 3 chunk(s)", output)
        self.assertIn("model=stub-embedder (4d)", output)
        self.assertIn("Assistant ready.", output)
        self.assertIn("Goodbye.", output)
        self.assertTrue(pipeline.closed)

    def test_answer_displays_answer_and_citations(self) -> None:
        pipeline = FakePipeline(responses=[ANSWER])
        code, output = self._run(["How much annual leave do I get?", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertEqual(pipeline.questions, ["How much annual leave do I get?"])
        self.assertIn("Assistant:", output)
        self.assertIn("20 days of paid annual leave", output)
        self.assertIn("Sources:", output)
        self.assertIn("Document: 01_leave", output)
        self.assertIn("Section: 2", output)
        self.assertIn('Quote: "20 days of paid annual leave per year."', output)

    def test_multiple_questions_in_one_session(self) -> None:
        second = AnswerResult(
            question="Can I bring my dog?",
            answered=True,
            answer="Pets are not permitted.",
            citations=(Citation("02_office", "1", "Pets are not permitted."),),
            evidence_status="sufficient",
            kb_version="abcdef1234567890",
        )
        pipeline = FakePipeline(responses=[ANSWER, second])
        code, output = self._run(
            ["How much annual leave do I get?", "Can I bring my dog?", "quit"],
            pipeline,
        )

        self.assertEqual(code, 0)
        self.assertEqual(len(pipeline.questions), 2)
        self.assertIn("20 days of paid annual leave", output)
        self.assertIn("Pets are not permitted.", output)

    def test_refusal_is_clearly_distinguished_from_an_answer(self) -> None:
        pipeline = FakePipeline(responses=[REFUSAL])
        code, output = self._run(["Can I bring my dog?", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("Assistant (no grounded answer):", output)
        self.assertIn("do not contain information", output)
        self.assertNotIn("Sources:", output)

    def test_empty_input_is_handled_without_crashing(self) -> None:
        pipeline = FakePipeline()
        code, output = self._run(["", "   ", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("Please enter a question. Your question cannot be empty.", output)
        self.assertEqual(pipeline.questions, [])

    def test_help_command_lists_commands_and_does_not_ask_a_question(self) -> None:
        pipeline = FakePipeline()
        code, output = self._run(["help", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("Commands:", output)
        self.assertIn("help", output)
        self.assertIn("exit", output)
        self.assertEqual(pipeline.questions, [])

    def test_provider_failure_is_safe_logged_and_session_continues(self) -> None:
        pipeline = FakePipeline(
            responses=[GeneratorError("provider secret /tmp/key.txt"), ANSWER]
        )
        with self.assertLogs("app.cli", level="DEBUG") as logs:
            code, output = self._run(["First question", "Second question", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("Assistant error: The assistant is temporarily unable", output)
        self.assertNotIn("provider secret", output)
        self.assertIn("provider secret", "\n".join(logs.output))
        # Session must continue and answer the next question.
        self.assertIn("20 days of paid annual leave", output)

    def test_unexpected_exception_is_not_leaked_but_is_logged(self) -> None:
        pipeline = FakePipeline(responses=[RuntimeError("internal path /srv/secret.py")])
        with self.assertLogs("app.cli", level="DEBUG") as logs:
            code, output = self._run(["Crash please", "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn(cli.SAFE_INTERNAL_MESSAGE, output)
        self.assertNotIn("/srv/secret.py", output)
        self.assertIn("/srv/secret.py", "\n".join(logs.output))

    def test_all_questions_share_one_conversation_session(self) -> None:
        pipeline = FakePipeline(responses=[ANSWER, REFUSAL])
        code, _output = self._run(
            ["How much annual leave do I get?", "Can I bring my dog?", "exit"],
            pipeline,
        )

        self.assertEqual(code, 0)
        self.assertEqual(len(pipeline.session_ids), 2)
        self.assertTrue(pipeline.session_ids[0])
        self.assertEqual(pipeline.session_ids[0], pipeline.session_ids[1])

    def test_question_validation_error_uses_safe_message(self) -> None:
        pipeline = FakePipeline(
            responses=[
                QuestionValidationError(
                    "Question length 1200 exceeds 1000 characters.",
                    user_message="Your question is too long. Please keep it within 1000 characters.",
                )
            ]
        )
        with self.assertLogs("app.cli", level="DEBUG"):
            code, output = self._run(["x" * 50, "exit"], pipeline)

        self.assertEqual(code, 0)
        self.assertIn("Your question is too long", output)
        self.assertNotIn("1200", output)

    def test_startup_error_is_safe_and_logged(self) -> None:
        pipeline = FakePipeline(
            ready_error=KnowledgeBaseError(
                "Documents directory not found: /srv/private/policies",
                user_message="No policy documents are available yet. Please contact the administrator.",
            )
        )
        with self.assertLogs("app.cli", level="DEBUG") as logs:
            code, output = self._run(["exit"], pipeline)

        self.assertEqual(code, 1)
        self.assertIn("Setup error: No policy documents are available yet.", output)
        self.assertNotIn("/srv/private/policies", output)
        self.assertIn("/srv/private/policies", "\n".join(logs.output))
        self.assertTrue(pipeline.closed)

    def test_pipeline_initialization_error_is_safe_and_logged(self) -> None:
        def failing_factory():
            raise ConfigurationError("GEMINI_API_KEY missing for secret-key-id")

        outputs: list[str] = []
        with self.assertLogs("app.cli", level="DEBUG") as logs:
            code = cli.main(
                pipeline_factory=failing_factory,
                input_fn=_input_from(["exit"]),
                output_fn=outputs.append,
            )
        output = "\n".join(outputs)

        self.assertEqual(code, 1)
        self.assertIn("Setup error: The assistant is not fully configured.", output)
        self.assertNotIn("secret-key-id", output)
        self.assertIn("secret-key-id", "\n".join(logs.output))

    def test_keyboard_interrupt_at_prompt_exits_gracefully(self) -> None:
        pipeline = FakePipeline()

        def interrupted(_prompt: str = "") -> str:
            raise KeyboardInterrupt

        outputs: list[str] = []
        code = cli.main(
            pipeline_factory=lambda: pipeline,
            input_fn=interrupted,
            output_fn=outputs.append,
        )

        self.assertEqual(code, 0)
        self.assertIn("Goodbye.", "\n".join(outputs))
        self.assertTrue(pipeline.closed)

    def test_cli_uses_real_pipeline_with_stub_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policies = root / "policies"
            policies.mkdir()
            (policies / "03_remote_work_policy.md").write_text(
                "# Remote Work Policy\n\n"
                "## 2. Weekly Allowance\n"
                "Employees may work remotely for up to three days per week.\n",
                encoding="utf-8",
            )
            settings = Settings(
                project_root=root,
                host="127.0.0.1",
                port=8000,
                gemini_api_key="test-key",
                gemini_model="gemini-3.5-flash-lite",
                gemini_timeout_seconds=10,
                embedding_model="test-concept-embedder",
                documents_dir=policies,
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
            pipeline = RAGPipeline(
                settings=settings,
                embedder=SemanticTestEmbedder(),
                generator=ScriptedGenerator(),
            )
            try:
                outputs: list[str] = []
                code = cli.run(
                    pipeline,
                    input_fn=_input_from(
                        ["Can employees work remotely five days a week?", "exit"]
                    ),
                    output_fn=outputs.append,
                )
            finally:
                pipeline.close()

            output = "\n".join(outputs)
            self.assertEqual(code, 0)
            self.assertIn("three days per week", output)
            self.assertIn("Document: 03_remote_work_policy", output)
            self.assertIn("Section: 2", output)

    def test_eof_exits_cleanly(self) -> None:
        pipeline = FakePipeline()

        def eof(_prompt: str = "") -> str:
            raise EOFError

        outputs: list[str] = []
        code = cli.main(
            pipeline_factory=lambda: pipeline,
            input_fn=eof,
            output_fn=outputs.append,
        )

        self.assertEqual(code, 0)
        self.assertIn("Goodbye.", "\n".join(outputs))
        self.assertTrue(pipeline.closed)


if __name__ == "__main__":
    unittest.main()

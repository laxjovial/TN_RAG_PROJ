"""Interactive terminal interface for the document-grounded RAG engine.

The CLI talks directly to :class:`app.pipeline.RAGPipeline`; it does not require
the FastAPI server to be running. Retrieval, generation, verification, indexing,
and caching all use the same shared pipeline implementation.
"""

from __future__ import annotations

import argparse
import logging
from typing import Callable, Protocol
from uuid import uuid4

from app.errors import RAGError
from app.models import AnswerResult, IndexMetadata
from app.pipeline import RAGPipeline


logger = logging.getLogger(__name__)

SAFE_INTERNAL_MESSAGE = "Something went wrong while processing your question. Please try again later."
EMPTY_QUESTION_MESSAGE = "Please enter a question. Your question cannot be empty."

WELCOME_BANNER = """========================================
       DOCUMENT RAG ASSISTANT
========================================

Ask questions about your indexed documents.
Type 'help' for commands or 'exit' to quit."""

HELP_TEXT = """Commands:
  help   Show this help message.
  exit   Exit the assistant.
  quit   Exit the assistant.

Ask any question about the indexed documents. Answers are limited to the
retrieved evidence; the assistant will refuse when the documents do not
establish an answer."""


class PipelineLike(Protocol):
    """Minimal pipeline interface required by the CLI (useful for tests)."""

    def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
        """Prepare the knowledge base and return its metadata."""
        ...

    def ask(self, question: str, session_id: str | None = None) -> AnswerResult:
        """Answer a question using the shared RAG pipeline."""
        ...

    def close(self) -> None:
        """Release pipeline resources."""
        ...


def _index_summary(metadata: IndexMetadata) -> str:
    return (
        f"Knowledge base: {len(metadata.doc_hashes)} document(s), "
        f"{metadata.chunk_count} chunk(s), "
        f"model={metadata.embedding_model} ({metadata.embedding_dimension}d), "
        f"version={metadata.kb_version[:12]}"
    )


def format_answer(result: AnswerResult) -> str:
    """Render an answer and its verified citations for terminal display."""
    lines: list[str] = []

    if not result.answered:
        label = "Assistant (needs clarification):" if result.clarification else "Assistant (no grounded answer):"
        lines.append(label)
        lines.append(result.answer)
        return "\n".join(lines)

    lines.append("Assistant:")
    lines.append(result.answer)

    if result.citations:
        lines.append("")
        lines.append("Sources:")
        for citation in result.citations:
            lines.append(f"- Document: {citation.doc_id}")
            lines.append(f"  Section: {citation.section}")
            lines.append(f'  Quote: "{citation.quote}"')
    else:
        lines.append("")
        lines.append("Sources: (none)")
    return "\n".join(lines)


def run(
    pipeline: PipelineLike,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    session_id: str | None = None,
) -> int:
    """Run an interactive question/answer loop against an initialized pipeline.

    All questions in one CLI process share a conversation session so follow-up
    questions such as "What if it was stolen?" can be resolved. The session is
    in-memory only and disappears when the process exits.
    """
    active_session = session_id or uuid4().hex
    try:
        metadata = pipeline.ensure_ready()
    except RAGError as exc:
        logger.debug("CLI startup failed (%s): %s", type(exc).__name__, exc.technical_message)
        output_fn(f"Setup error: {exc.user_message}")
        return 1
    except Exception:
        logger.debug("Unexpected CLI startup failure", exc_info=True)
        output_fn(f"Setup error: {SAFE_INTERNAL_MESSAGE}")
        return 1

    output_fn(WELCOME_BANNER)
    output_fn("")
    output_fn(_index_summary(metadata))
    output_fn("")
    output_fn("Assistant ready.")
    output_fn("")

    while True:
        try:
            raw_question = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            output_fn("Goodbye.")
            return 0

        question = raw_question.strip()
        if not question:
            output_fn(EMPTY_QUESTION_MESSAGE)
            output_fn("")
            continue

        command = question.lower()
        if command in {"exit", "quit"}:
            output_fn("Goodbye.")
            return 0
        if command == "help":
            output_fn(HELP_TEXT)
            output_fn("")
            continue

        try:
            result = pipeline.ask(question, session_id=active_session)
        except RAGError as exc:
            logger.debug("CLI request failed (%s): %s", type(exc).__name__, exc.technical_message)
            output_fn("")
            output_fn(f"Assistant error: {exc.user_message}")
            output_fn("")
            continue
        except Exception:
            logger.debug("Unexpected CLI request failure", exc_info=True)
            output_fn("")
            output_fn(f"Assistant error: {SAFE_INTERNAL_MESSAGE}")
            output_fn("")
            continue

        output_fn("")
        output_fn(format_answer(result))
        output_fn("")


def main(
    pipeline_factory: Callable[[], PipelineLike] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    verbose: bool = False,
    session_id: str | None = None,
) -> int:
    """CLI entry point: construct the shared pipeline and run the terminal loop."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    factory = pipeline_factory or RAGPipeline

    try:
        pipeline = factory()
    except RAGError as exc:
        logger.debug("CLI initialization failed (%s): %s", type(exc).__name__, exc.technical_message)
        output_fn(f"Setup error: {exc.user_message}")
        return 1
    except Exception:
        logger.debug("Unexpected CLI initialization failure", exc_info=True)
        output_fn(f"Setup error: {SAFE_INTERNAL_MESSAGE}")
        return 1

    try:
        return run(
            pipeline,
            input_fn=input_fn,
            output_fn=output_fn,
            session_id=session_id,
        )
    except KeyboardInterrupt:
        output_fn("")
        output_fn("Goodbye.")
        return 0
    finally:
        try:
            pipeline.close()
        except Exception:
            logger.debug("Failed to close pipeline resources cleanly", exc_info=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive terminal interface for the document-grounded RAG engine."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show technical diagnostics (paths, provider errors, tracebacks) in the terminal.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    raise SystemExit(main(verbose=args.verbose))

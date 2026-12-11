"""Orchestrates evidence investigation, grounded generation, and citation verification."""

from __future__ import annotations

import logging

from app.generation.citation_verifier import verify_citations
from app.generation.gemini_client import GeneratorBackend, GeneratorError, build_grounded_prompt
from app.models import AnswerResult, EvidenceStatus
from app.query_understanding import QueryUnderstanding
from app.retrieval.evidence_investigator import EvidenceInvestigator


logger = logging.getLogger(__name__)

DEFAULT_REFUSAL_ANSWER = "The policy documents do not contain information about this."


class AnswerService:
    """Produces verified answers or justified refusals from retrieved evidence."""

    def __init__(
        self,
        investigator: EvidenceInvestigator,
        generator: GeneratorBackend,
        kb_version: str = "",
    ) -> None:
        self.investigator = investigator
        self.generator = generator
        self.kb_version = kb_version

    def answer_question(
        self,
        question: str,
        original_question: str | None = None,
        understanding: QueryUnderstanding | None = None,
    ) -> AnswerResult:
        """Investigate evidence, generate an answer, and enforce citation verification.

        ``question`` is the standalone, context-resolved retrieval question.
        ``original_question`` is what the user actually typed. The latter is preserved
        for traceability and API compatibility.
        """
        original = original_question or question
        # Verify the generator is configured even if the question is later refused,
        # so misconfigured providers fail with 500 rather than looking like a refusal.
        self.generator.ensure_configured()

        evidence = self.investigator.investigate(question, understanding=understanding)
        if evidence.status == "insufficient" or not evidence.candidates:
            return AnswerResult(
                question=original,
                answered=False,
                answer=DEFAULT_REFUSAL_ANSWER,
                citations=(),
                evidence_status="insufficient",
                kb_version=self.kb_version,
                from_cache=False,
                resolved_question=question,
            )

        interpretation_note = understanding.prompt_note if understanding else ""
        _, evidence_map = build_grounded_prompt(evidence, interpretation_note=interpretation_note)
        if interpretation_note:
            raw_output = self.generator.generate(evidence, interpretation_note=interpretation_note)
        else:
            raw_output = self.generator.generate(evidence)

        if raw_output.status == "insufficient":
            return AnswerResult(
                question=original,
                answered=False,
                answer=raw_output.answer or DEFAULT_REFUSAL_ANSWER,
                citations=(),
                evidence_status="insufficient",
                kb_version=self.kb_version,
                from_cache=False,
                resolved_question=question,
            )

        verified = verify_citations(raw_output.citations, evidence_map)
        if not raw_output.answer.strip() or not verified:
            # A model that does not provide a usable answer with verifiable quotations
            # has failed to produce a grounded answer. This is a grounding/execution
            # failure (HTTP 500), never a document-gap refusal, so it cannot be
            # mistaken for an honest "not in the documents" response.
            logger.error(
                "Citation verification rejected the model output for question=%r "
                "(status=%s, citations=%d, verified=%d).",
                question,
                raw_output.status,
                len(raw_output.citations),
                len(verified),
            )
            raise GeneratorError(
                f"Model output failed grounding verification for question={question!r} "
                f"(status={raw_output.status}, citations={len(raw_output.citations)}, "
                f"verified={len(verified)}).",
                user_message=(
                    "The assistant could not produce a verified answer from the policy "
                    "documents. Please try again shortly."
                ),
            )

        final_status: EvidenceStatus = (
            raw_output.status
            if raw_output.status in ("partial", "conflicting")
            else "sufficient"
        )
        answer = raw_output.answer.strip()
        clarification = understanding.clarification if understanding else ""
        # The prompt already asks the model to request clarification. Append the
        # deterministic clarification only when the model did not ask a question of
        # its own, so the user does not receive the same request twice.
        if clarification and "?" not in answer and clarification not in answer:
            answer = f"{answer}\n\n{clarification}"
        return AnswerResult(
            question=original,
            answered=True,
            answer=answer,
            citations=tuple(verified),
            evidence_status=final_status,
            kb_version=self.kb_version,
            from_cache=False,
            resolved_question=question,
            clarification=clarification,
        )

"""Orchestrates evidence investigation, grounded generation, and citation verification."""

from __future__ import annotations

from app.generation.citation_verifier import verify_citations
from app.generation.gemini_client import GeneratorBackend, build_grounded_prompt
from app.models import AnswerResult, EvidenceStatus
from app.retrieval.evidence_investigator import EvidenceInvestigator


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

    def answer_question(self, question: str) -> AnswerResult:
        """Investigate evidence, generate an answer, and enforce citation verification."""
        # Verify the generator is configured even if the question is later refused,
        # so misconfigured providers fail with 500 rather than looking like a refusal.
        self.generator.ensure_configured()

        evidence = self.investigator.investigate(question)
        if evidence.status == "insufficient" or not evidence.candidates:
            return AnswerResult(
                question=question,
                answered=False,
                answer=DEFAULT_REFUSAL_ANSWER,
                citations=(),
                evidence_status="insufficient",
                kb_version=self.kb_version,
                from_cache=False,
            )

        _, evidence_map = build_grounded_prompt(evidence)
        raw_output = self.generator.generate(evidence)

        if raw_output.status == "insufficient":
            return AnswerResult(
                question=question,
                answered=False,
                answer=raw_output.answer or DEFAULT_REFUSAL_ANSWER,
                citations=(),
                evidence_status="insufficient",
                kb_version=self.kb_version,
                from_cache=False,
            )

        verified = verify_citations(raw_output.citations, evidence_map)
        if not raw_output.answer.strip() or not verified:
            # Enforce citation integrity: every submitted citation must verify cleanly.
            return AnswerResult(
                question=question,
                answered=False,
                answer=DEFAULT_REFUSAL_ANSWER,
                citations=(),
                evidence_status="insufficient",
                kb_version=self.kb_version,
                from_cache=False,
            )

        final_status: EvidenceStatus = (
            raw_output.status
            if raw_output.status in ("partial", "conflicting")
            else "sufficient"
        )
        return AnswerResult(
            question=question,
            answered=True,
            answer=raw_output.answer,
            citations=tuple(verified),
            evidence_status=final_status,
            kb_version=self.kb_version,
            from_cache=False,
        )

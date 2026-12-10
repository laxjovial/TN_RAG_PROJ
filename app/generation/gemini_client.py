"""Gemini LLM client and prompt construction for grounded policy Q&A."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Protocol

from app.errors import RAGError
from app.models import EvidencePackage, RetrievedCandidate


class GeneratorError(RAGError):
    """Raised when the LLM provider is unconfigured, unreachable, or returns invalid output."""

    status_code = 500
    default_user_message = (
        "The assistant is temporarily unable to process your question. Please try again shortly."
    )


@dataclass(frozen=True)
class RawGenerationOutput:
    """Structured raw response parsed from the LLM before citation verification."""

    status: str  # "answered" | "partial" | "conflicting" | "insufficient"
    answer: str
    citations: list[dict[str, str]]


class GeneratorBackend(Protocol):
    """Protocol for pluggable grounded answer generators."""

    def ensure_configured(self) -> None:
        """Raise GeneratorError if provider credentials or client configuration are missing."""
        ...

    def generate(self, evidence: EvidencePackage) -> RawGenerationOutput:
        """Generate a structured answer and evidence citations from retrieved passages."""
        ...


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def build_grounded_prompt(evidence: EvidencePackage) -> tuple[str, dict[str, RetrievedCandidate]]:
    """Build the system/user prompt and evidence lookup table E1..Ek."""
    evidence_map: dict[str, RetrievedCandidate] = {}
    blocks: list[str] = []

    for idx, candidate in enumerate(evidence.candidates, start=1):
        eid = f"E{idx}"
        evidence_map[eid] = candidate
        chunk = candidate.chunk
        blocks.append(
            f"[{eid}] doc_id={chunk.doc_id} | section={chunk.section} | heading={chunk.heading_title}\n"
            f"PASSAGE:\n{chunk.raw_text}\n"
            f"FULL_SECTION_CONTEXT:\n{chunk.parent_section_text}"
        )

    evidence_text = "\n\n---\n\n".join(blocks)
    prompt = f"""You are a precise document-grounded assistant. Answer the user's question using ONLY the provided evidence blocks below.

RULES:
1. Never use outside knowledge, assumptions, or guesses. If the evidence does not establish the answer, return status "insufficient".
2. Answer directly first (for example: "Yes. ...", "No. ...", or the direct rule), then state the relevant limits, eligibility conditions, exceptions, or context from the evidence.
3. If the evidence establishes part of the question but leaves an important part unresolved, return status "partial", state clearly what the documents establish, explain what is not covered, and advise contacting HR or a supervisor.
4. If two evidence blocks conflict, return status "conflicting", cite both provisions, explain the conflict, and advise contacting HR or a supervisor.
5. Every factual claim in "answer" must be backed by at least one citation in "citations".
6. For each citation, provide "evidence_id" (like "E1") and "quote" copied word-for-word from that evidence block's PASSAGE or FULL_SECTION_CONTEXT.
7. Cite ONLY evidence blocks you actually relied on. If status is "insufficient", return "citations": [] and "answer": "The policy documents do not contain information about this.".

RETRIEVAL INVESTIGATION NOTE:
status={evidence.status}; notes={evidence.notes or "none"}

EVIDENCE:
{evidence_text}

QUESTION:
{evidence.question}

Respond with valid JSON ONLY matching this exact schema:
{{
  "status": "answered" | "partial" | "conflicting" | "insufficient",
  "answer": "<plain language answer>",
  "citations": [
    {{
      "evidence_id": "E1",
      "quote": "<exact verbatim quote from the evidence block>"
    }}
  ]
}}"""
    return prompt, evidence_map


def parse_llm_json(raw_text: str) -> RawGenerationOutput:
    """Parse structured JSON returned by the LLM."""
    text = raw_text.strip()
    fence_match = _JSON_BLOCK_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        # Try extracting outermost JSON object if extra prose surrounded it.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise GeneratorError(
                "Model returned non-JSON response.",
                user_message="The assistant received an invalid response from the model. Please try again.",
            ) from exc
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as inner_exc:
            raise GeneratorError(
                "Model returned malformed JSON response.",
                user_message="The assistant received an invalid response from the model. Please try again.",
            ) from inner_exc

    if not isinstance(payload, dict):
        raise GeneratorError(
            "Model JSON payload must be an object.",
            user_message="The assistant received an invalid response from the model. Please try again.",
        )

    status = str(payload.get("status", "")).strip().lower()
    if status not in {"answered", "partial", "conflicting", "insufficient"}:
        raise GeneratorError(
            f"Unexpected generation status: {status!r}",
            user_message="The assistant received an invalid response from the model. Please try again.",
        )

    answer = str(payload.get("answer", "")).strip()
    raw_citations = payload.get("citations", [])
    if not isinstance(raw_citations, list):
        raw_citations = []

    citations: list[dict[str, str]] = []
    for item in raw_citations:
        if isinstance(item, dict):
            citations.append(
                {
                    "evidence_id": str(item.get("evidence_id", "")),
                    "quote": str(item.get("quote", "")),
                }
            )

    return RawGenerationOutput(status=status, answer=answer, citations=citations)


def _classify_gemini_exception(exc: Exception) -> str:
    """Map provider exception text to a safe user-facing message without exposing credentials."""
    msg = str(exc).lower()
    if any(tok in msg for tok in ("401", "403", "api key", "api_key", "unauthenticated", "permission")):
        return "The assistant is not fully configured. Please contact the administrator."
    return "The assistant is temporarily unable to process your question. Please try again shortly."


class GeminiGenerator:
    """Google Gemini generator using the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: int = 30,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._client = None

    def ensure_configured(self) -> None:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise GeneratorError(
                "GEMINI_API_KEY is missing or unconfigured.",
                user_message="The assistant is not fully configured. Please contact the administrator.",
            )

    def _get_client(self):
        self.ensure_configured()
        if self._client is not None:
            return self._client
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeneratorError(
                "google-genai package is required. Install dependencies from requirements.txt.",
                user_message="The assistant is not fully configured. Please contact the administrator.",
            ) from exc
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=self._timeout_seconds * 1000),
        )
        return self._client

    def generate(self, evidence: EvidencePackage) -> RawGenerationOutput:
        prompt, _ = build_grounded_prompt(evidence)
        client = self._get_client()
        try:
            from google.genai import types

            response = client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
        except Exception as exc:
            # Redact the configured API key if an SDK message echoes it.
            sanitized = str(exc)
            if self._api_key:
                sanitized = sanitized.replace(self._api_key, "[REDACTED]")
            raise GeneratorError(
                f"Gemini request failed ({type(exc).__name__}): {sanitized}",
                user_message=_classify_gemini_exception(exc),
            ) from exc

        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            raise GeneratorError(
                "Gemini returned an empty response.",
                user_message="The assistant received an invalid response from the model. Please try again.",
            )
        return parse_llm_json(raw_text)

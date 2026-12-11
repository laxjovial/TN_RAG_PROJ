"""Gemini LLM client and prompt construction for grounded policy Q&A."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Callable, Protocol

from app.errors import RAGError
from app.models import EvidencePackage, RetrievedCandidate


logger = logging.getLogger(__name__)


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

    def generate(
        self,
        evidence: EvidencePackage,
        interpretation_note: str = "",
    ) -> RawGenerationOutput:
        """Generate a structured answer and evidence citations from retrieved passages."""
        ...


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def build_grounded_prompt(
    evidence: EvidencePackage,
    interpretation_note: str = "",
) -> tuple[str, dict[str, RetrievedCandidate]]:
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
8. Numerical reasoning: when the question supplies a value (amount, date, duration, grade, or threshold) and the evidence provides a percentage, rate, formula, or threshold, apply the rule explicitly. Show the arithmetic and the resulting amount or decision. Do not calculate when a required input is missing. Respect inclusive/exclusive boundaries ("up to" vs "above"), and check time conditions before concluding. Do not let a calculation override an unmet condition.
9. False premises: if the question assumes something the evidence does not support, say so explicitly rather than accepting the premise.
10. Ambiguity: if the question could reasonably refer to different policies or entitlement tiers, state the likely interpretation, give the relevant tiers, and ask a concise clarification question. Do not merge unrelated policy areas merely because they share a word.
11. Prior conversation is not evidence. Only the evidence blocks below are authoritative; use the resolved question only to understand intent.

RETRIEVAL INVESTIGATION NOTE:
status={evidence.status}; notes={evidence.notes or "none"}

INTERPRETATION NOTE:
{interpretation_note or "none"}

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


_TRANSIENT_STATUS = frozenset(
    {
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "INTERNAL",
        "ABORTED",
        "CANCELLED",
    }
)
_PERMANENT_STATUS = frozenset(
    {
        "INVALID_ARGUMENT",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "FAILED_PRECONDITION",
    }
)
_TRANSIENT_CODES = frozenset({408, 429, 500, 502, 503, 504})
_PERMANENT_CODES = frozenset({400, 401, 403, 404, 422})


def classify_provider_exception(exc: Exception) -> tuple[bool, str]:
    """Return (is_transient, safe_user_message) for a provider exception.

    Retrying is only safe for genuinely transient failures. Authentication,
    permission, model-not-found, and invalid-request errors are permanent.
    """
    code = getattr(exc, "code", None)
    try:
        code_int = int(code) if code is not None else None
    except (TypeError, ValueError):
        code_int = None
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(exc).lower()

    if code_int in _PERMANENT_CODES or status in _PERMANENT_STATUS:
        if code_int in {401, 403, 404} or status in {"UNAUTHENTICATED", "PERMISSION_DENIED", "NOT_FOUND"}:
            return False, "The assistant is not fully configured. Please contact the administrator."
        return False, "The assistant could not process this request. Please contact the administrator."

    if code_int in _TRANSIENT_CODES or status in _TRANSIENT_STATUS:
        return True, "The assistant is temporarily unable to process your question. Please try again shortly."

    if any(
        token in msg
        for token in (
            "timeout",
            "timed out",
            "deadline exceeded",
            "temporarily unavailable",
            "service unavailable",
            "connection reset",
            "connection aborted",
            "connection refused",
            "429",
            "500",
            "502",
            "503",
            "504",
            "resource exhausted",
            "overloaded",
        )
    ):
        return True, "The assistant is temporarily unable to process your question. Please try again shortly."

    if any(
        token in msg
        for token in ("401", "403", "404", "api key", "api_key", "unauthenticated", "permission denied")
    ):
        return False, "The assistant is not fully configured. Please contact the administrator."

    # Unknown provider errors are not retried: a bounded retry must not mask a
    # permanent configuration or request problem.
    return False, "The assistant is temporarily unable to process your question. Please try again shortly."


class GeminiGenerator:
    """Google Gemini generator using the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: int = 30,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
        total_deadline_seconds: float = 40.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)
        self._total_deadline_seconds = max(0.0, float(total_deadline_seconds))
        self._sleep = sleep_fn
        self._clock = clock
        self._client = None

    @property
    def _attempt_timeout_seconds(self) -> float:
        """Per-attempt timeout that can never outlive the overall deadline."""
        return min(float(self._timeout_seconds), self._total_deadline_seconds)

    def _deadline_error(self, attempt: int, attempts: int) -> GeneratorError:
        return GeneratorError(
            f"Request deadline of {self._total_deadline_seconds:.1f}s exhausted before "
            f"attempt {attempt}/{attempts}.",
            user_message="The assistant took too long to respond. Please try again shortly.",
        )

    def _sanitize(self, message: str) -> str:
        if self._api_key:
            message = message.replace(self._api_key, "[REDACTED]")
        return message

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
            http_options=types.HttpOptions(timeout=int(self._attempt_timeout_seconds * 1000)),
        )
        return self._client

    def generate(
        self,
        evidence: EvidencePackage,
        interpretation_note: str = "",
    ) -> RawGenerationOutput:
        prompt, _ = build_grounded_prompt(evidence, interpretation_note=interpretation_note)
        deadline = self._clock() + self._total_deadline_seconds
        client = self._get_client()
        attempts = self._max_retries + 1
        last_error: GeneratorError | None = None

        for attempt in range(1, attempts + 1):
            # Never start an attempt that could outlive the overall deadline. This
            # caps retries plus backoff, not just each individual attempt.
            if deadline - self._clock() < self._attempt_timeout_seconds:
                raise self._deadline_error(attempt, attempts)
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
                raw_text = getattr(response, "text", None) or ""
                if not raw_text.strip():
                    raise GeneratorError(
                        f"Gemini returned an empty response on attempt {attempt}/{attempts}.",
                        user_message=(
                            "The assistant received an invalid response from the model. "
                            "Please try again."
                        ),
                    )
                return parse_llm_json(raw_text)
            except GeneratorError as exc:
                # Raised by empty-response/JSON parsing. Model output formatting can be
                # transient, so retry within the same bound as provider failures.
                last_error = exc
                if attempt < attempts:
                    delay = self._retry_base_delay_seconds * (2 ** (attempt - 1))
                    if self._clock() + delay >= deadline:
                        raise self._deadline_error(attempt + 1, attempts) from exc
                    logger.warning(
                        "Gemini output parse/empty failure (attempt %d/%d): %s",
                        attempt,
                        attempts,
                        self._sanitize(exc.technical_message),
                    )
                    self._sleep(delay)
                    continue
                raise
            except Exception as exc:
                transient, user_message = classify_provider_exception(exc)
                sanitized = self._sanitize(str(exc))
                last_error = GeneratorError(
                    f"Gemini request failed ({type(exc).__name__}) on attempt {attempt}/{attempts}: {sanitized}",
                    user_message=user_message,
                )
                if transient and attempt < attempts:
                    delay = self._retry_base_delay_seconds * (2 ** (attempt - 1))
                    if self._clock() + delay >= deadline:
                        raise self._deadline_error(attempt + 1, attempts) from exc
                    logger.warning(
                        "Gemini transient failure (attempt %d/%d), retrying in %.2fs: %s: %s",
                        attempt,
                        attempts,
                        delay,
                        type(exc).__name__,
                        sanitized,
                    )
                    self._sleep(delay)
                    continue
                raise last_error from exc

        # Defensive: the loop either returns or raises.
        assert last_error is not None
        raise last_error

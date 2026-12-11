"""Deterministic question understanding for retrieval and generation.

This module deliberately uses no LLM. It normalises conversational wording,
corrects likely typos against the corpus vocabulary, detects a few structurally
ambiguous question shapes, and detects knowledge-base overview requests. It never
invents document facts and never replaces the original user question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, Sequence

from app.indexing.bm25_index import canonicalize_token, tokenize_for_bm25
from app.retrieval.reranker import extract_focus_terms


LEAVE_TYPES = frozenset(
    {
        "annual",
        "sick",
        "maternity",
        "paternity",
        "parental",
        "study",
        "adoption",
        "adoptive",
        "compassionate",
        "bereavement",
        "unpaid",
        "shared",
        "sabbatical",
    }
)

_OVERVIEW_VERB_RE = re.compile(
    r"\b(outline|list|summari[sz]e|overview|enumerate|what\s+(?:policies|documents)|"
    r"which\s+(?:policies|documents))\b",
    re.IGNORECASE,
)
_CORPUS_REFERENCE_RE = re.compile(
    r"\b(knowledge\s*base|policy\s+documents?|documents?|all\s+polic(?:y|ies)|"
    r"indexed\s+(?:documents?|policies))\b",
    re.IGNORECASE,
)
_SPECIFIC_TOPIC_RE = re.compile(
    r"\b(annual|sick|maternity|paternity|parental|study|travel|expense|hotel|"
    r"laptop|equipment|gift|overtime|remote|hybrid|pension|salary)\b",
    re.IGNORECASE,
)

# Generic "leave" is only ambiguous when the user is asking about an entitlement
# amount. Questions about carry-over, requesting, notice, approval, or payout are
# specific enough to answer without asking for employment type / length of service.
_LEAVE_ENTITLEMENT_CUES = (
    "how much",
    "how many",
    "entitled",
    "entitlement",
    "entitlements",
    "allowance",
    "leave do i get",
    "leave am i entitled",
    "days of leave",
    "leave days do i get",
)
_LEAVE_CONTEXT_CUES = (
    "carry",
    "carried",
    "carryover",
    "rollover",
    "unused",
    "next year",
    "request",
    "requesting",
    "notice",
    "advance",
    "approve",
    "approval",
    "book",
    "booking",
    "expire",
    "deadline",
    "payout",
    "paid out",
    "leaving",
)

_REFERENCE_WORDS = frozenset(
    {
        "it", "its", "that", "this", "those", "these", "they", "them", "there",
        "same", "above", "previous", "aforementioned", "such", "former", "latter",
    }
)


@dataclass(frozen=True)
class QueryUnderstanding:
    """The deterministic interpretation of a (possibly context-resolved) question."""

    question: str
    retrieval_query: str
    focus_terms: tuple[str, ...]
    overview_requested: bool = False
    ambiguous_leave: bool = False
    clarification: str = ""
    prompt_note: str = ""
    typo_corrections: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _levenshtein(a: str, b: str) -> int:
    """Small edit-distance implementation (no external dependency)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if abs(len(a) - len(b)) > 2:
        return 3
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def _correct_typos(
    tokens: Sequence[str],
    vocabulary: Iterable[str],
) -> list[tuple[str, str]]:
    """Return conservative (typo, corpus_term) corrections for unknown tokens."""
    vocab = {term for term in vocabulary if len(term) >= 4 and term.isalpha()}
    corrections: list[tuple[str, str]] = []
    seen: set[str] = set()
    for token in tokens:
        if token in vocab or token in seen or len(token) < 4 or not token.isalpha():
            continue
        seen.add(token)
        max_distance = 1 if len(token) < 8 else 2
        candidates = [
            term
            for term in vocab
            if term[0] == token[0] and _levenshtein(token, term) <= max_distance
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda term: (_levenshtein(token, term), abs(len(term) - len(token)), term))
        best = candidates[0]
        best_distance = _levenshtein(token, best)
        # Only correct when the nearest candidate is unambiguous at the best distance.
        equally_close = [term for term in candidates if _levenshtein(token, term) == best_distance]
        if len(equally_close) == 1:
            corrections.append((token, best))
    return corrections


def _is_overview_request(question: str) -> bool:
    if not _OVERVIEW_VERB_RE.search(question):
        return False
    if not _CORPUS_REFERENCE_RE.search(question):
        return False
    # A request for one named policy is a normal question, not a corpus overview.
    if _SPECIFIC_TOPIC_RE.search(question) and not re.search(
        r"\b(knowledge\s*base|all\s+polic|indexed\s+(?:documents?|policies))\b",
        question,
        re.IGNORECASE,
    ):
        return False
    return True


def analyze_question(
    question: str,
    vocabulary: Iterable[str] | None = None,
) -> QueryUnderstanding:
    """Analyse a standalone question without changing its original text."""
    cleaned = " ".join(question.strip().split())
    base_tokens = tokenize_for_bm25(cleaned)
    focus_terms = extract_focus_terms(cleaned)
    corrections = _correct_typos(base_tokens, vocabulary or ())

    retrieval_query = cleaned
    if corrections:
        retrieval_query = cleaned + " " + " ".join(corrected for _, corrected in corrections)
        focus_terms = extract_focus_terms(retrieval_query)

    overview = _is_overview_request(cleaned)
    token_set = set(base_tokens)
    lowered = cleaned.lower()
    ambiguous_leave = (
        not overview
        and "leave" in token_set
        and not any(term in LEAVE_TYPES for term in token_set)
        and any(cue in lowered for cue in _LEAVE_ENTITLEMENT_CUES)
        and not any(cue in lowered for cue in _LEAVE_CONTEXT_CUES)
    )

    clarification = ""
    prompt_note = ""
    if ambiguous_leave:
        clarification = (
            "To identify your exact annual-leave entitlement, please tell me whether you work "
            "full-time or part-time and how long you have worked for the company."
        )
        prompt_note = (
            "The question says 'leave' without naming a leave type. Treat it as an annual-leave "
            "entitlement question, explain the available entitlement tiers, and ask the user for "
            "employment type and length of service. Do not present study, sick, or parental leave "
            "as if they were the same entitlement."
        )
    if overview:
        prompt_note = (
            "This is a knowledge-base overview request. List the indexed documents and their "
            "subjects from source metadata only; do not invent contents and do not imply the "
            "overview is exhaustive."
        )

    return QueryUnderstanding(
        question=cleaned,
        retrieval_query=retrieval_query,
        focus_terms=tuple(dict.fromkeys(focus_terms)),
        overview_requested=overview,
        ambiguous_leave=ambiguous_leave,
        clarification=clarification,
        prompt_note=prompt_note,
        typo_corrections=tuple(corrections),
    )


def is_contextual_short_question(question: str) -> bool:
    """Return True for short questions that likely rely on the previous turn."""
    tokens = tokenize_for_bm25(question)
    if not tokens:
        return False
    if any(token in _REFERENCE_WORDS for token in tokens):
        return True
    lowered = question.strip().lower()
    return lowered.startswith(
        (
            "what if",
            "what about",
            "how about",
            "and if",
            "if i",
            "does that",
            "is that",
            "what happens if",
            "can i still",
            "would i",
        )
    )

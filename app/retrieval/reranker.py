"""Answer-relevance reranker to separate topical overlap from direct evidence."""

from __future__ import annotations

import re

from app.indexing.bm25_index import tokenize_for_bm25
from app.models import RetrievedCandidate


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
        "do", "does", "for", "from", "get", "have", "how", "i", "if", "in",
        "into", "is", "it", "its", "many", "may", "me", "much", "must", "my",
        "of", "on", "or", "our", "per", "should", "so", "that", "the", "their",
        "them", "there", "these", "they", "this", "to", "us", "was", "we",
        "what", "when", "where", "which", "who", "will", "with", "would", "you",
        "your",
        # Generic question/verb noise that otherwise dilutes focus-term coverage.
        "happen", "occur", "please", "tell", "know", "want", "like", "say",
        "mean", "describe", "explain", "kind", "type", "thing", "about",
    }
)

_QUANTITY_CUES = ("how many", "how much", "limit", "maximum", "minimum", "amount", "cost", "rate")
_TIMING_CUES = ("how early", "when", "advance", "before", "prior", "notice", "deadline", "how long")
_PROCEDURE_CUES = ("how do", "how to", "apply", "request", "submit", "claim", "process")
_ELIGIBILITY_CUES = ("eligible", "eligibility", "qualify", "allowed", "permitted", "can i", "am i")

# Incident/problem wording marks a scenario question ("what if I lose my laptop?").
# The passage that actually answers it normally names the incident and gives a
# resolution step, whereas a passage that merely repeats the object noun does not.
# These are general English cue words, not document- or question-specific terms.
_INCIDENT_CUES = frozenset(
    {"lose", "steal", "damage", "break", "forget", "miss", "late", "exceed", "violate", "fail"}
)
_RESOLUTION_CUES = (
    "report", "contact", "notify", "inform", "escalate", "submit", "within",
    "must", "should", "will be", "it support", "hr", "manager",
)

# Modest boosts are used only when query understanding has identified a likely
# document/section. They must not outweigh direct evidence relevance.
_PREFERRED_DOC_BOOST = 0.18
_PREFERRED_HEADING_BOOST = 0.10


def extract_focus_terms(question: str) -> list[str]:
    """Return meaningful non-stopword canonical tokens from a question."""
    tokens = tokenize_for_bm25(question)
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


def _intent_alignment_score(question_lower: str, text_lower: str) -> float:
    """Measure whether a passage contains answer signals matching the question's intent."""
    bonus = 0.0
    if any(cue in question_lower for cue in _QUANTITY_CUES):
        if re.search(r"\b\d+(?:[.,]\d+)?\b", text_lower):
            bonus += 0.14
        if any(w in text_lower for w in ("maximum", "minimum", "up to", "limit", "per ", "days", "ngn")):
            bonus += 0.08

    if any(cue in question_lower for cue in _TIMING_CUES):
        if any(w in text_lower for w in ("before", "in advance", "prior", "at least", "within", "notice", "days")):
            bonus += 0.14

    if any(cue in question_lower for cue in _PROCEDURE_CUES):
        if any(w in text_lower for w in ("submit", "request", "portal", "form", "approve", "approval", "through", "via")):
            bonus += 0.14

    if any(cue in question_lower for cue in _ELIGIBILITY_CUES):
        if any(
            w in text_lower
            for w in (
                "eligible", "qualify", "after", "months", "probation", "only",
                "may", "allowed", "permitted", "not permitted", "prohibited",
                "expected to", "must", "up to", "maximum",
            )
        ):
            bonus += 0.12
    return min(bonus, 0.30)


def rerank_candidates(
    question: str,
    candidates: list[RetrievedCandidate],
    preferred_doc_ids: tuple[str, ...] = (),
    preferred_heading_terms: tuple[str, ...] = (),
) -> list[RetrievedCandidate]:
    """Score and sort candidates by answer relevance rather than topic overlap alone."""
    if not candidates:
        return []

    q_lower = question.lower()
    focus_terms = extract_focus_terms(question)
    incident_terms = frozenset(tokenize_for_bm25(question)) & _INCIDENT_CUES
    preferred_docs = set(preferred_doc_ids)
    preferred_headings = tuple(term.lower() for term in preferred_heading_terms)
    max_hybrid = max((c.hybrid_score for c in candidates), default=0.0) or 1.0

    reranked: list[RetrievedCandidate] = []
    for candidate in candidates:
        chunk_tokens = set(tokenize_for_bm25(candidate.chunk.text))
        heading_tokens = set(tokenize_for_bm25(candidate.chunk.heading_title))
        raw_lower = candidate.chunk.raw_text.lower()

        if focus_terms:
            matched_terms = [t for t in focus_terms if t in chunk_tokens]
            term_coverage = len(matched_terms) / len(focus_terms)
            heading_coverage = sum(1 for t in focus_terms if t in heading_tokens) / len(focus_terms)
        else:
            term_coverage = 0.0
            heading_coverage = 0.0

        norm_hybrid = candidate.hybrid_score / max_hybrid
        intent_bonus = _intent_alignment_score(q_lower, raw_lower)

        # Scenario questions need the passage that names the incident and explains
        # what to do about it, not just one that repeats the object noun.
        incident_bonus = 0.0
        if incident_terms and candidate.semantic_score >= 0.28:
            # A passage that is already semantically on-topic and also names the
            # incident is much more likely to answer the scenario than an unrelated
            # passage that merely contains the same verb.
            incident_hit = bool(incident_terms & (chunk_tokens | heading_tokens))
            if incident_hit:
                incident_bonus += 0.22
                if any(cue in raw_lower for cue in _RESOLUTION_CUES):
                    incident_bonus += 0.06

        # Blend retrieval fusion, semantic similarity, focus term coverage, and answer intent.
        score = (
            0.30 * candidate.semantic_score
            + 0.20 * candidate.bm25_score
            + 0.15 * norm_hybrid
            + 0.24 * term_coverage
            + 0.08 * heading_coverage
            + intent_bonus
            + incident_bonus
        )

        # Penalize candidates that share zero focus terms and have weak semantic match.
        if focus_terms and term_coverage == 0.0 and candidate.semantic_score < 0.45:
            score *= 0.35

        if candidate.chunk.doc_id in preferred_docs:
            score += _PREFERRED_DOC_BOOST
        if preferred_headings:
            heading_lower = candidate.chunk.heading_title.lower()
            if any(term in heading_lower for term in preferred_headings):
                score += _PREFERRED_HEADING_BOOST

        reranked.append(
            RetrievedCandidate(
                chunk=candidate.chunk,
                bm25_score=candidate.bm25_score,
                semantic_score=candidate.semantic_score,
                hybrid_score=candidate.hybrid_score,
                rerank_score=round(score, 6),
                matched_subqueries=candidate.matched_subqueries,
            )
        )

    reranked.sort(key=lambda item: item.rerank_score, reverse=True)
    return reranked

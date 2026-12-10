"""Programmatic citation verification against retrieved source passages."""

from __future__ import annotations

import re

from app.ingestion.kb_version import normalize_for_quote_check
from app.models import Citation, RetrievedCandidate


_SENTENCE_RE = re.compile(r"[^\n.!?]+[.!?]?")


def _find_canonical_substring(source_text: str, candidate_quote: str) -> str | None:
    """Verify quote against source_text and return the exact substring from the source."""
    quote = candidate_quote.strip()
    if not quote:
        return None

    # 1. Direct substring match.
    if quote in source_text:
        return quote

    norm_quote = normalize_for_quote_check(quote)
    if not norm_quote:
        return None

    # 2. Line-by-line normalized match to recover original Markdown formatting (**bold**, bullets).
    for line in source_text.splitlines():
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        norm_line = normalize_for_quote_check(cleaned_line)
        if norm_quote == norm_line or norm_quote in norm_line:
            # Prefer a single matching sentence inside the line if smaller than the whole line.
            for sent in _SENTENCE_RE.findall(cleaned_line):
                sent_stripped = sent.strip()
                if sent_stripped and norm_quote in normalize_for_quote_check(sent_stripped):
                    return sent_stripped
            return cleaned_line

    # 3. Full normalized passage match (handles multi-line quotes).
    if norm_quote in normalize_for_quote_check(source_text):
        return quote

    return None


def verify_citations(
    raw_citations: list[dict[str, str]],
    evidence_map: dict[str, RetrievedCandidate],
) -> list[Citation]:
    """Validate model-returned citation references against retrieved source text."""
    verified: list[Citation] = []
    seen: set[tuple[str, str, str]] = set()

    for item in raw_citations:
        evidence_id = str(item.get("evidence_id", "")).strip()
        quote = str(item.get("quote", "")).strip()
        candidate = evidence_map.get(evidence_id)
        if candidate is None:
            continue

        # Check the chunk text first, then fall back to its parent section text.
        matched = _find_canonical_substring(candidate.chunk.raw_text, quote)
        if matched is None:
            matched = _find_canonical_substring(candidate.chunk.parent_section_text, quote)
        if matched is None:
            continue

        key = (candidate.chunk.doc_id, candidate.chunk.section, matched)
        if key in seen:
            continue
        seen.add(key)
        verified.append(
            Citation(
                doc_id=candidate.chunk.doc_id,
                section=candidate.chunk.section,
                quote=matched,
            )
        )

    return verified

"""Programmatic citation verification against retrieved source passages."""

from __future__ import annotations

import re

from app.ingestion.kb_version import normalize_for_quote_check
from app.models import Citation, RetrievedCandidate


_SENTENCE_RE = re.compile(r"[^\n.!?]+[.!?]?")
_INLINE_MD_CHARS = frozenset("*#`>_~")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*+]\s+")


def _build_normalized_with_index_map(source_text: str) -> tuple[str, list[int]]:
    """Build normalized lowercase text plus exact character-offset mapping into source_text."""
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    last_was_space = True

    idx = 0
    length = len(source_text)
    at_line_start = True

    while idx < length:
        ch = source_text[idx]
        if at_line_start:
            bullet_match = _BULLET_PREFIX_RE.match(source_text[idx:])
            if bullet_match:
                idx += bullet_match.end()
                at_line_start = False
                if norm_chars and not last_was_space:
                    norm_chars.append(" ")
                    orig_indices.append(idx - 1)
                    last_was_space = True
                continue
            at_line_start = False

        if ch == "\n":
            at_line_start = True
            if norm_chars and not last_was_space:
                norm_chars.append(" ")
                orig_indices.append(idx)
                last_was_space = True
            idx += 1
            continue

        if ch in _INLINE_MD_CHARS:
            idx += 1
            continue

        if ch.isspace():
            if norm_chars and not last_was_space:
                norm_chars.append(" ")
                orig_indices.append(idx)
                last_was_space = True
            idx += 1
            continue

        norm_chars.append(ch.lower())
        orig_indices.append(idx)
        last_was_space = False
        idx += 1

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        orig_indices.pop()

    return "".join(norm_chars), orig_indices


def _expand_closing_markdown(source_text: str, start: int, end: int) -> int:
    """Include closing inline Markdown markers (e.g. **) when opened inside the slice."""
    snippet = source_text[start:end]
    for marker in ("**", "__", "`", "*", "_"):
        if snippet.count(marker) % 2 == 1 and source_text.startswith(marker, end):
            end += len(marker)
            snippet = source_text[start:end]
    return end


def _find_canonical_substring(source_text: str, candidate_quote: str) -> str | None:
    """Verify quote against source_text and return the exact substring from the source."""
    quote = candidate_quote.strip()
    if not quote:
        return None

    # 1. Direct verbatim substring match.
    if quote in source_text:
        return quote

    norm_quote = normalize_for_quote_check(quote)
    if not norm_quote:
        return None

    # 2. Single-line normalized match to recover a clean sentence/line when possible.
    for line in source_text.splitlines():
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        norm_line = normalize_for_quote_check(cleaned_line)
        if norm_quote == norm_line or norm_quote in norm_line:
            for sent in _SENTENCE_RE.findall(cleaned_line):
                sent_stripped = sent.strip()
                if sent_stripped and norm_quote in normalize_for_quote_check(sent_stripped):
                    return sent_stripped
            return cleaned_line

    # 3. Multiline / formatted offset-mapped match returning actual source_text slice.
    norm_source, orig_indices = _build_normalized_with_index_map(source_text)
    pos = norm_source.find(norm_quote)
    if pos == -1:
        return None

    end_pos = pos + len(norm_quote) - 1
    orig_start = orig_indices[pos]
    orig_end = _expand_closing_markdown(source_text, orig_start, orig_indices[end_pos] + 1)
    exact_slice = source_text[orig_start:orig_end].strip()
    return exact_slice if exact_slice and exact_slice in source_text else None


def verify_citations(
    raw_citations: list[dict[str, str]],
    evidence_map: dict[str, RetrievedCandidate],
) -> list[Citation]:
    """Strictly validate every submitted citation; reject the full list if any item fails."""
    if not raw_citations:
        return []

    verified: list[Citation] = []
    seen: set[tuple[str, str, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            return []
        evidence_id = str(item.get("evidence_id", "")).strip()
        quote = str(item.get("quote", "")).strip()
        candidate = evidence_map.get(evidence_id)
        if candidate is None or not quote:
            return []

        matched = _find_canonical_substring(candidate.chunk.raw_text, quote)
        if matched is None:
            matched = _find_canonical_substring(candidate.chunk.parent_section_text, quote)
        if matched is None:
            return []

        key = (candidate.chunk.doc_id, candidate.chunk.section, matched)
        if key not in seen:
            seen.add(key)
            verified.append(
                Citation(
                    doc_id=candidate.chunk.doc_id,
                    section=candidate.chunk.section,
                    quote=matched,
                )
            )

    return verified

"""Structure-aware Markdown chunking that preserves section boundaries and source text."""

from __future__ import annotations

import re

from app.models import DocumentRecord, DocumentSection, TextChunk


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_oversized_block(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long block along sentence or word boundaries with character overlap."""
    if len(text) <= chunk_size:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Fallback to word-level splitting when there is no sentence punctuation.
        words = text.split()
        pieces: list[str] = []
        current: list[str] = []
        current_len = 0
        for word in words:
            extra = len(word) + (1 if current else 0)
            if current and current_len + extra > chunk_size:
                pieces.append(" ".join(current))
                # Carry tail words to maintain overlap without splitting words.
                overlap_words: list[str] = []
                overlap_len = 0
                for prev_word in reversed(current):
                    if overlap_len + len(prev_word) + 1 > overlap:
                        break
                    overlap_words.insert(0, prev_word)
                    overlap_len += len(prev_word) + 1
                current = overlap_words + [word]
                current_len = sum(len(w) for w in current) + max(0, len(current) - 1)
            else:
                current.append(word)
                current_len += extra
        if current:
            pieces.append(" ".join(current))
        return pieces

    pieces = []
    current_sents: list[str] = []
    current_len = 0
    for sent in sentences:
        if len(sent) > chunk_size:
            if current_sents:
                pieces.append(" ".join(current_sents))
                current_sents = []
                current_len = 0
            pieces.extend(_split_oversized_block(sent, chunk_size, overlap))
            continue

        extra = len(sent) + (1 if current_sents else 0)
        if current_sents and current_len + extra > chunk_size:
            pieces.append(" ".join(current_sents))
            overlap_sents: list[str] = []
            overlap_len = 0
            for prev_sent in reversed(current_sents):
                if overlap_len + len(prev_sent) + 1 > overlap:
                    break
                overlap_sents.insert(0, prev_sent)
                overlap_len += len(prev_sent) + 1
            current_sents = overlap_sents + [sent]
            current_len = sum(len(s) for s in current_sents) + max(0, len(current_sents) - 1)
        else:
            current_sents.append(sent)
            current_len += extra

    if current_sents:
        pieces.append(" ".join(current_sents))
    return pieces


def _group_paragraphs(section: DocumentSection, chunk_size: int, overlap: int) -> list[str]:
    """Group paragraphs into chunks up to chunk_size while keeping list/table blocks intact."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section.content) if p.strip()]
    if not paragraphs:
        return []

    raw_chunks: list[str] = []
    buffer: list[str] = []
    buffer_len = 0

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                raw_chunks.append("\n\n".join(buffer))
                buffer = []
                buffer_len = 0
            raw_chunks.extend(_split_oversized_block(para, chunk_size, overlap))
            continue

        extra = len(para) + (2 if buffer else 0)
        if buffer and buffer_len + extra > chunk_size:
            raw_chunks.append("\n\n".join(buffer))
            # Retain the last short paragraph if it fits within the overlap budget.
            if overlap > 0 and len(buffer[-1]) <= overlap:
                buffer = [buffer[-1], para]
                buffer_len = len(buffer[0]) + 2 + len(para)
            else:
                buffer = [para]
                buffer_len = len(para)
        else:
            buffer.append(para)
            buffer_len += extra

    if buffer:
        raw_chunks.append("\n\n".join(buffer))
    return raw_chunks


def _locate_chunk_span(
    raw_text: str,
    raw_piece: str,
    sec_start: int,
    sec_end: int,
) -> tuple[int, int]:
    """Locate a chunk's character span strictly within its section boundaries."""
    found_at = raw_text.find(raw_piece, sec_start, sec_end)
    if found_at != -1:
        return found_at, found_at + len(raw_piece)

    # Whitespace-collapsed fallback when sentence splitting joined lines across a newline.
    section_slice = raw_text[sec_start:sec_end]
    words = [re.escape(w) for w in raw_piece.split()]
    if words:
        pattern = r"\s+".join(words)
        match = re.search(pattern, section_slice)
        if match:
            return sec_start + match.start(), sec_start + match.end()

    return sec_start, sec_end


def chunk_document(
    document: DocumentRecord,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Split a parsed Markdown document into contextualized chunks within section boundaries."""
    chunks: list[TextChunk] = []
    seen_texts: set[tuple[str, str]] = set()

    for section in document.sections:
        pieces = _group_paragraphs(section, chunk_size=chunk_size, overlap=chunk_overlap)
        for idx, raw_piece in enumerate(pieces):
            dedup_key = (section.section_number, raw_piece)
            if dedup_key in seen_texts:
                continue
            seen_texts.add(dedup_key)

            contextual_text = (
                f"Document: {document.title}\n"
                f"Section {section.section_number}: {section.heading_title}\n"
                f"{raw_piece}"
            )
            start_char, end_char = _locate_chunk_span(
                document.raw_text,
                raw_piece,
                section.start_char,
                section.end_char,
            )

            chunks.append(
                TextChunk(
                    chunk_id=f"{document.doc_id}__s{section.section_number}__c{idx}",
                    doc_id=document.doc_id,
                    section=section.section_number,
                    heading_title=section.heading_title,
                    text=contextual_text,
                    raw_text=raw_piece,
                    start_char=start_char,
                    end_char=end_char,
                    parent_section_text=section.content,
                )
            )
    return chunks


def chunk_documents(
    documents: list[DocumentRecord],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Chunk a collection of parsed Markdown documents."""
    all_chunks: list[TextChunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks

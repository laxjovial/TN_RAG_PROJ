"""Shared domain data structures used across the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


EvidenceStatus = Literal["sufficient", "partial", "conflicting", "insufficient"]


@dataclass(frozen=True)
class DocumentSection:
    """A top-level or nested section extracted from a Markdown document."""

    doc_id: str
    section_number: str
    heading_title: str
    full_heading: str
    content: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class DocumentRecord:
    """A loaded Markdown document and its parsed sections."""

    doc_id: str
    filename: str
    file_path: str
    content_hash: str
    raw_text: str
    title: str
    sections: tuple[DocumentSection, ...]


@dataclass(frozen=True)
class TextChunk:
    """A retrievable passage linked back to its source document and section."""

    chunk_id: str
    doc_id: str
    section: str
    heading_title: str
    text: str
    raw_text: str
    start_char: int
    end_char: int
    parent_section_text: str


@dataclass(frozen=True)
class IndexMetadata:
    """Metadata saved alongside vector and keyword indexes to detect staleness."""

    kb_version: str
    embedding_model: str
    embedding_dimension: int
    chunk_count: int
    doc_hashes: dict[str, str]
    created_at: str


@dataclass(frozen=True)
class RetrievedCandidate:
    """A chunk scored during keyword, semantic, hybrid, and reranking stages."""

    chunk: TextChunk
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float = 0.0
    matched_subqueries: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidencePackage:
    """Investigated evidence bundle passed to answer generation."""

    question: str
    subqueries: tuple[str, ...]
    candidates: tuple[RetrievedCandidate, ...]
    status: EvidenceStatus
    notes: str = ""


@dataclass(frozen=True)
class Citation:
    """Exact source citation matching the API contract."""

    doc_id: str
    section: str
    quote: str


@dataclass(frozen=True)
class AnswerResult:
    """Verified answer returned by the RAG pipeline or cache."""

    question: str
    answered: bool
    answer: str
    citations: tuple[Citation, ...] = field(default_factory=tuple)
    evidence_status: EvidenceStatus = "insufficient"
    kb_version: str = ""
    from_cache: bool = False
    # Backward-compatible extensions: the original question is always preserved,
    # while the context-resolved question and clarification are exposed separately.
    resolved_question: str = ""
    session_id: str | None = None
    clarification: str = ""

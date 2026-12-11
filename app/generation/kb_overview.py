"""Deterministic knowledge-base overview built from indexed source metadata."""

from __future__ import annotations

from app.models import AnswerResult, Citation, DocumentRecord


def _title_quote(document: DocumentRecord) -> str:
    """Return the exact title line from the source, or the parsed title as a fallback."""
    for line in document.raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and document.title.lower() in stripped.lower():
            return stripped
    return document.title


def _section_subjects(document: DocumentRecord, limit: int = 4) -> list[str]:
    subjects: list[str] = []
    for section in document.sections:
        title = section.heading_title.strip()
        if not title or title.lower() == document.title.lower():
            continue
        if title not in subjects:
            subjects.append(title)
        if len(subjects) >= limit:
            break
    return subjects


def build_kb_overview(
    documents: list[DocumentRecord],
    *,
    question: str,
    kb_version: str,
) -> AnswerResult:
    """Build a concise, source-derived overview of the indexed documents."""
    if not documents:
        raise ValueError("Cannot build an overview without documents.")

    lines = [
        f"The knowledge base contains {len(documents)} indexed document(s). "
        "This is a brief overview derived from document titles and section headings, "
        "not an exhaustive summary:",
    ]
    citations: list[Citation] = []
    for document in sorted(documents, key=lambda item: item.doc_id):
        subjects = _section_subjects(document)
        subject_text = f" Main sections: {', '.join(subjects)}." if subjects else ""
        lines.append(f"- {document.doc_id} — {document.title}.{subject_text}")
        first_section = document.sections[0].section_number if document.sections else "0"
        citations.append(
            Citation(
                doc_id=document.doc_id,
                section=first_section,
                quote=_title_quote(document),
            )
        )

    lines.append("Ask about a specific policy or section for a detailed, grounded answer.")
    return AnswerResult(
        question=question,
        answered=True,
        answer="\n".join(lines),
        citations=tuple(citations),
        evidence_status="sufficient",
        kb_version=kb_version,
        from_cache=False,
        resolved_question=question,
    )

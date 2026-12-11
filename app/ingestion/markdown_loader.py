"""Markdown loader that preserves document IDs, headings, and top-level section numbers."""

from __future__ import annotations

from pathlib import Path
import re

from app.errors import KnowledgeBaseError
from app.ingestion.kb_version import hash_text
from app.models import DocumentRecord, DocumentSection


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_NUMBERED_PREFIX_RE = re.compile(r"^[*_\s]*(\d+)(?:\.\d+)*[.):\-\s]+(.+?)[*_\s]*$")
_PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
_RUNNING_HEADER_MIN_REPEATS = 3


def _clean_heading_text(raw_heading: str) -> str:
    return re.sub(r"[*_`]+", "", raw_heading).strip()


def _collect_repeated_heading_texts(lines: list[str]) -> set[str]:
    """Find heading texts repeated often enough to be page headers/footers.

    Markdown converted from paginated PDFs frequently turns every page's running
    header into a heading. Treating each one as a new section destroys the real
    section hierarchy, so repeated unnumbered headings are ignored.
    """
    counts: dict[str, int] = {}
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading_match = _HEADING_RE.match(line.rstrip("\n"))
        if not heading_match:
            continue
        cleaned = _clean_heading_text(heading_match.group(2))
        counts[cleaned] = counts.get(cleaned, 0) + 1
    return {text for text, count in counts.items() if count >= _RUNNING_HEADER_MIN_REPEATS}


def _extract_top_level_section(heading_text: str) -> tuple[str | None, str]:
    """Extract top-level numeric section number and clean title from heading text."""
    cleaned = _clean_heading_text(heading_text)
    match = _NUMBERED_PREFIX_RE.match(cleaned)
    if match:
        return match.group(1), match.group(2).strip()
    return None, cleaned


def parse_markdown_document(doc_id: str, raw_text: str, file_path: str = "") -> DocumentRecord:
    """Parse a single Markdown document into top-level sections while preserving offsets."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    content_hash = hash_text(normalized)

    lines = normalized.splitlines(keepends=True)
    repeated_headings = _collect_repeated_heading_texts(lines)
    in_fence = False
    offset = 0
    doc_title = ""
    heading_level_for_sections: int | None = None

    # Locate top-level section boundaries while ignoring headings inside fenced code blocks.
    boundaries: list[tuple[int, int, str, str, str]] = []
    # Tuple fields: (start_char, body_start_char, section_number, heading_title, full_heading)

    for line in lines:
        line_len = len(line)
        stripped = line.strip()

        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            offset += line_len
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line.rstrip("\n"))
            if heading_match:
                hashes, raw_heading = heading_match.groups()
                level = len(hashes)
                sec_num, clean_title = _extract_top_level_section(raw_heading)

                if level == 1 and sec_num is None and not doc_title:
                    doc_title = clean_title
                    offset += line_len
                    continue

                # Page numbers and repeated running headers are conversion artefacts,
                # not document sections.
                if sec_num is None and _PAGE_NUMBER_RE.match(clean_title):
                    offset += line_len
                    continue
                if sec_num is None and clean_title in repeated_headings:
                    offset += line_len
                    continue

                if heading_level_for_sections is None:
                    if level >= 2 or sec_num is not None:
                        heading_level_for_sections = level

                is_top_level_section = False
                if heading_level_for_sections is not None and level == heading_level_for_sections:
                    is_top_level_section = True
                elif sec_num is not None and not re.match(r"^[*_\s]*\d+\.\d+", raw_heading):
                    # Handles numbered top-level headings (e.g. "4." or "**4. Title**") across heading levels.
                    is_top_level_section = True
                elif level == 1 and doc_title and heading_level_for_sections is None:
                    is_top_level_section = True

                if is_top_level_section:
                    resolved_num = sec_num if sec_num is not None else str(len(boundaries) + 1)
                    boundaries.append(
                        (
                            offset,
                            offset + line_len,
                            resolved_num,
                            clean_title or raw_heading.strip(),
                            line.rstrip("\n").strip(),
                        )
                    )

        offset += line_len

    if not doc_title:
        doc_title = doc_id.replace("_", " ").strip()

    sections: list[DocumentSection] = []
    if not boundaries:
        if normalized.strip():
            sections.append(
                DocumentSection(
                    doc_id=doc_id,
                    section_number="0",
                    heading_title=doc_title,
                    full_heading=doc_title,
                    content=normalized.strip(),
                    start_char=0,
                    end_char=len(normalized),
                )
            )
    else:
        preamble = normalized[: boundaries[0][0]].strip()
        # Only keep preamble as section "0" if it contains meaningful text beyond the title line.
        preamble_lines = [ln for ln in preamble.splitlines() if ln.strip() and not ln.strip().startswith("# ")]
        if preamble_lines:
            sections.append(
                DocumentSection(
                    doc_id=doc_id,
                    section_number="0",
                    heading_title=doc_title,
                    full_heading=doc_title,
                    content="\n".join(preamble_lines).strip(),
                    start_char=0,
                    end_char=boundaries[0][0],
                )
            )

        for idx, (sec_start, body_start, sec_num, sec_title, full_heading) in enumerate(boundaries):
            sec_end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(normalized)
            body = normalized[body_start:sec_end].strip()
            if not body:
                continue
            sections.append(
                DocumentSection(
                    doc_id=doc_id,
                    section_number=sec_num,
                    heading_title=sec_title,
                    full_heading=full_heading,
                    content=body,
                    start_char=sec_start,
                    end_char=sec_end,
                )
            )

    return DocumentRecord(
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        file_path=file_path,
        content_hash=content_hash,
        raw_text=normalized,
        title=doc_title,
        sections=tuple(sections),
    )


def load_markdown_directory(documents_dir: Path) -> list[DocumentRecord]:
    """Load and parse all non-empty Markdown files from a directory."""
    if not documents_dir.is_dir():
        raise KnowledgeBaseError(
            f"Documents directory not found: {documents_dir}",
            user_message="No policy documents are available yet. Please contact the administrator.",
        )

    records: list[DocumentRecord] = []
    try:
        candidates = sorted(documents_dir.glob("*.md"))
    except OSError as exc:
        raise KnowledgeBaseError(
            f"Failed scanning documents directory {documents_dir}: {exc}",
            user_message="Unable to access the policy documents directory. Please contact the administrator.",
        ) from exc

    for path in candidates:
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise KnowledgeBaseError(
                f"Failed reading Markdown file {path.name}: {exc}",
                user_message="One or more policy documents could not be read. Please contact the administrator.",
            ) from exc
        if not raw_text.strip():
            continue
        record = parse_markdown_document(doc_id=path.stem, raw_text=raw_text, file_path=str(path))
        if record.sections:
            records.append(record)

    if not records:
        raise KnowledgeBaseError(
            f"No non-empty Markdown documents found in {documents_dir}",
            user_message="No policy documents are available yet. Please contact the administrator.",
        )
    return records

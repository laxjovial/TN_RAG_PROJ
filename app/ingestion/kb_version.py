"""Knowledge-base fingerprinting and text normalization helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re


_MD_STRIP_RE = re.compile(r"[*#`>_~]+")
_WS_RE = re.compile(r"\s+")


def hash_text(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_kb_fingerprint(doc_hashes: dict[str, str], extra_salt: str = "") -> str:
    """Compute a deterministic version hash across all documents and optional config salt."""
    hasher = hashlib.sha256()
    for doc_id in sorted(doc_hashes):
        hasher.update(doc_id.encode("utf-8"))
        hasher.update(b":")
        hasher.update(doc_hashes[doc_id].encode("utf-8"))
        hasher.update(b"\n")
    if extra_salt:
        hasher.update(b"salt:")
        hasher.update(extra_salt.encode("utf-8"))
    return hasher.hexdigest()


def scan_markdown_hashes(documents_dir: Path) -> dict[str, str]:
    """Scan a directory for .md files and return {doc_id: sha256_hash}."""
    if not documents_dir.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(documents_dir.glob("*.md")):
        if not path.is_file() or path.name.startswith("."):
            continue
        raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").lstrip("\ufeff")
        if raw.strip():
            hashes[path.stem] = hash_text(raw)
    return hashes


def normalize_for_quote_check(text: str) -> str:
    """Normalize Markdown symbols and whitespace for exact quote verification."""
    cleaned = text.replace("\r\n", "\n")
    cleaned = re.sub(r"(?m)^\s*[-*+]\s+", " ", cleaned)
    cleaned = _MD_STRIP_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned)
    return cleaned.strip().lower()

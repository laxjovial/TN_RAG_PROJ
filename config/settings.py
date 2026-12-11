"""Application settings loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _load_dotenv_if_present(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ when python-dotenv is absent or present."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the RAG service."""

    project_root: Path
    host: str
    port: int
    gemini_api_key: str
    gemini_model: str
    gemini_timeout_seconds: int
    embedding_model: str
    documents_dir: Path
    index_dir: Path
    db_path: Path
    chunk_size_chars: int
    chunk_overlap_chars: int
    retrieval_top_k: int
    final_evidence_k: int
    min_rerank_score: float
    cache_max_entries: int
    cache_ttl_seconds: int
    gemini_max_retries: int = 2
    gemini_retry_base_delay_seconds: float = 0.5
    gemini_total_deadline_seconds: float = 40.0
    conversation_max_turns: int = 8
    conversation_max_sessions: int = 500


def load_settings(project_root: Path | None = None) -> Settings:
    """Load settings from environment variables and an optional .env file."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    _load_dotenv_if_present(root / ".env")

    def resolve_path(env_name: str, default_rel: str) -> Path:
        raw = os.getenv(env_name, default_rel).strip() or default_rel
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()

    chunk_size = _get_int("CHUNK_SIZE_CHARS", 700)
    chunk_overlap = _get_int("CHUNK_OVERLAP_CHARS", 120)
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE_CHARS must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP_CHARS must be >= 0 and smaller than CHUNK_SIZE_CHARS.")

    max_retries = _get_int("GEMINI_MAX_RETRIES", 2)
    retry_delay = _get_float("GEMINI_RETRY_BASE_DELAY_SECONDS", 0.5)
    gemini_timeout = _get_int("GEMINI_TIMEOUT_SECONDS", 30)
    total_deadline = _get_float("GEMINI_TOTAL_DEADLINE_SECONDS", 40.0)
    conversation_max_turns = _get_int("CONVERSATION_MAX_TURNS", 8)
    conversation_max_sessions = _get_int("CONVERSATION_MAX_SESSIONS", 500)
    if max_retries < 0:
        raise ValueError("GEMINI_MAX_RETRIES must be zero or greater.")
    if retry_delay < 0:
        raise ValueError("GEMINI_RETRY_BASE_DELAY_SECONDS must be zero or greater.")
    if gemini_timeout <= 0:
        raise ValueError("GEMINI_TIMEOUT_SECONDS must be positive.")
    if total_deadline <= 0 or total_deadline >= 60:
        raise ValueError(
            "GEMINI_TOTAL_DEADLINE_SECONDS must be greater than 0 and under 60 "
            "seconds so that a request cannot exceed the API contract limit."
        )
    if gemini_timeout > total_deadline:
        raise ValueError("GEMINI_TIMEOUT_SECONDS must not exceed GEMINI_TOTAL_DEADLINE_SECONDS.")
    if conversation_max_turns < 1:
        raise ValueError("CONVERSATION_MAX_TURNS must be at least 1.")
    if conversation_max_sessions < 1:
        raise ValueError("CONVERSATION_MAX_SESSIONS must be at least 1.")

    return Settings(
        project_root=root,
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_get_int("PORT", 8000),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        gemini_timeout_seconds=gemini_timeout,
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
        documents_dir=resolve_path("DOCUMENTS_DIR", "policies"),
        index_dir=resolve_path("INDEX_DIR", "data/index"),
        db_path=resolve_path("DB_PATH", "data/rag_store.db"),
        chunk_size_chars=chunk_size,
        chunk_overlap_chars=chunk_overlap,
        retrieval_top_k=_get_int("RETRIEVAL_TOP_K", 8),
        final_evidence_k=_get_int("FINAL_EVIDENCE_K", 5),
        min_rerank_score=_get_float("MIN_RERANK_SCORE", 0.15),
        cache_max_entries=_get_int("CACHE_MAX_ENTRIES", 500),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", 604800),
        gemini_max_retries=max_retries,
        gemini_retry_base_delay_seconds=retry_delay,
        gemini_total_deadline_seconds=total_deadline,
        conversation_max_turns=conversation_max_turns,
        conversation_max_sessions=conversation_max_sessions,
    )

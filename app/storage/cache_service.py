"""Persistent exact-question cache, FAQ store, KB invalidation, and feedback recording."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import threading
import time

from app.models import AnswerResult, Citation
from app.storage.database import get_connection


def normalize_question(question: str) -> str:
    """Normalize whitespace and casing for exact-question cache lookup."""
    return " ".join(question.strip().lower().split())


class CacheAndFeedbackStore:
    """Manages exact caching, KB-version invalidation, FAQ status, and user feedback."""

    def __init__(
        self,
        db_path: Path,
        max_entries: int = 500,
        ttl_seconds: int = 604800,
    ) -> None:
        self.db_path = db_path
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._conn = get_connection(db_path)
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def invalidate_for_kb_change(self, current_kb_version: str, current_embedding_model: str) -> int:
        """Mark cached entries from any older KB version or embedding model as stale."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE cache_entries
                SET is_stale = 1
                WHERE is_stale = 0
                  AND (kb_version != ? OR embedding_model != ?)
                """,
                (current_kb_version, current_embedding_model),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def lookup(
        self,
        question: str,
        kb_version: str,
        embedding_model: str,
        now_ts: int | None = None,
    ) -> AnswerResult | None:
        """Return a verified, non-stale cached answer matching the current KB and model."""
        with self._lock:
            return self._lookup_locked(question, kb_version, embedding_model, now_ts)

    def _lookup_locked(
        self,
        question: str,
        kb_version: str,
        embedding_model: str,
        now_ts: int | None = None,
    ) -> AnswerResult | None:
        norm_q = normalize_question(question)
        now = int(time.time()) if now_ts is None else now_ts
        min_created = now - self.ttl_seconds

        row = self._conn.execute(
            """
            SELECT id, answered, answer, citations_json, evidence_status, kb_version
            FROM cache_entries
            WHERE normalized_question = ?
              AND kb_version = ?
              AND embedding_model = ?
              AND is_stale = 0
              AND verified_faq = 1
              AND created_at >= ?
            LIMIT 1
            """,
            (norm_q, kb_version, embedding_model, min_created),
        ).fetchone()

        if row is None:
            return None

        self._conn.execute(
            "UPDATE cache_entries SET hit_count = hit_count + 1, last_accessed_at = ? WHERE id = ?",
            (now, row["id"]),
        )
        self._conn.commit()

        raw_citations = json.loads(row["citations_json"])
        citations = tuple(Citation(**item) for item in raw_citations)
        return AnswerResult(
            question=question,  # Preserve exact incoming question string per API contract.
            answered=bool(row["answered"]),
            answer=row["answer"],
            citations=citations,
            evidence_status=row["evidence_status"],
            kb_version=row["kb_version"],
            from_cache=True,
        )

    def store_verified_answer(
        self,
        result: AnswerResult,
        embedding_model: str,
        now_ts: int | None = None,
    ) -> bool:
        """Persist only verified, sufficient, citation-backed answers as reusable FAQ cache."""
        if not result.answered or result.evidence_status != "sufficient" or not result.citations:
            return False

        with self._lock:
            now = int(time.time()) if now_ts is None else now_ts
            norm_q = normalize_question(result.question)
            citations_json = json.dumps([asdict(c) for c in result.citations])

            self._conn.execute(
                """
                INSERT INTO cache_entries (
                    normalized_question, original_question, kb_version, embedding_model,
                    answered, answer, citations_json, evidence_status,
                    verified_faq, is_stale, hit_count, created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0, ?, ?)
                ON CONFLICT(normalized_question, kb_version, embedding_model)
                DO UPDATE SET
                    original_question = excluded.original_question,
                    answered = excluded.answered,
                    answer = excluded.answer,
                    citations_json = excluded.citations_json,
                    evidence_status = excluded.evidence_status,
                    verified_faq = 1,
                    is_stale = 0,
                    created_at = excluded.created_at,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    norm_q,
                    result.question,
                    result.kb_version,
                    embedding_model,
                    1 if result.answered else 0,
                    result.answer,
                    citations_json,
                    result.evidence_status,
                    now,
                    now,
                ),
            )
            self._enforce_size_limit()
            self._conn.commit()
            return True

    def _enforce_size_limit(self) -> None:
        if self.max_entries <= 0:
            return
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM cache_entries").fetchone()
        total = int(row["cnt"]) if row else 0
        excess = total - self.max_entries
        if excess > 0:
            self._conn.execute(
                """
                DELETE FROM cache_entries
                WHERE id IN (
                    SELECT id FROM cache_entries
                    ORDER BY last_accessed_at ASC, id ASC
                    LIMIT ?
                )
                """,
                (excess,),
            )

    def record_feedback(
        self,
        question: str,
        answer: str,
        citations: list[dict[str, str]],
        kb_version: str,
        evidence_status: str,
        rating: int,
        relevance: str,
        issue_type: str = "",
        notes: str = "",
        now_ts: int | None = None,
    ) -> int:
        """Record user feedback separately from verified FAQ eligibility."""
        if not 1 <= rating <= 5:
            raise ValueError("rating must be between 1 and 5.")
        if relevance not in {"yes", "partially", "no"}:
            raise ValueError("relevance must be 'yes', 'partially', or 'no'.")

        now = int(time.time()) if now_ts is None else now_ts
        norm_q = normalize_question(question)
        cur = self._conn.execute(
            """
            INSERT INTO feedback (
                normalized_question, question, answer, citations_json,
                kb_version, evidence_status, rating, relevance, issue_type, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                norm_q,
                question,
                answer,
                json.dumps(citations),
                kb_version,
                evidence_status,
                rating,
                relevance,
                issue_type.strip(),
                notes.strip(),
                now,
            ),
        )

        # Poor ratings flag matching cache entries as stale for re-investigation,
        # while positive ratings alone never auto-promote unverified answers to FAQ.
        if rating <= 2 or relevance == "no":
            self._conn.execute(
                """
                UPDATE cache_entries
                SET is_stale = 1
                WHERE normalized_question = ? AND kb_version = ?
                """,
                (norm_q, kb_version),
            )

        self._conn.commit()
        return int(cur.lastrowid)

    def list_faq_entries(self, kb_version: str | None = None) -> list[dict]:
        """Return verified, non-stale FAQ entries for inspection."""
        if kb_version:
            rows = self._conn.execute(
                """
                SELECT original_question, answer, citations_json, kb_version, hit_count
                FROM cache_entries
                WHERE verified_faq = 1 AND is_stale = 0 AND kb_version = ?
                ORDER BY hit_count DESC, id DESC
                """,
                (kb_version,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT original_question, answer, citations_json, kb_version, hit_count
                FROM cache_entries
                WHERE verified_faq = 1 AND is_stale = 0
                ORDER BY hit_count DESC, id DESC
                """
            ).fetchall()

        return [
            {
                "question": r["original_question"],
                "answer": r["answer"],
                "citations": json.loads(r["citations_json"]),
                "kb_version": r["kb_version"],
                "hit_count": r["hit_count"],
            }
            for r in rows
        ]

"""Tests for SQLite cache, KB invalidation, FAQ rules, and feedback isolation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.models import AnswerResult, Citation
from app.storage.cache_service import CacheAndFeedbackStore


class StorageTests(unittest.TestCase):
    def test_cache_hit_and_kb_version_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CacheAndFeedbackStore(Path(tmpdir) / "rag.db", max_entries=10, ttl_seconds=3600)
            try:
                ans = AnswerResult(
                    question="How much paternity leave do I get?",
                    answered=True,
                    answer="Eligible employees receive 5 days of paid paternity leave.",
                    citations=(Citation("01_leave", "3", "5 days of paid paternity leave."),),
                    evidence_status="sufficient",
                    kb_version="kb_v1",
                )
                self.assertTrue(store.store_verified_answer(ans, embedding_model="all-MiniLM-L6-v2", now_ts=1000))

                hit = store.lookup("  how much paternity leave do i get? ", "kb_v1", "all-MiniLM-L6-v2", now_ts=1010)
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertTrue(hit.from_cache)
                # Must preserve caller's exact question string.
                self.assertEqual(hit.question, "  how much paternity leave do i get? ")

                # Changing KB version invalidates old cache entries.
                stale_count = store.invalidate_for_kb_change("kb_v2", "all-MiniLM-L6-v2")
                self.assertEqual(stale_count, 1)
                self.assertIsNone(store.lookup("How much paternity leave do I get?", "kb_v2", "all-MiniLM-L6-v2", now_ts=1020))
                self.assertIsNone(store.lookup("How much paternity leave do I get?", "kb_v1", "all-MiniLM-L6-v2", now_ts=1020))
            finally:
                store.close()

    def test_uncertain_and_unanswered_not_cached_and_positive_feedback_does_not_promote(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CacheAndFeedbackStore(Path(tmpdir) / "rag.db")
            try:
                partial = AnswerResult(
                    question="Am I eligible?",
                    answered=True,
                    answer="You need 12 months service, but exceptions are unclear.",
                    citations=(Citation("01_leave", "2", "12 months service"),),
                    evidence_status="partial",
                    kb_version="kb_v1",
                )
                self.assertFalse(store.store_verified_answer(partial, embedding_model="m1"))

                # Positive feedback must NOT promote an uncached/partial answer into verified FAQ.
                fb_id = store.record_feedback(
                    question="Am I eligible?",
                    answer=partial.answer,
                    citations=[{"doc_id": "01_leave", "section": "2", "quote": "12 months service"}],
                    kb_version="kb_v1",
                    evidence_status="partial",
                    rating=5,
                    relevance="yes",
                )
                self.assertGreater(fb_id, 0)
                self.assertEqual(store.list_faq_entries(), [])
            finally:
                store.close()

    def test_negative_feedback_marks_cached_entry_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CacheAndFeedbackStore(Path(tmpdir) / "rag.db")
            try:
                ans = AnswerResult(
                    question="What is the hotel limit?",
                    answered=True,
                    answer="NGN 80,000 per night.",
                    citations=(Citation("04_travel", "4", "NGN 80,000 per night."),),
                    evidence_status="sufficient",
                    kb_version="kb_v1",
                )
                store.store_verified_answer(ans, embedding_model="m1", now_ts=1000)
                store.record_feedback(
                    question="What is the hotel limit?",
                    answer=ans.answer,
                    citations=[],
                    kb_version="kb_v1",
                    evidence_status="sufficient",
                    rating=1,
                    relevance="no",
                    issue_type="incorrect",
                )
                self.assertIsNone(store.lookup("What is the hotel limit?", "kb_v1", "m1", now_ts=1005))
            finally:
                store.close()

    def test_updating_existing_cache_entry_refreshes_ttl_created_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CacheAndFeedbackStore(Path(tmpdir) / "rag.db", max_entries=10, ttl_seconds=100)
            try:
                ans = AnswerResult(
                    question="What is the hotel limit?",
                    answered=True,
                    answer="NGN 80,000 per night.",
                    citations=(Citation("04_travel", "4", "NGN 80,000 per night."),),
                    evidence_status="sufficient",
                    kb_version="kb_v1",
                )
                store.store_verified_answer(ans, embedding_model="m1", now_ts=1000)
                # Re-store the same entry later at t=1080; TTL must extend to 1180.
                store.store_verified_answer(ans, embedding_model="m1", now_ts=1080)
                hit = store.lookup("What is the hotel limit?", "kb_v1", "m1", now_ts=1150)
                self.assertIsNotNone(hit)
                expired = store.lookup("What is the hotel limit?", "kb_v1", "m1", now_ts=1200)
                self.assertIsNone(expired)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()

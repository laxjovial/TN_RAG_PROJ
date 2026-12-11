"""Tests for bounded conversation context resolution."""

from __future__ import annotations

import unittest

from app.conversation import ConversationStore


class ConversationTests(unittest.TestCase):
    def test_stateless_request_never_uses_history(self) -> None:
        store = ConversationStore()
        store.record_turn(
            "session-1",
            original_question="What happens if I lose my laptop?",
            resolved_question="What happens if I lose my laptop?",
            answer="Report it to IT.",
            answered=True,
        )
        resolution = store.resolve("What if it was stolen?", None)
        self.assertFalse(resolution.used_context)
        self.assertEqual(resolution.resolved_question, "What if it was stolen?")

    def test_follow_up_resolves_against_previous_subject(self) -> None:
        store = ConversationStore()
        store.record_turn(
            "session-1",
            original_question="What happens if I lose my company laptop?",
            resolved_question="What happens if I lose my company laptop?",
            answer="Report a lost device to IT Support within 24 hours.",
            answered=True,
        )
        resolution = store.resolve("What if it was stolen?", "session-1")

        self.assertTrue(resolution.used_context)
        self.assertEqual(resolution.original_question, "What if it was stolen?")
        self.assertIn("laptop", resolution.resolved_question)
        self.assertIn("lose", resolution.resolved_question)

    def test_explicit_topic_is_not_merged_with_previous_subject(self) -> None:
        store = ConversationStore()
        store.record_turn(
            "session-1",
            original_question="What happens if I lose my laptop?",
            resolved_question="What happens if I lose my laptop?",
            answer="Report it to IT.",
            answered=True,
        )
        resolution = store.resolve("How much annual leave do I get?", "session-1")

        self.assertFalse(resolution.used_context)
        self.assertEqual(resolution.resolved_question, "How much annual leave do I get?")

    def test_unresolvable_reference_requests_clarification(self) -> None:
        store = ConversationStore()
        resolution = store.resolve("What about that?", "brand-new-session")
        self.assertTrue(resolution.needs_clarification)
        self.assertTrue(resolution.clarification)

    def test_sessions_are_isolated(self) -> None:
        store = ConversationStore()
        store.record_turn(
            "session-a",
            original_question="What happens if I lose my laptop?",
            resolved_question="What happens if I lose my laptop?",
            answer="Report it to IT.",
            answered=True,
        )
        resolution = store.resolve("What if it was stolen?", "session-b")
        self.assertTrue(resolution.needs_clarification)
        self.assertNotIn("laptop", resolution.resolved_question)

    def test_history_is_bounded_per_session(self) -> None:
        store = ConversationStore(max_turns=2)
        for idx in range(3):
            store.record_turn(
                "session-1",
                original_question=f"Question {idx}",
                resolved_question=f"Question {idx}",
                answer="Answer",
                answered=True,
            )
        self.assertEqual(len(store.history("session-1")), 2)

    def test_session_count_is_bounded(self) -> None:
        store = ConversationStore(max_sessions=2)
        for idx in range(3):
            store.record_turn(
                f"session-{idx}",
                original_question="Question",
                resolved_question="Question",
                answer="Answer",
                answered=True,
            )
        self.assertIsNone(store.get_session("session-0"))
        self.assertIsNotNone(store.get_session("session-2"))


if __name__ == "__main__":
    unittest.main()

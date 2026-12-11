"""Tests for deterministic query understanding and lexical normalisation."""

from __future__ import annotations

import unittest

from app.indexing.bm25_index import canonicalize_token, tokenize_for_bm25
from app.query_understanding import analyze_question, is_contextual_short_question


class LexicalNormalisationTests(unittest.TestCase):
    def test_irregular_incident_forms_share_one_matching_token(self) -> None:
        # Different phrasings of the same incident must retrieve the same passages.
        self.assertEqual(canonicalize_token("lose"), canonicalize_token("lost"))
        self.assertEqual(canonicalize_token("lose"), canonicalize_token("loss"))
        self.assertEqual(canonicalize_token("lose"), canonicalize_token("loses"))
        self.assertEqual(canonicalize_token("steal"), canonicalize_token("stolen"))
        self.assertEqual(canonicalize_token("steal"), canonicalize_token("theft"))

    def test_laptop_phrasings_produce_the_same_incident_token(self) -> None:
        for question in (
            "What happens if I lose my company laptop?",
            "I lost my work laptop. What should I do?",
            "What is the process for laptop loss?",
        ):
            tokens = tokenize_for_bm25(question)
            self.assertIn("lose", tokens, question)

    def test_regular_inflections_are_normalised_without_stemming_numbers(self) -> None:
        self.assertEqual(canonicalize_token("days"), "day")
        self.assertEqual(canonicalize_token("requests"), "request")
        self.assertEqual(canonicalize_token("300000"), "300000")
        self.assertEqual(canonicalize_token("2.5"), "2.5")


class QueryUnderstandingTests(unittest.TestCase):
    def test_generic_leave_is_flagged_ambiguous_with_clarification(self) -> None:
        understanding = analyze_question("How much leave do I get?")
        self.assertTrue(understanding.ambiguous_leave)
        self.assertTrue(understanding.clarification)
        # The user's wording must never be rewritten in the preserved question.
        self.assertEqual(understanding.question, "How much leave do I get?")

    def test_named_leave_type_is_not_flagged_ambiguous(self) -> None:
        understanding = analyze_question("How many days of annual leave do I get?")
        self.assertFalse(understanding.ambiguous_leave)
        self.assertEqual(understanding.clarification, "")

    def test_specific_leave_workflow_question_is_not_flagged_ambiguous(self) -> None:
        for question in (
            "How many unused leave days can I carry over into next year, and when do I have to use them?",
            "How do I request leave?",
            "When is the deadline to book leave?",
        ):
            understanding = analyze_question(question)
            self.assertFalse(understanding.ambiguous_leave, question)
            self.assertEqual(understanding.clarification, "", question)

    def test_generic_entitlement_wording_is_flagged_ambiguous(self) -> None:
        understanding = analyze_question("How many days of leave do I get?")
        self.assertTrue(understanding.ambiguous_leave)
        self.assertTrue(understanding.clarification)

    def test_overview_request_is_detected_for_corpus_wording(self) -> None:
        for question in (
            "Outline the policies in the knowledge base.",
            "List all policies.",
            "Which policies are in the knowledge base?",
        ):
            self.assertTrue(analyze_question(question).overview_requested, question)

    def test_single_policy_question_is_not_treated_as_overview(self) -> None:
        understanding = analyze_question("Outline the annual leave policy.")
        self.assertFalse(understanding.overview_requested)

    def test_typo_is_conservatively_corrected_against_corpus_vocabulary(self) -> None:
        understanding = analyze_question(
            "What about my lapto?",
            vocabulary={"laptop", "leave", "laptop", "policy"},
        )
        self.assertIn(("lapto", "laptop"), understanding.typo_corrections)
        self.assertIn("laptop", understanding.retrieval_query)
        self.assertEqual(understanding.question, "What about my lapto?")

    def test_unknown_word_is_not_corrected(self) -> None:
        understanding = analyze_question("blorptastic", vocabulary={"laptop", "leave"})
        self.assertEqual(understanding.typo_corrections, ())

    def test_short_contextual_question_detection(self) -> None:
        self.assertTrue(is_contextual_short_question("What if it was stolen?"))
        self.assertTrue(is_contextual_short_question("What about that?"))
        self.assertFalse(is_contextual_short_question("How many days of annual leave do I get?"))


if __name__ == "__main__":
    unittest.main()

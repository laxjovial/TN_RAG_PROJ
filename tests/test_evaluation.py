"""Tests for scripts/evaluate.py CSV formatting, review workflow, and all allowed outcomes."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate import (
    ALLOWED_OUTCOMES,
    collect_evaluation_responses,
    finalize_results_csv,
    format_citations_column,
)


class EvaluationScriptTests(unittest.TestCase):
    def test_format_citations_column_deduplicates_preserving_order(self) -> None:
        formatted = format_citations_column(
            [
                {"doc_id": "04_business_travel_policy", "section": "4", "quote": "a"},
                {"doc_id": "04_business_travel_policy", "section": "4", "quote": "b"},
                {"doc_id": "05_expense_reimbursement_policy", "section": "3", "quote": "c"},
            ]
        )
        self.assertEqual(
            formatted,
            "04_business_travel_policy#4;05_expense_reimbursement_policy#3",
        )

    def test_collect_does_not_auto_label_correct_or_emit_pending_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_csv = root / "test_questions.csv"
            review_csv = root / "evaluation_review.csv"
            in_csv.write_text(
                "id,question\n"
                "1,How much hotel limit?\n"
                "2,Can I bring my dog?\n",
                encoding="utf-8",
            )

            def fake_ask(q: str) -> dict:
                if "hotel" in q:
                    return {
                        "question": q,
                        "answered": True,
                        "answer": "NGN 80,000 per night.",
                        "citations": [{"doc_id": "04_business_travel_policy", "section": "4", "quote": "..."}],
                    }
                return {
                    "question": q,
                    "answered": False,
                    "answer": "The policy documents do not contain information about this.",
                    "citations": [],
                }

            rows = collect_evaluation_responses(in_csv, review_csv, ask_fn=fake_ask)
            self.assertEqual(len(rows), 2)

            with review_csv.open("r", encoding="utf-8", newline="") as f:
                saved = list(csv.DictReader(f))

            for row in saved:
                self.assertNotEqual(row["outcome"], "pending_review")
                self.assertNotEqual(row["outcome"], "correct")
            self.assertEqual(saved[0]["outcome"], "")
            self.assertEqual(saved[1]["outcome"], "")

    def test_finalize_supports_all_six_allowed_outcomes_and_rejects_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            review_csv = root / "review.csv"
            results_csv = root / "results.csv"

            rows = [
                {"id": "1", "question": "Q1", "answered": "true", "answer": "A1", "citations": "d1#1", "outcome": "", "notes": ""},
                {"id": "2", "question": "Q2", "answered": "true", "answer": "A2", "citations": "d1#2", "outcome": "", "notes": ""},
                {"id": "3", "question": "Q3", "answered": "true", "answer": "A3", "citations": "d1#3", "outcome": "", "notes": ""},
                {"id": "4", "question": "Q4", "answered": "false", "answer": "Refused", "citations": "", "outcome": "", "notes": ""},
                {"id": "5", "question": "Q5", "answered": "false", "answer": "Refused", "citations": "", "outcome": "", "notes": ""},
                {"id": "6", "question": "Q6", "answered": "true", "answer": "A6", "citations": "d2#1", "outcome": "", "notes": ""},
            ]
            with review_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"],
                )
                writer.writeheader()
                writer.writerows(rows)

            judgements = {
                "1": {"outcome": "correct", "notes": ""},
                "2": {"outcome": "partially_correct", "notes": "Missed eligibility rule"},
                "3": {"outcome": "incorrect", "notes": "Wrong amount"},
                "4": {"outcome": "correct_refusal", "notes": ""},
                "5": {"outcome": "wrong_refusal", "notes": "Answer was in section 5"},
                "6": {"outcome": "missed_refusal", "notes": "Answered from unrelated section"},
            }
            summary = finalize_results_csv(review_csv, results_csv, judgements=judgements)
            self.assertEqual(summary["correct"], 1)
            self.assertEqual(summary["correct_refusal"], 1)
            self.assertEqual(summary["failures"], 4)
            self.assertEqual(summary["total"], 6)

            with results_csv.open("r", encoding="utf-8", newline="") as f:
                final_rows = list(csv.DictReader(f))
            self.assertEqual([r["outcome"] for r in final_rows], list(ALLOWED_OUTCOMES))

            # pending_review or missing notes on failures must be rejected.
            with self.assertRaises(ValueError):
                finalize_results_csv(
                    review_csv,
                    results_csv,
                    judgements={**judgements, "1": {"outcome": "pending_review", "notes": ""}},
                )
            with self.assertRaises(ValueError):
                finalize_results_csv(
                    review_csv,
                    results_csv,
                    judgements={**judgements, "2": {"outcome": "partially_correct", "notes": ""}},
                )


if __name__ == "__main__":
    unittest.main()

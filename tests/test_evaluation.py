"""Tests for scripts/evaluate.py CSV formatting and outcome classification."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate import evaluate_csv, format_citations_column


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

    def test_evaluate_csv_writes_contract_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_csv = root / "test_questions.csv"
            out_csv = root / "results.csv"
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

            rows = evaluate_csv(in_csv, out_csv, ask_fn=fake_ask)
            self.assertEqual(len(rows), 2)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                saved = list(csv.DictReader(f))

            self.assertEqual(saved[0]["id"], "1")
            self.assertEqual(saved[0]["answered"], "true")
            self.assertEqual(saved[0]["citations"], "04_business_travel_policy#4")
            self.assertEqual(saved[1]["answered"], "false")
            self.assertEqual(saved[1]["citations"], "")
            self.assertEqual(saved[1]["outcome"], "correct_refusal")


if __name__ == "__main__":
    unittest.main()

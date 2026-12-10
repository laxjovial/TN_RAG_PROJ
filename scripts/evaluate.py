"""Evaluate the RAG service on test_questions.csv and write results.csv."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


RESULT_COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def format_citations_column(citations: list[dict[str, str]]) -> str:
    """Format citations as semicolon-separated doc_id#section values."""
    refs: list[str] = []
    for item in citations:
        doc_id = str(item.get("doc_id", "")).strip()
        section = str(item.get("section", "")).strip()
        if doc_id and section:
            ref = f"{doc_id}#{section}"
            if ref not in refs:
                refs.append(ref)
    return ";".join(refs)


def call_ask_http(base_url: str, question: str, timeout: float = 60.0) -> dict:
    """Send a POST /ask request using standard-library urllib."""
    url = f"{base_url.rstrip('/')}/ask"
    body = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc


def suggest_outcome(answered: bool, expected_answerable: str | None) -> tuple[str, str]:
    """Derive preliminary outcome when expected_answerable metadata is provided."""
    if expected_answerable is None or expected_answerable.strip() == "":
        return ("correct_refusal" if not answered else "pending_review"), (
            "" if not answered else "Verify answer accuracy and citation support against policies."
        )

    truth = expected_answerable.strip().lower() in {"true", "1", "yes"}
    if not truth and not answered:
        return "correct_refusal", ""
    if not truth and answered:
        return "missed_refusal", "System answered a question marked as unanswerable."
    if truth and not answered:
        return "wrong_refusal", "System refused a question marked as answerable."
    return "pending_review", "Verify answer completeness and citations against policies."


def evaluate_csv(
    input_csv: Path,
    output_csv: Path,
    ask_fn,
) -> list[dict[str, str]]:
    """Run all questions from input_csv through ask_fn and write results.csv."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Test questions file not found: {input_csv}")

    rows_out: list[dict[str, str]] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            qid = str(row.get("id", idx)).strip()
            question = str(row.get("question", "")).strip()
            expected_answerable = row.get("answerable") or row.get("expected_answerable")

            response = ask_fn(question)
            answered = bool(response.get("answered", False))
            answer = str(response.get("answer", ""))
            citations_str = format_citations_column(response.get("citations", []))
            outcome, notes = suggest_outcome(answered, expected_answerable)

            rows_out.append(
                {
                    "id": qid,
                    "question": question,
                    "answered": "true" if answered else "false",
                    "answer": answer,
                    "citations": citations_str,
                    "outcome": outcome,
                    "notes": notes,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)

    return rows_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG service on test_questions.csv")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "test_questions.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results.csv")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    rows = evaluate_csv(
        input_csv=args.input,
        output_csv=args.output,
        ask_fn=lambda q: call_ask_http(args.base_url, q),
    )

    answered_count = sum(1 for r in rows if r["answered"] == "true")
    refused_count = len(rows) - answered_count
    print(f"Evaluated {len(rows)} questions -> {args.output} (answered={answered_count}, refused={refused_count})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

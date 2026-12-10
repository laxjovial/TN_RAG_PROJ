"""Evaluate the RAG service on test_questions.csv and manage human review into results.csv."""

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
ALLOWED_OUTCOMES = (
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",
    "missed_refusal",
)
_REFUSAL_OUTCOMES = {"correct_refusal", "wrong_refusal"}
_ANSWERED_OUTCOMES = {"correct", "partially_correct", "incorrect", "missed_refusal"}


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


def _initial_refusal_check(answered: bool, expected_answerable: str | None) -> tuple[str, str]:
    """Only classify deterministic refusal outcomes when ground-truth answerability is supplied.

    Generated answers are never automatically labeled 'correct'; human review is required.
    """
    if expected_answerable is None or expected_answerable.strip() == "":
        return "", ""

    truth = expected_answerable.strip().lower() in {"true", "1", "yes"}
    if not truth and not answered:
        return "correct_refusal", ""
    if not truth and answered:
        return "missed_refusal", "System answered a question marked as unanswerable."
    if truth and not answered:
        return "wrong_refusal", "System refused a question marked as answerable."
    return "", ""


def collect_evaluation_responses(
    input_csv: Path,
    review_csv: Path,
    ask_fn,
) -> list[dict[str, str]]:
    """Run questions through ask_fn and write an ungraded review CSV with required columns."""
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
            outcome, notes = _initial_refusal_check(answered, expected_answerable)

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

    review_csv.parent.mkdir(parents=True, exist_ok=True)
    with review_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)

    return rows_out


def load_judgements_csv(judgements_csv: Path) -> dict[str, dict[str, str]]:
    """Load human-reviewed outcomes and notes keyed by question id."""
    if not judgements_csv.is_file():
        raise FileNotFoundError(f"Judgements CSV not found: {judgements_csv}")

    judgements: dict[str, dict[str, str]] = {}
    with judgements_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = str(row.get("id", "")).strip()
            if qid:
                judgements[qid] = {
                    "outcome": str(row.get("outcome", "")).strip(),
                    "notes": str(row.get("notes", "")).strip(),
                }
    return judgements


def finalize_results_csv(
    review_csv: Path,
    output_csv: Path,
    judgements: dict[str, dict[str, str]] | None = None,
) -> dict[str, int]:
    """Validate reviewed outcomes against contract rules and write results.csv."""
    if not review_csv.is_file():
        raise FileNotFoundError(f"Review CSV not found: {review_csv}")

    final_rows: list[dict[str, str]] = []
    with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = str(row.get("id", "")).strip()
            answered = str(row.get("answered", "")).strip().lower()
            outcome = str(row.get("outcome", "")).strip()
            notes = str(row.get("notes", "")).strip()

            if judgements and qid in judgements:
                outcome = str(judgements[qid].get("outcome", outcome)).strip()
                notes = str(judgements[qid].get("notes", notes)).strip()

            if outcome not in ALLOWED_OUTCOMES:
                raise ValueError(
                    f"Row id={qid!r} has invalid outcome {outcome!r}. "
                    f"Allowed outcomes: {', '.join(ALLOWED_OUTCOMES)}"
                )
            if answered == "false" and outcome not in _REFUSAL_OUTCOMES:
                raise ValueError(
                    f"Row id={qid!r} has answered=false; outcome must be one of {_REFUSAL_OUTCOMES}."
                )
            if answered == "true" and outcome not in _ANSWERED_OUTCOMES:
                raise ValueError(
                    f"Row id={qid!r} has answered=true; outcome must be one of {_ANSWERED_OUTCOMES}."
                )
            if outcome not in {"correct", "correct_refusal"} and not notes:
                raise ValueError(
                    f"Row id={qid!r} has outcome={outcome!r} and requires a non-empty explanation in notes."
                )

            final_rows.append(
                {
                    "id": qid,
                    "question": str(row.get("question", "")),
                    "answered": answered,
                    "answer": str(row.get("answer", "")),
                    "citations": str(row.get("citations", "")),
                    "outcome": outcome,
                    "notes": notes,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(final_rows)

    correct_count = sum(1 for r in final_rows if r["outcome"] == "correct")
    correct_refusal_count = sum(1 for r in final_rows if r["outcome"] == "correct_refusal")
    failures_count = len(final_rows) - correct_count - correct_refusal_count
    return {
        "total": len(final_rows),
        "correct": correct_count,
        "correct_refusal": correct_refusal_count,
        "failures": failures_count,
    }


def interactive_review(review_csv: Path, output_csv: Path) -> dict[str, int]:
    """Interactively classify reviewed answers in the terminal and write results.csv."""
    if not review_csv.is_file():
        raise FileNotFoundError(f"Review CSV not found: {review_csv}")

    judgements: dict[str, dict[str, str]] = {}
    with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        qid = str(row.get("id", "")).strip()
        existing = str(row.get("outcome", "")).strip()
        if existing in ALLOWED_OUTCOMES:
            continue

        answered = str(row.get("answered", "")).strip().lower()
        choices = (
            ("correct_refusal", "wrong_refusal")
            if answered == "false"
            else ("correct", "partially_correct", "incorrect", "missed_refusal")
        )
        print("\n" + "-" * 60)
        print(f"ID: {qid} | answered={answered}")
        print(f"Question:  {row.get('question', '')}")
        print(f"Answer:    {row.get('answer', '')}")
        print(f"Citations: {row.get('citations', '') or '(none)'}")
        print("Select outcome:")
        for idx, name in enumerate(choices, start=1):
            print(f"  {idx}. {name}")

        selected = ""
        while not selected:
            raw_choice = input(f"Choice [1-{len(choices)}]: ").strip()
            if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(choices):
                selected = choices[int(raw_choice) - 1]
            else:
                print("Invalid selection.")

        notes = ""
        if selected not in {"correct", "correct_refusal"}:
            while not notes:
                notes = input("Notes (required for non-passing outcome): ").strip()
        else:
            notes = input("Notes (optional): ").strip()

        judgements[qid] = {"outcome": selected, "notes": notes}

    return finalize_results_csv(review_csv, output_csv, judgements=judgements)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect RAG API evaluation responses and finalize human-reviewed results.csv"
    )
    parser.add_argument(
        "--mode",
        choices=("collect", "review", "finalize"),
        default="collect",
        help="collect: call API into review CSV; review: interactive classification; finalize: validate and write results.csv",
    )
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "test_questions.csv")
    parser.add_argument("--review", type=Path, default=PROJECT_ROOT / "evaluation_review.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results.csv")
    parser.add_argument("--judgements", type=Path, default=None)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    if args.mode == "collect":
        rows = collect_evaluation_responses(
            input_csv=args.input,
            review_csv=args.review,
            ask_fn=lambda q: call_ask_http(args.base_url, q),
        )
        answered_count = sum(1 for r in rows if r["answered"] == "true")
        refused_count = len(rows) - answered_count
        print(
            f"Collected {len(rows)} responses -> {args.review} "
            f"(answered={answered_count}, refused={refused_count}). "
            f"Next step: review and classify outcomes via '--mode review' or edit the CSV and run '--mode finalize'."
        )
        return 0

    if args.mode == "review":
        summary = interactive_review(args.review, args.output)
    else:
        judgements = load_judgements_csv(args.judgements) if args.judgements else None
        summary = finalize_results_csv(args.review, args.output, judgements=judgements)

    print(
        f"Finalized {summary['total']} rows -> {args.output} "
        f"(correct={summary['correct']}, correct_refusal={summary['correct_refusal']}, "
        f"failures={summary['failures']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

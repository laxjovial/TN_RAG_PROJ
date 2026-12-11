# Failure analysis and known limitations

This short write-up covers the 15-question evaluation in `results.csv`: where the assistant
failed, why, and what would be improved next. It is deliberately specific so the failures can be
checked against the supplied policy documents.

## Evaluation summary

| Outcome | Count | IDs |
|---|---|---|
| `correct` | 10 | 1–10 |
| `partially_correct` | 2 | 11, 12 |
| `correct_refusal` | 3 | 13–15 |
| `incorrect` / `wrong_refusal` / `missed_refusal` | 0 | — |

Two rows required follow-up before reaching their effective answer. ID 8 first failed with a
transient provider error and succeeded on retry; ID 7 was originally refused because of an
evidence-selection defect and answered after retrieval was fixed. Both effective responses are the ones recorded in
`results.csv`; the earlier records remain in the local evaluation artefacts.

## Where the assistant failed

### IDs 11 and 12: arithmetic and multi-part answers

Both partial answers combine two policies and both stop one step short of the question.

- **ID 11 (hotel limit plus approver).** The answer correctly compares NGN 70,000 with the
  NGN 80,000 domestic hotel limit. It then says the documents do not specify an approver for
  exactly NGN 70,000, even though the expense policy states that items above NGN 50,000 require
  both line-manager and Finance approval. The relevant sentence was retrieved and cited but not
  applied to the figure in the question.
- **ID 12 (certification repayment plus leave payout).** The answer correctly identifies the 50%
  repayment rule for certifications above NGN 200,000 and the annual-leave payout rule. It never
  computes 50% of NGN 300,000, so the "what do I owe" half of the question is unanswered.

The common cause is that the generator reasons in prose. It can quote a threshold and a rate, but
nothing forces it to substitute the supplied value and state the result. The prompt asks for
explicit arithmetic and both answers do some of it; neither is verified for completeness.

These two rows are the judgement-sensitive gradings. `partially_correct` reflects that the stated
facts are right while the requested conclusion is missing; a reviewer who accepts the stated rules
as sufficient could reasonably grade differently.

### ID 7: retrieval, not generation

The original refusal for "I lost my work laptop" was a retrieval failure. The answer was present
in `06_it_equipment_and_security_policy`, but the phrasing did not rank that section highly enough
to be treated as evidence. Canonicalising inflections and adding incident cues to reranking fixed
it. This is the most consequential class of failure in a RAG system: a confident, well-formed
refusal that looks correct but is not, because the evidence never reached the model.

### ID 8: execution failure, not a wrong answer

The first ID 8 request exhausted the retry budget on a transient provider error and returned HTTP
500. It was not a refusal and is not scored as one. The retry succeeded. Distinguishing this case
from a document-gap refusal is a contract requirement, not just a reporting detail.

### What did not fail

IDs 13–15 were correctly refused: pension contributions, pets in the office, and stock-option
vesting are genuinely absent from the supplied documents. No answer was fabricated for them, and
every answered row carries at least one verified citation.

## What would be improved

1. **Deterministic arithmetic over retrieved rules.** Extract amounts, rates, thresholds, and
   conditions from cited passages, apply the calculation in code, and let the model explain the
   result. That would have completed both ID 11 and ID 12 and removes a whole class of silent
   omissions.
2. **Sentence-level citation coverage.** The current verifier checks that every citation is real,
   not that every factual sentence in the answer is covered. A coverage check would surface
   answers that state rules without applying them.
3. **A retrieval regression set.** Each failed phrasing should become a test case with an expected
   section. ID 7 was fixed reactively; a small labelled set of paraphrases would catch the next
   one before submission.
4. **Two-stage answering for multi-part questions.** Detect compound questions, answer each part
   separately, and refuse per part instead of producing one blended answer that quietly drops
   half the request.
5. **Latency accounting across the whole request.** Generation attempts and backoff share a
   bounded budget, but retrieval and first-request index construction sit outside it. Measuring
   the complete request path would make the 60-second guarantee empirical rather than
   structural.
6. **Evaluation breadth.** Fifteen questions is enough to expose failure modes, not to estimate
   accuracy. More questions per policy, including deliberately adversarial phrasings, would make
   the counts meaningful.

## Known limitations

- **Markdown-only knowledge base.** Tables, forms, and scanned PDFs are not ingested. The
  conversion trade-offs are documented in `docs/pdf_markdown_investigation.md`.
- **Strict all-or-nothing citation verification.** If any citation cannot be verified, the request
  fails with HTTP 500 rather than returning a partly grounded answer. This is honest and
  contract-safe, but it can turn a mostly correct answer into an error.
- **Refusal threshold is a compromise.** Too strict a relevance threshold produces wrong refusals
  (the ID 7 failure); too loose a threshold produces unsupported answers. The threshold is tuned
  against the supplied pack and will not transfer unchanged to a different corpus.
- **Conversation state is in memory and per process.** Follow-up resolution does not survive a
  restart and is not shared between instances. The cache and feedback store are SQLite-backed
  locally.
- **Single provider and model.** Generation depends on one Gemini model; model availability varies
  by account and a `404` is reported as a configuration failure, not a refusal.
- **Evaluation is a single run.** `results.csv` records one effective response per question.
  Outcomes are human judgements checked against the documents, not an automatic correctness
  metric, and a different reviewer may grade borderline rows differently.
- **Live evidence is not committed.** The raw, retry, and post-fix artefacts stay local, so the
  full run history is not reproducible from the repository alone. `results.csv` and
  `test_questions.csv` are the tracked deliverables.

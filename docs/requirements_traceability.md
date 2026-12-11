# Requirements traceability

This document maps each stated improvement goal to the code that implements it, the regression
tests that protect it, and the verification actually performed. It does not claim compliance with
an external brief that is not part of this repository.

## Status vocabulary

- **Implemented** — code path exists and is exercised by deterministic tests.
- **Live-verified** — exercised in this development environment with the real embedding model and
  a live Gemini request.
- **Investigated** — evidence was gathered and documented, with limitations stated explicitly.

## Mapping

| Goal | Implementation | Regression tests | Verification |
|---|---|---|---|
| Grounded answers with document/section citations | `app/retrieval/hybrid_retriever.py`, `app/retrieval/reranker.py`, `app/generation/answer_service.py`, `app/generation/citation_verifier.py` | `tests/test_retrieval.py`, `tests/test_generation.py`, `tests/test_pipeline.py` | Implemented; the gitignored evaluation run returned answers whose citations passed the citation verifier. The artefacts are not committed, so this is not reproducible from the repository alone. |
| Fix laptop loss/theft retrieval for different phrasings | `app/indexing/bm25_index.py` canonicalisation, `app/retrieval/reranker.py` incident cues | `tests/test_query_understanding.py`, `tests/test_retrieval.py` | Implemented; the deterministic tests assert canonicalisation and ranking behaviour. A manual check once ranked the equipment-and-security policy section 2 first for three phrasings, but no reproducible ranking artefact was retained, so no live ranking result is claimed. |
| Distinguish refusals from execution failures | `app/errors.py`, `app/generation/gemini_client.py`, `app/generation/answer_service.py`, `app/api.py`, `scripts/evaluate.py` | `tests/test_generation.py`, `tests/test_api.py`, `tests/test_evaluation.py` | Implemented; execution failures recorded separately and `--mode finalize` rejects them |
| Retry transient provider failures only | `app/generation/gemini_client.py`, `config/settings.py` | `tests/test_generation.py` | Implemented; deterministic tests cover the retry policy. A transient `503 UNAVAILABLE` and the successful retry are recorded in the gitignored `evaluation_retry_id8.jsonl`. |
| Never expose API keys in logs or responses | `GeminiGenerator._sanitize`, `GeneratorError` user messages | `tests/test_generation.py` | Implemented; provider message containing the key is redacted |
| Numerical reasoning | Grounded prompt rules in `app/generation/gemini_client.py` | `tests/test_generation.py` prompt-rule test | Automated regression test plus the graded live answers in `results.csv`. Rows 11 and 12 are `partially_correct`: the hotel answer omits the approval conclusion and the repayment answer omits the computed amount. |
| Ambiguity handling for generic "leave" | `app/query_understanding.py`, `app/retrieval/evidence_investigator.py` | `tests/test_query_understanding.py`, `tests/test_retrieval.py` | Implemented; deterministic tests cover ambiguity detection and clarification. Manual spot checks were made, but no reproducible artefact was retained, so no live result is claimed. |
| Broad knowledge-base overviews | `app/query_understanding.py`, `app/generation/kb_overview.py`, `app/pipeline.py` | `tests/test_query_understanding.py`, `tests/test_pipeline.py` | Implemented; deterministic tests show the overview is assembled from document metadata without a generation call. |
| Conversational follow-ups | `app/conversation.py`, `app/pipeline.py`, `app/api.py`, `app/cli.py` | `tests/test_conversation.py`, `tests/test_pipeline.py`, `tests/test_api.py`, `tests/test_cli.py` | Implemented; deterministic tests cover session isolation and follow-up resolution. Context is in-memory and per process, not persisted. |
| Backward-compatible API contract | `app/models.py`, `app/api.py` | `tests/test_api.py` | Implemented: stateless requests keep the original four fields; session-aware requests add optional metadata |
| PDF vs Markdown comparison | `app/ingestion/markdown_loader.py`, `docs/pdf_markdown_investigation.md` | `tests/test_ingestion.py` | Investigated: narrative text survives, tables/forms/pagination do not; the application does not ingest PDFs |
| Bulk evaluation and scored results | `scripts/evaluate.py`, `results.csv` | `tests/test_evaluation.py` | Implemented and live-run against 15 questions; `results.csv` records the assessed outcomes and explanations |
| Cleanup and maintenance | Parser schema bump, index/cache locks, embedding-dimension compatibility, ignored evaluation artefacts | `tests/test_indexing.py`, `tests/test_storage.py`, `tests/test_ingestion.py` | Implemented; full suite passed |

## Live evaluation result

The 15-question CSV was run against a private 10-document policy pack through the HTTP API. The
artefacts are deliberately gitignored, so they are evidence from the development environment rather
than something this repository reproduces.

- Original pass (`evaluation_raw.jsonl`): 10 answered, 4 refusals, 1 execution failure.
- The sole execution failure was question ID 8, a transient provider error that survived bounded
  retries. It succeeded on a separate retry recorded in `evaluation_retry_id8.jsonl`; the original
  failure record is preserved unchanged.
- Question ID 7 was originally refused because of an evidence-selection defect. After the fix it
  returned a grounded answer, recorded in `evaluation_postfix_id7.jsonl`; the original refusal
  remains in `evaluation_raw.jsonl`.
- Effective execution outcomes: 12 answered, 3 refused, 0 unresolved execution failures.
- IDs 11 and 12 answered in the original run. They were not retried and must not be described as
  retries.
- Execution status is not correctness. Outcomes in `results.csv` were assessed against the source
documents; they are not derived from `answered`.
- Scored outcomes (`results.csv`): 10 `correct`, 2 `partially_correct` (IDs 11 and 12), and 3
  `correct_refusal` (IDs 13–15). No `incorrect`, `wrong_refusal` or `missed_refusal` rows.
- IDs 11 and 12 are the two judgement-sensitive gradings and are the rows an independent reviewer
  should confirm first; `results.csv` notes explain the specific shortfall in each.

The three refusals are for questions whose subjects are absent from the indexed policy pack. A
refusal is not by itself proof of correctness, so each was checked against the documents before
being graded `correct_refusal`.

## Known limitations

- Conversation state is in memory and per process. It is not shared across API instances or
  preserved across restarts.
- The knowledge base is Markdown-only. PDF conversion quality is documented, not solved.
- The evaluation script calls the HTTP API, so an API server must be running for bulk collection.
- Live checks depend on a private policy pack and provider credentials; they are not part of the
  deterministic test suite. Where no artefact was retained, only automated regression coverage is
  claimed, not live verification.
- The policy pack and the internal provenance artefacts (`evaluation_raw.jsonl`,
  `evaluation_retry_id8.jsonl`, `evaluation_postfix_id7.jsonl`, `evaluation_review.csv`) are
  gitignored. `results.csv` and `test_questions.csv` are tracked, but the full run history cannot be
  reproduced from a clean clone without the policy pack and the raw records.

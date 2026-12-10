# TN_RAG_PROJ — Markdown RAG Q&A Assistant

A reusable, document-grounded Retrieval-Augmented Generation (RAG) engine and FastAPI REST service for answering questions strictly from Markdown document collections with verified source citations and evidence-based refusal.

---

## Architecture Overview

```text
Markdown Docs (policies/*.md)
   │
   ▼
[Ingestion & Section Parser] ──► Top-level section preservation + KB SHA-256 fingerprint
   │
   ▼
[Structure-Aware Chunker] ─────► Section-bounded chunks + parent section context
   │
   ├─────────────────────────────┐
   ▼                             ▼
[BM25 Keyword Index]     [Exact Cosine Vector Store]
   │                      (SentenceTransformers)
   └──────────────┬──────────────┘
                  ▼
       [Hybrid Retriever (RRF)]
                  │
                  ▼
     [Answer-Intent Reranker]
                  │
                  ▼
   [Adaptive Evidence Investigator] ──► Multi-part queries & exception/condition follow-up
                  │
                  ▼
      [Gemini Answer Generator] ──────► Answer-first + supporting policy context
                  │
                  ▼
       [Citation Verifier] ───────────► Exact/normalized quote check against source text
                  │
                  ▼
  [SQLite Cache, FAQ & Feedback] ─────► Whole-KB version invalidation on doc/model changes
```

---

## Python Compatibility & Setup

### Python version compatibility
All dependencies in `requirements.txt` were checked against PyPI package metadata for **Python 3.11 – 3.14**:
- `torch`, `numpy`, `tokenizers`, `pydantic-core`, `scipy`, `scikit-learn`, and `orjson` provide `cp314` wheels on PyPI (`safetensors` uses `cp310-abi3` wheels).
- `sentence-transformers`, `transformers`, `fastapi`, `uvicorn`, `google-genai`, `rank-bm25`, `python-dotenv`, `httpx`, and `pytest` ship pure-Python `py3-none-any` wheels supporting Python `>=3.11`.

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Configuration
Copy `.env.example` to `.env` and add your Gemini API key (never commit `.env`):
```bash
cp .env.example .env
```

Key environment variables:
- `GEMINI_API_KEY`: Google Gemini API key (required at runtime).
- `GEMINI_MODEL`: Gemini generation model (default: `gemini-2.5-flash`).
- `EMBEDDING_MODEL`: Local Sentence Transformers model (default: `all-MiniLM-L6-v2`).
- `DOCUMENTS_DIR`: Directory containing `.md` documents (default: `policies`).
- `PORT`: Service port (default: `8000`).

---

## Running the Service

1. Place your `.md` files inside `policies/` (or set `DOCUMENTS_DIR`).
2. Build the local indexes:
```bash
python scripts/ingest.py
```
3. Start the API server:
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```
4. Explore Swagger UI at `http://localhost:8000/docs` or query via terminal:
```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

---

## Models & Design Choices

- **Generation model:** `gemini-2.5-flash` via `google-genai`, configured at `temperature=0.0` with structured JSON output (`status`, `answer`, `citations`).
- **Local embedding model:** `sentence-transformers` (`all-MiniLM-L6-v2`) by default behind `EmbeddingBackend`. The index stores `embedding_model`, `embedding_dimension`, and `kb_version` in `data/index/metadata.json`; changing the model or any `.md` file automatically triggers re-embedding and index rebuild.
- **Document splitting:** Markdown files are parsed into top-level numbered sections (e.g., `## 4. Accommodation` -> `"4"`, keeping `### 4.1` subsections under `"4"` and ignoring fenced code blocks). Chunks are capped at `CHUNK_SIZE_CHARS=700` with `CHUNK_OVERLAP_CHARS=120` along paragraph/sentence boundaries, keeping `raw_text` and `parent_section_text` intact for exact citations.
- **Hybrid retrieval & reranking:** Combines full-collection `BM25Okapi` keyword search (preserving formatted numbers such as `80,000`) with exact cosine similarity search over normalized embeddings, fused via Reciprocal Rank Fusion (`RRF`). An answer-intent reranker prioritizes passages that answer the question's specific intent (quantities, deadlines, procedures, eligibility) over passages that merely share topic words. A bounded second-pass investigation runs across the knowledge base and reserves space for cross-document/section exceptions, restrictions, and qualifying conditions.
- **Refusal & citation integrity:** If retrieved evidence fails the rerank/coverage threshold, or if the model returns `insufficient`, or if **any** submitted citation fails source verification (unknown `evidence_id`, empty quote, or non-matching quote), the service refuses with `answered: false` and `citations: []`. Normalized/multiline citation verification maps matches back to exact verbatim slices of the source text. Provider or internal errors log details server-side and return safe generic messages with HTTP `500` (`{"error": "..."}`) rather than exposing internal exceptions or masking failures as refusals.
- **Persistent SQLite cache, FAQ & feedback:** Only verified `sufficient` answers with citations are stored in `cache_entries`. Updating an existing entry refreshes `created_at` for TTL accuracy. Any knowledge-base or embedding-model change marks older entries `is_stale = 1`. User feedback (`/feedback`) is stored separately and never auto-promotes unverified answers into FAQ entries.
- **Privacy & `.gitignore`:** `policies/*.md`, `test_questions.csv`, `judgements.csv`, `evaluation_review.csv`, and `results.csv` are ignored by default so private documents and local evaluation artifacts are not committed accidentally (use `git add -f results.csv` if a private submission requires committing it).

---

## Testing & Evaluation

### Test status
- **Verified in current environment (stdlib `unittest` with deterministic stub embedder/generator):** `tests.test_settings`, `tests.test_ingestion`, `tests.test_indexing`, `tests.test_retrieval`, `tests.test_generation`, `tests.test_storage`, `tests.test_pipeline`, `tests.test_evaluation`.
- **Requires virtual environment + `requirements.txt` (`pytest`):** `tests/test_api.py` (FastAPI `TestClient`), live `sentence-transformers` (`all-MiniLM-L6-v2`) embedding, and live Gemini generation.

### Run tests
```bash
# Standard-library unit & pipeline tests (no external model calls)
python3 -m unittest tests.test_settings tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_generation tests.test_storage tests.test_pipeline tests.test_evaluation -v

# Full test suite including FastAPI contract tests (after installing requirements.txt)
pytest -v
```

### Run evaluation on `test_questions.csv`
Evaluation separates automated API collection from human correctness review so generated answers are never automatically marked `correct` and `results.csv` only contains the 6 contract-permitted outcomes (`correct`, `partially_correct`, `incorrect`, `correct_refusal`, `wrong_refusal`, `missed_refusal`):

1. **Collect API responses** (writes `evaluation_review.csv` with blank `outcome` for human review):
```bash
python scripts/evaluate.py --mode collect --input test_questions.csv --review evaluation_review.csv --base-url http://localhost:8000
```
2. **Review and classify answers interactively** (validates all 6 allowed outcomes and writes `results.csv`):
```bash
python scripts/evaluate.py --mode review --review evaluation_review.csv --output results.csv
```
*(Or fill `outcome` and `notes` in `evaluation_review.csv` / a separate `judgements.csv` and run `python scripts/evaluate.py --mode finalize --review evaluation_review.csv --output results.csv`.)*

### Evaluation Summary
*(Not yet executed against a live `policies/` pack and `test_questions.csv`.)*
- **Correct answers:** not yet run
- **Correct refusals:** not yet run
- **Failures:** not yet run

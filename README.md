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
- **Hybrid retrieval & reranking:** Combines full-collection `BM25Okapi` keyword search (preserving formatted numbers such as `80,000`) with exact cosine similarity search over normalized embeddings, fused via Reciprocal Rank Fusion (`RRF`). An answer-intent reranker prioritizes passages that answer the question's specific intent (quantities, deadlines, procedures, eligibility) over passages that merely share topic words, and an adaptive second-pass query searches for exceptions and qualifying conditions.
- **Refusal & citation integrity:** If retrieved evidence fails the rerank/coverage threshold, or if the model returns `insufficient`, or if any citation quote fails exact/normalized substring verification against the source document, the endpoint refuses with `answered: false` and `citations: []`. Provider errors raise HTTP `500` (`{"error": "..."}`) rather than masking failures as refusals.
- **Persistent SQLite cache, FAQ & feedback:** Only verified `sufficient` answers with citations are stored in `cache_entries`. Any knowledge-base or embedding-model change marks older entries `is_stale = 1`. User feedback (`/feedback`) is stored separately and never auto-promotes unverified answers into FAQ entries.

---

## Testing & Evaluation

### Run tests
```bash
# Standard-library pipeline, ingestion, indexing, retrieval, citation, storage & CSV tests
python3 -m unittest tests.test_settings tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_generation tests.test_storage tests.test_pipeline tests.test_evaluation -v

# Full test suite including FastAPI contract tests (after installing requirements.txt)
pytest -v
```

### Run evaluation on `test_questions.csv`
Start the API server, place `test_questions.csv` in the project root, and run:
```bash
python scripts/evaluate.py --input test_questions.csv --output results.csv --base-url http://localhost:8000
```

### Evaluation Summary
*(Update these counts after running `scripts/evaluate.py` against your `policies/` and `test_questions.csv`.)*
- **Correct answers:** pending run
- **Correct refusals:** pending run
- **Failures:** pending run

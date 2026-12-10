"""API contract tests for FastAPI endpoints (requires requirements.txt installed)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from app.api import create_app
from app.generation.gemini_client import GeneratorError
from app.pipeline import RAGPipeline
from config.settings import Settings
from tests.test_pipeline import ScriptedGenerator
from tests.test_retrieval import SemanticTestEmbedder


def _build_test_client(tmpdir: str, fail_generator: bool = False) -> TestClient:
    root = Path(tmpdir)
    policies = root / "policies"
    policies.mkdir()
    (policies / "03_remote_work_policy.md").write_text(
        "# Remote Work Policy\n\n## 2. Weekly Allowance\nEmployees may work remotely for up to three days per week.\n",
        encoding="utf-8",
    )
    settings = Settings(
        project_root=root,
        host="127.0.0.1",
        port=8000,
        gemini_api_key="" if fail_generator else "test-key",
        gemini_model="gemini-2.5-flash",
        gemini_timeout_seconds=10,
        embedding_model="test-concept-embedder",
        documents_dir=policies,
        index_dir=root / "data" / "index",
        db_path=root / "data" / "rag.db",
        chunk_size_chars=400,
        chunk_overlap_chars=60,
        retrieval_top_k=6,
        final_evidence_k=4,
        min_rerank_score=0.20,
        request_timeout_seconds=30,
        cache_max_entries=100,
        cache_ttl_seconds=3600,
    )

    class FailingGen:
        def ensure_configured(self) -> None:
            raise GeneratorError("Provider unavailable")

        def generate(self, evidence):
            raise GeneratorError("Provider unavailable")

    gen = FailingGen() if fail_generator else ScriptedGenerator()
    pipeline = RAGPipeline(settings=settings, embedder=SemanticTestEmbedder(), generator=gen)
    app = create_app(pipeline=pipeline)
    return TestClient(app)


def test_health_endpoint() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}


def test_ask_answered_and_refused_and_validation() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir) as client:
            ok_resp = client.post("/ask", json={"question": "Can employees work remotely five days a week?"})
            assert ok_resp.status_code == 200
            data = ok_resp.json()
            assert set(data.keys()) == {"question", "answered", "answer", "citations"}
            assert data["answered"] is True
            assert len(data["citations"]) >= 1
            assert data["citations"][0]["doc_id"] == "03_remote_work_policy"
            assert data["citations"][0]["section"] == "2"

            ref_resp = client.post("/ask", json={"question": "Can I bring my dog to the office?"})
            assert ref_resp.status_code == 200
            ref_data = ref_resp.json()
            assert ref_data["answered"] is False
            assert ref_data["citations"] == []

            bad_empty = client.post("/ask", json={"question": "   "})
            assert bad_empty.status_code in (400, 422)
            assert "error" in bad_empty.json()

            bad_long = client.post("/ask", json={"question": "x" * 1001})
            assert bad_long.status_code in (400, 422)
            assert "error" in bad_long.json()


def test_ask_returns_500_on_provider_error() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir, fail_generator=True) as client:
            resp = client.post("/ask", json={"question": "Can employees work remotely?"})
            assert resp.status_code == 500
            body = resp.json()
            assert "error" in body
            assert "Provider unavailable" not in body["error"]

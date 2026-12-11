"""API contract and error-handling tests for FastAPI endpoints (requires requirements.txt)."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from app.api import (
    EMPTY_QUESTION_MESSAGE,
    INVALID_SESSION_MESSAGE,
    LONG_QUESTION_MESSAGE,
    SAFE_INTERNAL_MESSAGE,
    create_app,
)
from app.generation.gemini_client import GeneratorError, RawGenerationOutput
from app.pipeline import RAGPipeline
from config.settings import Settings
from tests.test_pipeline import ScriptedGenerator
from tests.test_retrieval import SemanticTestEmbedder


class FailingGenerator:
    """Generator that fails during configuration or generation with a safe user message."""

    def __init__(
        self,
        technical_message: str = "Provider unavailable",
        user_message: str | None = None,
    ) -> None:
        self.technical_message = technical_message
        self.user_message = user_message

    def ensure_configured(self) -> None:
        raise GeneratorError(self.technical_message, user_message=self.user_message)

    def generate(self, evidence):
        raise GeneratorError(self.technical_message, user_message=self.user_message)


class UnverifiableCitationGenerator:
    """Generator that returns an answer whose citation is not in the retrieved evidence."""

    def ensure_configured(self) -> None:
        return None

    def generate(self, evidence):
        return RawGenerationOutput(
            status="answered",
            answer="Employees may work remotely five days per week.",
            citations=[
                {
                    "evidence_id": "E1",
                    "quote": "Employees may work remotely five days per week.",
                }
            ],
        )


class UnexpectedGenerator:
    """Generator that passes configuration checks but raises an unexpected internal error."""

    def ensure_configured(self) -> None:
        return None

    def generate(self, evidence):
        raise RuntimeError("internal failure at /srv/private/secret.py")


def _make_settings(root: Path, policies: Path, gemini_api_key: str = "test-key") -> Settings:
    return Settings(
        project_root=root,
        host="127.0.0.1",
        port=8000,
        gemini_api_key=gemini_api_key,
        gemini_model="gemini-3.5-flash-lite",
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
        cache_max_entries=100,
        cache_ttl_seconds=3600,
    )


def _build_test_client(
    tmpdir: str,
    generator=None,
    with_documents: bool = True,
    raise_server_exceptions: bool = True,
) -> TestClient:
    root = Path(tmpdir)
    policies = root / "policies"
    policies.mkdir()
    if with_documents:
        (policies / "03_remote_work_policy.md").write_text(
            "# Remote Work Policy\n\n## 2. Weekly Allowance\nEmployees may work remotely for up to three days per week.\n",
            encoding="utf-8",
        )

    settings = _make_settings(root, policies)
    pipeline = RAGPipeline(
        settings=settings,
        embedder=SemanticTestEmbedder(),
        generator=generator or ScriptedGenerator(),
    )
    app = create_app(pipeline=pipeline)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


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

            # A legitimate refusal is a normal successful response, not an application error.
            ref_resp = client.post("/ask", json={"question": "Can I bring my dog to the office?"})
            assert ref_resp.status_code == 200
            ref_data = ref_resp.json()
            assert ref_data["answered"] is False
            assert ref_data["citations"] == []

            bad_empty = client.post("/ask", json={"question": "   "})
            assert bad_empty.status_code in (400, 422)
            assert bad_empty.json() == {"error": EMPTY_QUESTION_MESSAGE}

            bad_long = client.post("/ask", json={"question": "x" * 1001})
            assert bad_long.status_code in (400, 422)
            assert bad_long.json() == {"error": LONG_QUESTION_MESSAGE}


def test_ask_returns_safe_500_on_provider_error(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="app.api")
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir, generator=FailingGenerator("Provider unavailable")) as client:
            resp = client.post("/ask", json={"question": "Can employees work remotely?"})
            assert resp.status_code == 500
            body = resp.json()
            assert body == {"error": "The assistant is temporarily unable to process your question. Please try again shortly."}
            assert "Provider unavailable" not in body["error"]
            assert "Provider unavailable" in caplog.text


def test_unverifiable_citation_returns_500_not_a_refusal(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="app.api")
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(
            tmpdir,
            generator=UnverifiableCitationGenerator(),
        ) as client:
            resp = client.post("/ask", json={"question": "Can employees work remotely five days a week?"})
            assert resp.status_code == 500
            body = resp.json()
            assert set(body.keys()) == {"error"}
            assert "do not contain information" not in body["error"]
            assert "grounding verification" in caplog.text


def test_ask_returns_safe_message_when_configuration_is_missing(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="app.api")
    generator = FailingGenerator(
        "GEMINI_API_KEY is missing for key-id-123",
        user_message="The assistant is not fully configured. Please contact the administrator.",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir, generator=generator) as client:
            resp = client.post("/ask", json={"question": "Can employees work remotely?"})
            assert resp.status_code == 500
            body = resp.json()
            assert body == {"error": "The assistant is not fully configured. Please contact the administrator."}
            assert "key-id-123" not in body["error"]
            assert "key-id-123" in caplog.text


def test_unexpected_internal_error_is_safe_but_logged(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="app.api")
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(
            tmpdir,
            generator=UnexpectedGenerator(),
            raise_server_exceptions=False,
        ) as client:
            resp = client.post("/ask", json={"question": "Can employees work remotely?"})
            assert resp.status_code == 500
            body = resp.json()
            assert body == {"error": SAFE_INTERNAL_MESSAGE}
            assert "/srv/private/secret.py" not in body["error"]
            assert "/srv/private/secret.py" in caplog.text


def test_missing_documents_returns_safe_error_not_refusal(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="app.api")
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir, with_documents=False) as client:
            ask_resp = client.post("/ask", json={"question": "Can employees work remotely?"})
            assert ask_resp.status_code == 500
            assert ask_resp.json() == {
                "error": "No policy documents are available yet. Please contact the administrator."
            }

            ingest_resp = client.post("/ingest")
            assert ingest_resp.status_code == 500
            assert ingest_resp.json() == {
                "error": "No policy documents are available yet. Please contact the administrator."
            }


def test_ingest_and_faq_contract() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir) as client:
            ingest_resp = client.post("/ingest")
            assert ingest_resp.status_code == 200
            ingest_data = ingest_resp.json()
            assert ingest_data["status"] == "indexed"
            assert ingest_data["documents"] == ["03_remote_work_policy"]
            assert ingest_data["chunk_count"] >= 1

            faq_resp = client.get("/faq")
            assert faq_resp.status_code == 200
            faq_data = faq_resp.json()
            assert set(faq_data.keys()) == {"kb_version", "entries"}


def test_session_aware_ask_returns_context_metadata_and_resolves_follow_up() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir) as client:
            first = client.post(
                "/ask",
                json={
                    "question": "Can employees work remotely five days a week?",
                    "session_id": "session-1",
                },
            )
            assert first.status_code == 200
            first_data = first.json()
            assert first_data["session_id"] == "session-1"
            assert first_data["resolved_question"] == "Can employees work remotely five days a week?"
            assert first_data["answered"] is True

            follow_up = client.post(
                "/ask",
                json={"question": "What about four days?", "session_id": "session-1"},
            )
            assert follow_up.status_code == 200
            follow_data = follow_up.json()
            assert follow_data["question"] == "What about four days?"
            assert follow_data["resolved_question"] != "What about four days?"
            assert "work" in follow_data["resolved_question"]

            blank = client.post(
                "/ask",
                json={"question": "Anything?", "session_id": "   "},
            )
            assert blank.status_code in (400, 422)
            assert blank.json() == {"error": INVALID_SESSION_MESSAGE}


def test_feedback_validation_uses_consistent_error_shape() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with _build_test_client(tmpdir) as client:
            resp = client.post(
                "/feedback",
                json={
                    "question": "Question",
                    "answer": "Answer",
                    "rating": 9,
                    "relevance": "yes",
                },
            )
            assert resp.status_code == 422
            assert "error" in resp.json()

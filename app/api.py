"""FastAPI REST service conforming to API_CONTRACT.md."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn

from app.pipeline import RAGPipeline
from config.settings import load_settings


logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace only.")
        return value


class CitationResponse(BaseModel):
    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[CitationResponse]


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    answer: str = Field(..., min_length=1)
    citations: list[CitationResponse] = Field(default_factory=list)
    rating: int = Field(..., ge=1, le=5)
    relevance: Literal["yes", "partially", "no"]
    issue_type: str = ""
    notes: str = ""
    evidence_status: str = ""


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = RAGPipeline()
        yield
        app.state.pipeline.close()

    app = FastAPI(
        title="Company Policy Q&A Assistant",
        description="Document-grounded Markdown RAG service with verified citations.",
        version="1.0.0",
        lifespan=lifespan,
    )
    if pipeline is not None:
        app.state.pipeline = pipeline

    def get_pipeline() -> RAGPipeline:
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = RAGPipeline()
        return app.state.pipeline

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning("Request validation failed on %s: %s", request.url.path, exc.errors())
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid request payload. Provide a non-empty question up to 1000 characters."},
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        safe_msg = str(exc.detail) if exc.status_code < 500 else "Internal server error."
        if exc.status_code >= 500 and isinstance(exc.detail, str) and exc.detail in {
            "Service temporarily unavailable while processing your request.",
            "Failed to rebuild document index.",
        }:
            safe_msg = exc.detail
        return JSONResponse(status_code=exc.status_code, content={"error": safe_msg})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(status_code=500, content={"error": "Internal server error."})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        rag = get_pipeline()
        try:
            result = rag.ask(payload.question)
        except ValueError as exc:
            logger.warning("Invalid /ask request: %s", exc)
            raise HTTPException(
                status_code=422,
                detail="Invalid question. Provide 1 to 1000 non-whitespace characters.",
            ) from exc
        except Exception as exc:
            logger.exception("Error processing /ask request")
            raise HTTPException(
                status_code=500,
                detail="Service temporarily unavailable while processing your request.",
            ) from exc

        return AskResponse(
            question=result.question,
            answered=result.answered,
            answer=result.answer,
            citations=[
                CitationResponse(doc_id=c.doc_id, section=c.section, quote=c.quote)
                for c in result.citations
            ],
        )

    @app.post("/ingest")
    def ingest() -> dict[str, object]:
        rag = get_pipeline()
        try:
            metadata = rag.ensure_ready(force_rebuild=True)
        except Exception as exc:
            logger.exception("Error processing /ingest request")
            raise HTTPException(
                status_code=500,
                detail="Failed to rebuild document index.",
            ) from exc
        return {
            "status": "indexed",
            "kb_version": metadata.kb_version,
            "embedding_model": metadata.embedding_model,
            "embedding_dimension": metadata.embedding_dimension,
            "chunk_count": metadata.chunk_count,
            "documents": sorted(metadata.doc_hashes.keys()),
        }

    @app.post("/feedback")
    def submit_feedback(payload: FeedbackRequest) -> dict[str, object]:
        rag = get_pipeline()
        feedback_id = rag.record_feedback(
            question=payload.question,
            answer=payload.answer,
            citations=[c.model_dump() for c in payload.citations],
            rating=payload.rating,
            relevance=payload.relevance,
            issue_type=payload.issue_type,
            notes=payload.notes,
            evidence_status=payload.evidence_status,
        )
        return {"status": "recorded", "feedback_id": feedback_id}

    @app.get("/faq")
    def list_faq() -> dict[str, object]:
        rag = get_pipeline()
        kb_version = rag.index_manager.current_kb_version()
        return {"kb_version": kb_version, "entries": rag.cache_store.list_faq_entries(kb_version)}

    return app


app = create_app()


def main() -> None:
    settings = load_settings()
    uvicorn.run("app.api:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    main()

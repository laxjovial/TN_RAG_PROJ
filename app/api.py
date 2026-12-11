"""FastAPI REST service implementing the documented API contract."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn

from app.errors import RAGError
from app.pipeline import RAGPipeline
from config.settings import load_settings


logger = logging.getLogger(__name__)

SAFE_INTERNAL_MESSAGE = "Something went wrong while processing your question. Please try again later."
EMPTY_QUESTION_MESSAGE = "Please enter a question. Your question cannot be empty."
LONG_QUESTION_MESSAGE = "Your question is too long. Please keep it within 1000 characters."
INVALID_PAYLOAD_MESSAGE = "Invalid request payload. Please check the submitted fields and try again."
INVALID_SESSION_MESSAGE = "Invalid session identifier. Provide a non-blank session_id or omit it."


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    # Optional conversation identifier. Requests without it remain fully
    # stateless, exactly as in the original API contract.
    session_id: str | None = Field(default=None, max_length=128)

    @field_validator("question")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace only.")
        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("session_id must not be blank when provided.")
        return cleaned


class CitationResponse(BaseModel):
    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[CitationResponse]
    # Backward-compatible additions. They are omitted-safe defaults for existing
    # clients, which can continue to read only the original four fields.
    resolved_question: str = ""
    session_id: str | None = None
    clarification: str = ""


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
        errors = exc.errors()
        logger.warning("Request validation failed on %s: %s", request.url.path, errors)

        if request.url.path == "/ask":
            if any("session_id" in error.get("loc", ()) for error in errors):
                message = INVALID_SESSION_MESSAGE
            elif any(error.get("type") == "string_too_long" for error in errors):
                message = LONG_QUESTION_MESSAGE
            else:
                message = EMPTY_QUESTION_MESSAGE
        else:
            message = INVALID_PAYLOAD_MESSAGE

        return JSONResponse(status_code=422, content={"error": message})

    @app.exception_handler(RAGError)
    async def rag_error_handler(request: Request, exc: RAGError):
        """Return the safe user message while keeping technical details in server logs."""
        if exc.status_code >= 500:
            # Log the sanitized technical message without the chained provider traceback,
            # which may contain credentials echoed by an upstream SDK.
            logger.error(
                "RAG error on %s (%s): %s",
                request.url.path,
                type(exc).__name__,
                exc.technical_message,
            )
        else:
            logger.warning(
                "RAG request error on %s (%s): %s",
                request.url.path,
                type(exc).__name__,
                exc.technical_message,
            )
        return JSONResponse(status_code=exc.status_code, content={"error": exc.user_message})

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        safe_msg = str(exc.detail) if exc.status_code < 500 else SAFE_INTERNAL_MESSAGE
        return JSONResponse(status_code=exc.status_code, content={"error": safe_msg})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(status_code=500, content={"error": SAFE_INTERNAL_MESSAGE})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse, response_model_exclude_defaults=True)
    def ask(payload: AskRequest) -> AskResponse:
        rag = get_pipeline()
        result = rag.ask(payload.question, session_id=payload.session_id)
        # Conversation metadata is only returned for session-aware requests so the
        # original stateless response contract is byte-for-byte unchanged.
        session_aware = payload.session_id is not None
        return AskResponse(
            question=result.question,
            answered=result.answered,
            answer=result.answer,
            citations=[
                CitationResponse(doc_id=c.doc_id, section=c.section, quote=c.quote)
                for c in result.citations
            ],
            resolved_question=result.resolved_question if session_aware else "",
            session_id=result.session_id if session_aware else None,
            clarification=result.clarification if session_aware else "",
        )

    @app.post("/ingest")
    def ingest() -> dict[str, object]:
        rag = get_pipeline()
        metadata = rag.ensure_ready(force_rebuild=True)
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

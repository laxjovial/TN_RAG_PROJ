"""Top-level RAG pipeline orchestrating ingestion, indexing, caching, and answering."""

from __future__ import annotations

from dataclasses import replace

from app.conversation import ConversationStore
from app.errors import KnowledgeIndexError, QuestionValidationError
from app.generation.answer_service import AnswerService
from app.generation.gemini_client import GeminiGenerator, GeneratorBackend
from app.generation.kb_overview import build_kb_overview
from app.indexing.bm25_index import tokenize_for_bm25
from app.indexing.embedder import EmbeddingBackend, SentenceTransformerEmbedder
from app.indexing.index_manager import IndexManager
from app.models import AnswerResult, IndexMetadata
from app.query_understanding import QueryUnderstanding, analyze_question
from app.retrieval.evidence_investigator import EvidenceInvestigator
from app.retrieval.hybrid_retriever import HybridRetriever
from app.storage.cache_service import CacheAndFeedbackStore
from config.settings import Settings, load_settings


class RAGPipeline:
    """Coordinates index freshness, SQLite caching, hybrid RAG, and feedback."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingBackend | None = None,
        generator: GeneratorBackend | None = None,
        conversation_store: ConversationStore | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.embedder: EmbeddingBackend = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model
        )
        self.generator: GeneratorBackend = generator or GeminiGenerator(
            api_key=self.settings.gemini_api_key,
            model_name=self.settings.gemini_model,
            timeout_seconds=self.settings.gemini_timeout_seconds,
            max_retries=self.settings.gemini_max_retries,
            retry_base_delay_seconds=self.settings.gemini_retry_base_delay_seconds,
            total_deadline_seconds=self.settings.gemini_total_deadline_seconds,
        )
        self.index_manager = IndexManager(
            documents_dir=self.settings.documents_dir,
            index_dir=self.settings.index_dir,
            embedder=self.embedder,
            chunk_size=self.settings.chunk_size_chars,
            chunk_overlap=self.settings.chunk_overlap_chars,
        )
        self.cache_store = CacheAndFeedbackStore(
            db_path=self.settings.db_path,
            max_entries=self.settings.cache_max_entries,
            ttl_seconds=self.settings.cache_ttl_seconds,
        )
        self.conversations = conversation_store or ConversationStore(
            max_turns=self.settings.conversation_max_turns,
            max_sessions=self.settings.conversation_max_sessions,
        )

    def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
        """Verify indexes match current documents/model and invalidate stale cache entries."""
        store = self.index_manager.ensure_ready(force_rebuild=force_rebuild)
        self.cache_store.invalidate_for_kb_change(
            current_kb_version=store.metadata.kb_version,
            current_embedding_model=self.embedder.model_name,
        )
        return store.metadata

    def _vocabulary(self) -> set[str]:
        store = self.index_manager.vector_store
        if store is None:
            return set()
        vocabulary: set[str] = set()
        for chunk in store.chunks:
            vocabulary.update(tokenize_for_bm25(chunk.text))
        return vocabulary

    def _record_turn(
        self,
        session_id: str | None,
        result: AnswerResult,
        understanding: QueryUnderstanding,
    ) -> None:
        subject = (
            "annual leave entitlement"
            if understanding.ambiguous_leave
            else " ".join(understanding.focus_terms[:6])
        )
        self.conversations.record_turn(
            session_id,
            original_question=result.question,
            resolved_question=result.resolved_question or result.question,
            answer=result.answer,
            answered=result.answered,
            clarification=result.clarification,
            subject=subject,
        )

    def ask(self, question: str, session_id: str | None = None) -> AnswerResult:
        """Answer a question, optionally resolving follow-ups within a session."""
        if not isinstance(question, str) or not question.strip():
            raise QuestionValidationError(
                "Question must be a non-empty string.",
                user_message="Please enter a question. Your question cannot be empty.",
            )
        if len(question) > 1000:
            raise QuestionValidationError(
                f"Question length {len(question)} exceeds 1000 characters.",
                user_message="Your question is too long. Please keep it within 1000 characters.",
            )

        resolution = self.conversations.resolve(question, session_id)
        if resolution.needs_clarification:
            return AnswerResult(
                question=question,
                answered=False,
                answer=resolution.clarification,
                citations=(),
                evidence_status="insufficient",
                session_id=session_id,
                resolved_question=resolution.resolved_question,
                clarification=resolution.clarification,
            )

        metadata = self.ensure_ready(force_rebuild=False)
        understanding = analyze_question(
            resolution.resolved_question,
            vocabulary=self._vocabulary(),
        )

        # Knowledge-base overviews are deterministic metadata answers; they must not
        # depend on a provider call or on the retrieval threshold.
        if understanding.overview_requested:
            documents = self.index_manager.load_documents()
            result = build_kb_overview(
                documents,
                question=question,
                kb_version=metadata.kb_version,
            )
            result = replace(
                result,
                resolved_question=resolution.resolved_question,
                session_id=session_id,
            )
            self._record_turn(session_id, result, understanding)
            return result

        self.generator.ensure_configured()

        cached = self.cache_store.lookup(
            question=resolution.resolved_question,
            kb_version=metadata.kb_version,
            embedding_model=self.embedder.model_name,
        )
        if cached is not None:
            result = replace(
                cached,
                question=question,
                resolved_question=resolution.resolved_question,
                session_id=session_id,
                clarification=understanding.clarification,
            )
            self._record_turn(session_id, result, understanding)
            return result

        store = self.index_manager.vector_store
        bm25_index = self.index_manager.bm25_index
        if store is None or bm25_index is None:
            raise KnowledgeIndexError("Knowledge base indexes are not initialized.")

        retriever = HybridRetriever(
            vector_store=store,
            bm25_index=bm25_index,
            embedder=self.embedder,
        )
        investigator = EvidenceInvestigator(
            retriever=retriever,
            retrieval_top_k=self.settings.retrieval_top_k,
            final_evidence_k=self.settings.final_evidence_k,
            min_rerank_score=self.settings.min_rerank_score,
        )
        answer_service = AnswerService(
            investigator=investigator,
            generator=self.generator,
            kb_version=metadata.kb_version,
        )
        result = answer_service.answer_question(
            resolution.resolved_question,
            original_question=question,
            understanding=understanding,
        )
        result = replace(result, session_id=session_id)

        # Store only verified, sufficient, citation-backed answers in the FAQ cache.
        # Cache under the standalone retrieval question so contextual follow-ups
        # cannot collide with unrelated questions.
        self.cache_store.store_verified_answer(
            result=replace(result, question=resolution.resolved_question),
            embedding_model=self.embedder.model_name,
        )
        self._record_turn(session_id, result, understanding)
        return result

    def record_feedback(
        self,
        question: str,
        answer: str,
        citations: list[dict[str, str]],
        rating: int,
        relevance: str,
        issue_type: str = "",
        notes: str = "",
        evidence_status: str = "",
    ) -> int:
        """Persist user feedback without automatically promoting unverified answers."""
        kb_version = self.index_manager.current_kb_version()
        return self.cache_store.record_feedback(
            question=question,
            answer=answer,
            citations=citations,
            kb_version=kb_version,
            evidence_status=evidence_status,
            rating=rating,
            relevance=relevance,
            issue_type=issue_type,
            notes=notes,
        )

    def close(self) -> None:
        self.cache_store.close()

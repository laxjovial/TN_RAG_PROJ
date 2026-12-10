"""Top-level RAG pipeline orchestrating ingestion, indexing, caching, and answering."""

from __future__ import annotations

from app.errors import KnowledgeIndexError, QuestionValidationError
from app.generation.answer_service import AnswerService
from app.generation.gemini_client import GeminiGenerator, GeneratorBackend
from app.indexing.embedder import EmbeddingBackend, SentenceTransformerEmbedder
from app.indexing.index_manager import IndexManager
from app.models import AnswerResult, IndexMetadata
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
    ) -> None:
        self.settings = settings or load_settings()
        self.embedder: EmbeddingBackend = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model
        )
        self.generator: GeneratorBackend = generator or GeminiGenerator(
            api_key=self.settings.gemini_api_key,
            model_name=self.settings.gemini_model,
            timeout_seconds=self.settings.gemini_timeout_seconds,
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

    def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
        """Verify indexes match current documents/model and invalidate stale cache entries."""
        store = self.index_manager.ensure_ready(force_rebuild=force_rebuild)
        self.cache_store.invalidate_for_kb_change(
            current_kb_version=store.metadata.kb_version,
            current_embedding_model=self.embedder.model_name,
        )
        return store.metadata

    def ask(self, question: str) -> AnswerResult:
        """Answer a question using verified cache or the full RAG investigation pipeline."""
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

        metadata = self.ensure_ready(force_rebuild=False)
        self.generator.ensure_configured()

        cached = self.cache_store.lookup(
            question=question,
            kb_version=metadata.kb_version,
            embedding_model=self.embedder.model_name,
        )
        if cached is not None:
            return cached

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
        result = answer_service.answer_question(question)

        # Store only verified, sufficient, citation-backed answers in the FAQ cache.
        self.cache_store.store_verified_answer(
            result=result,
            embedding_model=self.embedder.model_name,
        )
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

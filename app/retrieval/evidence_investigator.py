"""Adaptive evidence investigation across multiple queries, sections, and exceptions."""

from __future__ import annotations

import re

from app.models import EvidencePackage, EvidenceStatus, RetrievedCandidate, TextChunk
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import extract_focus_terms, rerank_candidates


_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and also|and|or|while)\s+|;\s+", re.IGNORECASE)
_CONDITION_MARKERS = (
    "exception", "exceptions", "unless", "except", "subject to",
    "approval", "approved", "eligible", "eligibility", "must", "only if",
    "provided that", "conflict", "however",
)


def decompose_question(question: str) -> list[str]:
    """Break a multi-part question into focused subqueries while keeping the original."""
    cleaned = question.strip()
    subqueries = [cleaned]
    parts = [part.strip(" ?.") for part in _CLAUSE_SPLIT_RE.split(cleaned) if len(part.strip()) >= 12]
    if len(parts) > 1:
        for part in parts:
            if part not in subqueries:
                subqueries.append(part)
    return subqueries[:4]


def _merge_candidate(
    pool: dict[str, RetrievedCandidate],
    incoming: RetrievedCandidate,
) -> None:
    cid = incoming.chunk.chunk_id
    if cid not in pool:
        pool[cid] = incoming
        return
    existing = pool[cid]
    merged_subqueries = tuple(dict.fromkeys(existing.matched_subqueries + incoming.matched_subqueries))
    pool[cid] = RetrievedCandidate(
        chunk=existing.chunk,
        bm25_score=max(existing.bm25_score, incoming.bm25_score),
        semantic_score=max(existing.semantic_score, incoming.semantic_score),
        hybrid_score=max(existing.hybrid_score, incoming.hybrid_score),
        rerank_score=max(existing.rerank_score, incoming.rerank_score),
        matched_subqueries=merged_subqueries,
    )


def _needs_exception_followup(top_candidates: list[RetrievedCandidate]) -> bool:
    for cand in top_candidates[:3]:
        low = cand.chunk.parent_section_text.lower()
        if any(marker in low for marker in _CONDITION_MARKERS):
            return True
    return False


class EvidenceInvestigator:
    """Runs multi-stage retrieval, exception follow-ups, and sufficiency checks."""

    def __init__(
        self,
        retriever: HybridRetriever,
        retrieval_top_k: int = 8,
        final_evidence_k: int = 5,
        min_rerank_score: float = 0.15,
    ) -> None:
        self.retriever = retriever
        self.retrieval_top_k = retrieval_top_k
        self.final_evidence_k = final_evidence_k
        self.min_rerank_score = min_rerank_score

    def _expand_sibling_context(
        self,
        selected: list[RetrievedCandidate],
        all_chunks: list[TextChunk],
    ) -> list[RetrievedCandidate]:
        """Include closely related sibling chunks from the same section if space permits."""
        selected_ids = {c.chunk.chunk_id for c in selected}
        expanded = list(selected)

        # Look for adjacent chunks inside the top-ranked candidate's section.
        if not selected:
            return expanded
        top = selected[0]
        for chunk in all_chunks:
            if len(expanded) >= self.final_evidence_k + 2:
                break
            if (
                chunk.doc_id == top.chunk.doc_id
                and chunk.section == top.chunk.section
                and chunk.chunk_id not in selected_ids
            ):
                selected_ids.add(chunk.chunk_id)
                expanded.append(
                    RetrievedCandidate(
                        chunk=chunk,
                        bm25_score=top.bm25_score * 0.5,
                        semantic_score=top.semantic_score * 0.5,
                        hybrid_score=top.hybrid_score * 0.5,
                        rerank_score=round(top.rerank_score * 0.65, 6),
                        matched_subqueries=("section_context_expansion",),
                    )
                )
        return expanded

    def investigate(self, question: str) -> EvidencePackage:
        """Gather, rerank, expand, and evaluate policy evidence for a question."""
        subqueries = decompose_question(question)
        candidate_pool: dict[str, RetrievedCandidate] = {}

        # Stage 1: Global hybrid retrieval across all subqueries.
        for sq in subqueries:
            hits = self.retriever.retrieve(sq, top_k=self.retrieval_top_k)
            for hit in hits:
                _merge_candidate(candidate_pool, hit)

        initial_reranked = rerank_candidates(question, list(candidate_pool.values()))

        # Stage 2: Adaptive follow-up search for exceptions, eligibility, and conditions.
        focus_terms = extract_focus_terms(question)
        if initial_reranked and focus_terms and _needs_exception_followup(initial_reranked):
            followup_query = " ".join(focus_terms[:5]) + " exception eligibility condition approval limit"
            for hit in self.retriever.retrieve(followup_query, top_k=max(4, self.retrieval_top_k // 2)):
                _merge_candidate(candidate_pool, hit)

        reranked = rerank_candidates(question, list(candidate_pool.values()))
        top_candidates = [c for c in reranked if c.rerank_score >= self.min_rerank_score][
            : self.final_evidence_k
        ]

        if not top_candidates:
            return EvidencePackage(
                question=question,
                subqueries=tuple(subqueries),
                candidates=tuple(reranked[:2]),
                status="insufficient",
                notes="No retrieved passage met the minimum evidence threshold.",
            )

        # Ensure multi-document evidence diversity when multiple docs score strongly.
        expanded = self._expand_sibling_context(
            top_candidates,
            self.retriever.vector_store.chunks,
        )

        # Check focus-term coverage across all selected evidence.
        combined_text = " ".join(c.chunk.text.lower() for c in expanded)
        covered_terms = [t for t in focus_terms if t in combined_text]
        coverage_ratio = (len(covered_terms) / len(focus_terms)) if focus_terms else 1.0

        status: EvidenceStatus = "sufficient"
        notes = ""
        if len(subqueries) > 1 and coverage_ratio < 0.5:
            status = "partial"
            notes = "Retrieved evidence covers only part of the multi-part question."
        elif top_candidates[0].rerank_score < (self.min_rerank_score * 1.4) and coverage_ratio < 0.35:
            status = "insufficient"
            notes = "Weak overlap between question focus terms and retrieved passages."

        return EvidencePackage(
            question=question,
            subqueries=tuple(subqueries),
            candidates=tuple(expanded),
            status=status,
            notes=notes,
        )

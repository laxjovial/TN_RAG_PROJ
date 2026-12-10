"""Adaptive evidence investigation across multiple queries, sections, and exceptions."""

from __future__ import annotations

import re

from app.models import EvidencePackage, EvidenceStatus, RetrievedCandidate, TextChunk
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import extract_focus_terms, rerank_candidates


_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and also|and|or|while)\s+|;\s+", re.IGNORECASE)
_QUALIFIER_MARKERS = (
    "exception", "exceptions", "unless", "except", "subject to",
    "approval", "approved", "eligible", "eligibility", "must", "only if",
    "provided that", "conflict", "however", "cannot", "not permitted",
    "prohibited", "not eligible", "restriction", "restrictions",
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


def _has_qualifying_language(candidate: RetrievedCandidate) -> bool:
    low = candidate.chunk.raw_text.lower()
    return any(marker in low for marker in _QUALIFIER_MARKERS)


class EvidenceInvestigator:
    """Runs bounded multi-stage retrieval, cross-document exception lookup, and sufficiency checks."""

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

    def _select_diverse_evidence(
        self,
        reranked: list[RetrievedCandidate],
        focus_terms: list[str],
    ) -> list[RetrievedCandidate]:
        """Select top evidence while reserving bounded room for cross-doc qualifiers/exceptions."""
        primary = [c for c in reranked if c.rerank_score >= self.min_rerank_score]
        if not primary:
            return []

        selected = list(primary[: self.final_evidence_k])
        selected_ids = {c.chunk.chunk_id for c in selected}
        primary_doc = selected[0].chunk.doc_id

        # Look for qualifying/restrictive/contradictory passages in other documents or sections
        # that share topic focus terms even if they ranked slightly below redundant primary chunks.
        qualifier_floor = self.min_rerank_score * 0.70
        secondary_qualifiers: list[RetrievedCandidate] = []
        for cand in reranked:
            if cand.chunk.chunk_id in selected_ids:
                continue
            if cand.rerank_score < qualifier_floor:
                continue
            if cand.chunk.doc_id == primary_doc and cand.chunk.section == selected[0].chunk.section:
                continue
            cand_low = cand.chunk.text.lower()
            shares_focus = any(term in cand_low for term in focus_terms) if focus_terms else True
            if shares_focus and _has_qualifying_language(cand):
                secondary_qualifiers.append(cand)

        if secondary_qualifiers and self.final_evidence_k >= 2:
            # Prefer a different document first, then different sections.
            secondary_qualifiers.sort(
                key=lambda c: (c.chunk.doc_id != primary_doc, c.rerank_score),
                reverse=True,
            )
            max_reserved = min(2, max(1, self.final_evidence_k // 3))
            for qualifier in secondary_qualifiers[:max_reserved]:
                if len(selected) < self.final_evidence_k:
                    selected.append(qualifier)
                    selected_ids.add(qualifier.chunk.chunk_id)
                else:
                    # Replace the lowest-scoring redundant primary-doc chunk (keep rank 0 intact).
                    for replace_idx in range(len(selected) - 1, 0, -1):
                        if selected[replace_idx].chunk.doc_id == primary_doc:
                            selected[replace_idx] = qualifier
                            selected_ids.add(qualifier.chunk.chunk_id)
                            break

        return selected

    def _expand_sibling_context(
        self,
        selected: list[RetrievedCandidate],
        all_chunks: list[TextChunk],
    ) -> list[RetrievedCandidate]:
        """Include closely related sibling chunks from the top sections within budget."""
        selected_ids = {c.chunk.chunk_id for c in selected}
        expanded = list(selected)
        if not selected:
            return expanded

        top_sections = list(dict.fromkeys((c.chunk.doc_id, c.chunk.section) for c in selected[:2]))
        budget = self.final_evidence_k + 2
        for doc_id, section in top_sections:
            for chunk in all_chunks:
                if len(expanded) >= budget:
                    return expanded
                if chunk.doc_id == doc_id and chunk.section == section and chunk.chunk_id not in selected_ids:
                    selected_ids.add(chunk.chunk_id)
                    base = next(c for c in selected if c.chunk.doc_id == doc_id and c.chunk.section == section)
                    expanded.append(
                        RetrievedCandidate(
                            chunk=chunk,
                            bm25_score=base.bm25_score * 0.5,
                            semantic_score=base.semantic_score * 0.5,
                            hybrid_score=base.hybrid_score * 0.5,
                            rerank_score=round(base.rerank_score * 0.65, 6),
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

        # Stage 2: Always run a bounded qualifying/exception/contradiction follow-up across the KB
        # whenever Stage 1 finds plausible domain candidates, even if primary passages lack trigger words.
        focus_terms = extract_focus_terms(question)
        if initial_reranked and focus_terms and initial_reranked[0].rerank_score >= (self.min_rerank_score * 0.75):
            followup_query = (
                " ".join(focus_terms[:5])
                + " exception condition eligibility restriction approval limit cannot unless"
            )
            followup_k = max(6, self.retrieval_top_k)
            for hit in self.retriever.retrieve(followup_query, top_k=followup_k):
                _merge_candidate(candidate_pool, hit)

        reranked = rerank_candidates(question, list(candidate_pool.values()))
        top_candidates = self._select_diverse_evidence(reranked, focus_terms)

        if not top_candidates:
            return EvidencePackage(
                question=question,
                subqueries=tuple(subqueries),
                candidates=tuple(reranked[:2]),
                status="insufficient",
                notes="No retrieved passage met the minimum evidence threshold.",
            )

        expanded = self._expand_sibling_context(
            top_candidates,
            self.retriever.vector_store.chunks,
        )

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

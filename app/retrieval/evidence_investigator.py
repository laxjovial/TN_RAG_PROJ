"""Adaptive evidence investigation across multiple queries, sections, and exceptions."""

from __future__ import annotations

import re

from app.indexing.bm25_index import tokenize_for_bm25
from app.models import EvidencePackage, EvidenceStatus, RetrievedCandidate, TextChunk
from app.query_understanding import LEAVE_TYPES, QueryUnderstanding, analyze_question
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import extract_focus_terms, rerank_candidates


_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:and also|as well as|and|or|while)\s+|;\s+",
    re.IGNORECASE,
)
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


def _focus_overlap(candidate: RetrievedCandidate, focus_terms: list[str]) -> int:
    """Count how many of the question's focus terms a passage actually contains."""
    if not focus_terms:
        return 0
    tokens = set(tokenize_for_bm25(candidate.chunk.text))
    tokens.update(tokenize_for_bm25(candidate.chunk.heading_title))
    return sum(1 for term in focus_terms if term in tokens)


def _document_title(candidate: RetrievedCandidate) -> str:
    """Recover the document title embedded in the chunk's contextual text."""
    for line in candidate.chunk.text.splitlines():
        if line.startswith("Document: "):
            return line[len("Document: ") :].strip()
    return candidate.chunk.heading_title


# Leave types that are narrower than the generic "leave" question. When the user
# asks simply "How much leave do I get?", these must not be presented as the
# default entitlement. Annual leave is the general default and is not in this set.
_SPECIFIC_LEAVE_TYPES = frozenset(LEAVE_TYPES - {"annual"})


def _title_tokens(candidate: RetrievedCandidate) -> set[str]:
    return set(tokenize_for_bm25(_document_title(candidate)))


def _is_leave_document(candidate: RetrievedCandidate) -> bool:
    return "leave" in _title_tokens(candidate)


def _is_generic_leave_document(candidate: RetrievedCandidate) -> bool:
    """True when the document is an annual/ordinary leave policy.

    Generic "leave" defaults to annual leave; parental, sick, study and similar
    documents are specific leave types and are handled separately.
    """
    tokens = _title_tokens(candidate)
    if "leave" not in tokens:
        return False
    return bool(tokens & {"annual", "holiday", "vacation", "paid"})


def _is_other_specific_leave(candidate: RetrievedCandidate) -> bool:
    tokens = _title_tokens(candidate) | set(tokenize_for_bm25(candidate.chunk.heading_title))
    return bool(tokens & _SPECIFIC_LEAVE_TYPES)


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
        """Select top evidence and append bounded cross-doc qualifiers.

        Qualifiers never displace primary evidence. A directly relevant section can share a
        document with the top-ranked passage, so treating every same-document section as
        redundant can discard the passage that actually answers the question.
        """
        primary = [c for c in reranked if c.rerank_score >= self.min_rerank_score]
        if not primary:
            return []

        selected = list(primary[: self.final_evidence_k])
        selected_ids = {c.chunk.chunk_id for c in selected}
        primary_doc = selected[0].chunk.doc_id

        # Look for qualifying/restrictive/contradictory passages in other documents or sections
        # that share topic focus terms even if they ranked slightly below the primary evidence.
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
            # Prefer a different document, then passages that actually contain the
            # question's focus terms (for example the approval clause), then score.
            secondary_qualifiers.sort(
                key=lambda c: (
                    c.chunk.doc_id != primary_doc,
                    _focus_overlap(c, focus_terms),
                    c.rerank_score,
                ),
                reverse=True,
            )
            max_reserved = min(2, max(1, self.final_evidence_k // 3))
            max_total = self.final_evidence_k + max_reserved
            for qualifier in secondary_qualifiers[:max_reserved]:
                if len(selected) >= max_total:
                    break
                selected.append(qualifier)
                selected_ids.add(qualifier.chunk.chunk_id)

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

    def investigate(
        self,
        question: str,
        understanding: QueryUnderstanding | None = None,
    ) -> EvidencePackage:
        """Gather, rerank, expand, and evaluate policy evidence for a question."""
        understanding = understanding or analyze_question(question)
        retrieval_question = understanding.retrieval_query or question
        subqueries = decompose_question(retrieval_question)
        candidate_pool: dict[str, RetrievedCandidate] = {}

        # Stage 1: Global hybrid retrieval across all subqueries.
        for sq in subqueries:
            hits = self.retriever.retrieve(sq, top_k=self.retrieval_top_k)
            for hit in hits:
                _merge_candidate(candidate_pool, hit)

        initial_reranked = rerank_candidates(retrieval_question, list(candidate_pool.values()))
        focus_terms = list(understanding.focus_terms) or extract_focus_terms(retrieval_question)

        preferred_doc_ids: tuple[str, ...] = ()
        preferred_heading_terms: tuple[str, ...] = ()

        # A bare "leave" question is ambiguous. Use the strongest retrieved leave
        # document as the likely subject, but only after retrieval has identified it
        # from the corpus. Then look for that document's entitlement/eligibility
        # headings instead of mixing unrelated leave types.
        if understanding.ambiguous_leave and initial_reranked:
            # Prefer the ordinary/annual leave document. Only if the corpus has no
            # such document fall back to the strongest leave document retrieved.
            anchor = next(
                (c for c in initial_reranked if _is_generic_leave_document(c)),
                None,
            ) or next((c for c in initial_reranked if _is_leave_document(c)), None)
            if anchor is not None:
                preferred_doc_ids = (anchor.chunk.doc_id,)
                doc_headings = {
                    c.heading_title
                    for c in self.retriever.vector_store.chunks
                    if c.doc_id == anchor.chunk.doc_id
                    and any(term in c.heading_title.lower() for term in ("entitle", "eligib"))
                }
                preferred_heading_terms = tuple(sorted(doc_headings))
                extra_query = " ".join(
                    part
                    for part in (
                        retrieval_question,
                        _document_title(anchor),
                        " ".join(preferred_heading_terms),
                    )
                    if part
                )
                for hit in self.retriever.retrieve(extra_query, top_k=self.retrieval_top_k):
                    _merge_candidate(candidate_pool, hit)

        # Stage 2: run a bounded qualifying/exception/contradiction follow-up across
        # the KB whenever Stage 1 finds plausible domain candidates. These passages
        # are kept in a separate qualifier pool so the broad follow-up query can never
        # outrank or displace evidence retrieved for the user's actual question.
        qualifier_pool: dict[str, RetrievedCandidate] = {}
        if initial_reranked and focus_terms and initial_reranked[0].rerank_score >= (self.min_rerank_score * 0.75):
            followup_query = (
                " ".join(focus_terms[:5])
                + " exception condition eligibility restriction approval limit cannot unless"
            )
            followup_k = max(6, self.retrieval_top_k)
            for hit in self.retriever.retrieve(followup_query, top_k=followup_k):
                if hit.chunk.chunk_id not in candidate_pool:
                    _merge_candidate(qualifier_pool, hit)

        primary_reranked = rerank_candidates(
            retrieval_question,
            list(candidate_pool.values()),
            preferred_doc_ids=preferred_doc_ids,
            preferred_heading_terms=preferred_heading_terms,
        )
        qualifier_reranked = (
            rerank_candidates(retrieval_question, list(qualifier_pool.values()))
            if qualifier_pool
            else []
        )

        # Keep the ambiguous leave answer focused on ordinary/annual leave: other
        # leave types share the word "leave" but are not the user's subject.
        if understanding.ambiguous_leave and preferred_doc_ids:
            preferred = preferred_doc_ids[0]
            primary_reranked = [
                cand
                for cand in primary_reranked
                if cand.chunk.doc_id == preferred or not _is_other_specific_leave(cand)
            ]
            qualifier_reranked = [
                cand
                for cand in qualifier_reranked
                if cand.chunk.doc_id == preferred or not _is_other_specific_leave(cand)
            ]

        reranked = primary_reranked + qualifier_reranked
        top_candidates = self._select_diverse_evidence(reranked, focus_terms)

        if not top_candidates:
            return EvidencePackage(
                question=retrieval_question,
                subqueries=tuple(subqueries),
                candidates=tuple(reranked[:2]),
                status="insufficient",
                notes="No retrieved passage met the minimum evidence threshold.",
            )

        expanded = self._expand_sibling_context(
            top_candidates,
            self.retriever.vector_store.chunks,
        )

        combined_tokens = set(tokenize_for_bm25(" ".join(c.chunk.text for c in expanded)))
        covered_terms = [t for t in focus_terms if t in combined_tokens]
        coverage_ratio = (len(covered_terms) / len(focus_terms)) if focus_terms else 1.0

        status: EvidenceStatus = "sufficient"
        notes = ""
        if len(subqueries) > 1 and coverage_ratio < 0.5:
            status = "partial"
            notes = "Retrieved evidence covers only part of the multi-part question."
        elif top_candidates[0].rerank_score < (self.min_rerank_score * 1.4) and coverage_ratio < 0.35:
            status = "insufficient"
            notes = "Weak overlap between question focus terms and retrieved passages."

        if understanding.ambiguous_leave:
            notes = (
                "The question uses generic 'leave'; evidence was focused on the identified "
                "leave document. Explain the available tiers and ask which applies."
            )

        return EvidencePackage(
            question=retrieval_question,
            subqueries=tuple(subqueries),
            candidates=tuple(expanded),
            status=status,
            notes=notes,
        )

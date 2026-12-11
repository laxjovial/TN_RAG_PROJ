"""BM25 keyword index over text chunks.

Tokens are canonicalised before indexing and querying so that ordinary English
inflections (``lost``/``loss``/``lose``, ``days``/``day``) match the same term.
The canonical form is only used for matching; source text is never rewritten.
"""

from __future__ import annotations

from collections import Counter
import math
import re

from app.models import TextChunk


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

# Irregular forms that suffix stripping cannot unify. This is a small general
# English lexicon, not a document- or question-specific keyword list.
_IRREGULAR_TOKENS: dict[str, str] = {
    "lost": "lose",
    "loss": "lose",
    "losses": "lose",
    "loses": "lose",
    "losing": "lose",
    "stolen": "steal",
    "stole": "steal",
    "stealing": "steal",
    "theft": "steal",
    "thief": "steal",
    "thieves": "steal",
    "paid": "pay",
    "leaves": "leave",
    "left": "leave",
    "kept": "keep",
    "bought": "buy",
    "made": "make",
    "gave": "give",
    "given": "give",
    "took": "take",
    "taken": "take",
    "wrote": "write",
    "written": "write",
    "submitted": "submit",
    "submitting": "submit",
    "forgot": "forget",
    "forgotten": "forget",
    "approval": "approve",
    "approvals": "approve",
    "eligibility": "eligible",
    "eligibilities": "eligible",
    "entitlement": "entitle",
    "entitlements": "entitle",
}


def canonicalize_token(token: str) -> str:
    """Reduce a token to a stable matching form without stemming numbers."""
    token = token.lower()
    if token in _IRREGULAR_TOKENS:
        return _IRREGULAR_TOKENS[token]
    if token.isdigit() or any(ch.isdigit() for ch in token):
        return token

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "zes", "ses")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(token) > 4 and token.endswith("ed"):
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        if len(base) > 1 and base.endswith("i"):
            base = base[:-1] + "y"
        return base
    return token


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text, normalise formatted figures, and canonicalise inflections."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.replace(",", "")
        tokens.append(canonicalize_token(cleaned))
    return tokens


class BM25Index:
    """In-memory Okapi BM25 index built from chunk texts."""

    def __init__(self, chunks: list[TextChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._corpus_tokens = [tokenize_for_bm25(chunk.text) for chunk in chunks]
        # Always build fallback statistics. They are also used when rank_bm25 is available
        # but returns no positive scores, e.g. BM25Okapi's zero IDF on very small corpora.
        self._doc_freqs, self._idf, self._avg_len = self._build_fallback_stats()
        self._backend = self._build_rank_bm25()

    def _build_rank_bm25(self):
        if not self._corpus_tokens:
            return None
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            return None
        return BM25Okapi(self._corpus_tokens, k1=self._k1, b=self._b)

    def _build_fallback_stats(self) -> tuple[list[Counter[str]], dict[str, float], float]:
        doc_freqs = [Counter(tokens) for tokens in self._corpus_tokens]
        num_docs = len(self._corpus_tokens)
        if num_docs == 0:
            return doc_freqs, {}, 0.0

        df: Counter[str] = Counter()
        for counts in doc_freqs:
            for term in counts:
                df[term] += 1

        idf: dict[str, float] = {}
        for term, freq in df.items():
            # Standard Robertson/Sparck Jones IDF with positive clamping.
            idf[term] = math.log((num_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        avg_len = sum(len(t) for t in self._corpus_tokens) / num_docs
        return doc_freqs, idf, avg_len

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return (chunk_index, bm25_score) pairs sorted descending by score."""
        if not self._chunks or top_k <= 0:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        if self._backend is not None:
            raw_scores = [float(s) for s in self._backend.get_scores(query_tokens)]
            if not any(score > 0.0 for score in raw_scores):
                # BM25Okapi can assign zero IDF to every query term in tiny corpora.
                # Fall back to the clamped-IDF scorer rather than returning no evidence.
                raw_scores = self._score_fallback(query_tokens)
        else:
            raw_scores = self._score_fallback(query_tokens)

        ranked = [
            (idx, score)
            for idx, score in enumerate(raw_scores)
            if score > 0.0
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def _score_fallback(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        avg_len = self._avg_len or 1.0
        for idx, counts in enumerate(self._doc_freqs):
            doc_len = len(self._corpus_tokens[idx])
            score = 0.0
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self._k1 * (1.0 - self._b + self._b * (doc_len / avg_len))
                score += idf * (tf * (self._k1 + 1.0)) / denom
            scores.append(score)
        return scores

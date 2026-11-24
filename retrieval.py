"""Hybrid retrieval primitives for the Upwork API RAG bot.

This module is intentionally independent of FAISS and sentence-transformers so
its ranking behaviour can be tested quickly without downloading ML models.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize prose while preserving exact API identifiers such as user_id.

    Underscore-separated pieces are also indexed, so `user_id` can match both
    an exact identifier query and a natural-language query for "user id".
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "_" in raw:
            tokens.extend(part for part in raw.split("_") if part)
    return tokens


class BM25Index:
    """Small-corpus Okapi BM25 index with no external runtime dependency."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25Index requires at least one document")
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize(doc) for doc in self.documents]
        self.lengths = [len(doc) for doc in self.tokenized]
        self.avgdl = sum(self.lengths) / len(self.lengths) or 1.0
        self.doc_freq: Counter[str] = Counter()
        for tokens in self.tokenized:
            self.doc_freq.update(set(tokens))
        self.idf = {
            term: math.log(1 + (len(self.documents) - freq + 0.5) / (freq + 0.5))
            for term, freq in self.doc_freq.items()
        }
        self.term_freqs = [Counter(tokens) for tokens in self.tokenized]

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        scores = [0.0] * len(self.documents)
        for term in query_terms:
            term_idf = self.idf.get(term)
            if term_idf is None:
                continue
            for idx, frequencies in enumerate(self.term_freqs):
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                doc_len = self.lengths[idx]
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                scores[idx] += term_idf * (tf * (self.k1 + 1)) / denominator
        return scores

    def ranked_indices(self, query: str, top_k: int) -> list[int]:
        if top_k <= 0:
            return []
        scores = self.scores(query)
        # Stable tie-break by original document order. Exclude zero-score docs.
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [i for i in ranked if scores[i] > 0][:top_k]


@dataclass(frozen=True)
class HybridResult:
    index: int
    text: str
    fused_score: float
    lexical_rank: int | None
    dense_rank: int | None
    lexical_score: float

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "fused_score": self.fused_score,
            "lexical_rank": self.lexical_rank,
            "dense_rank": self.dense_rank,
            "lexical_score": self.lexical_score,
        }


def reciprocal_rank_fusion(
    lexical_indices: Sequence[int],
    dense_indices: Sequence[int],
    *,
    rrf_k: int = 60,
) -> dict[int, float]:
    """Fuse two ranked lists using RRF; ranks are 1-based."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    fused: dict[int, float] = {}
    for ranked_list in (lexical_indices, dense_indices):
        for rank, doc_index in enumerate(ranked_list, start=1):
            fused[doc_index] = fused.get(doc_index, 0.0) + 1.0 / (rrf_k + rank)
    return fused


def hybrid_retrieve(
    query: str,
    documents: Sequence[str],
    dense_indices: Sequence[int],
    *,
    top_k: int = 3,
    lexical_candidate_k: int | None = None,
    rrf_k: int = 60,
    bm25_index: BM25Index | None = None,
) -> list[HybridResult]:
    """Combine BM25 candidates and dense-vector ranks with RRF.

    `dense_indices` must be ordered best-to-worst and refer to `documents`.
    Duplicate dense indices are ignored; invalid indices are discarded.
    """
    if top_k <= 0 or not documents:
        return []
    candidate_k = lexical_candidate_k or max(top_k * 4, top_k)
    bm25 = bm25_index or BM25Index(documents)
    lexical_indices = bm25.ranked_indices(query, candidate_k)
    valid_dense: list[int] = []
    seen_dense: set[int] = set()
    for idx in dense_indices:
        if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen_dense:
            valid_dense.append(idx)
            seen_dense.add(idx)
    fused_scores = reciprocal_rank_fusion(lexical_indices, valid_dense, rrf_k=rrf_k)
    lexical_rank = {idx: rank for rank, idx in enumerate(lexical_indices, start=1)}
    dense_rank = {idx: rank for rank, idx in enumerate(valid_dense, start=1)}
    lexical_scores = bm25.scores(query)
    ordered = sorted(fused_scores, key=lambda idx: (-fused_scores[idx], idx))[:top_k]
    return [
        HybridResult(
            index=idx,
            text=documents[idx],
            fused_score=fused_scores[idx],
            lexical_rank=lexical_rank.get(idx),
            dense_rank=dense_rank.get(idx),
            lexical_score=lexical_scores[idx],
        )
        for idx in ordered
    ]

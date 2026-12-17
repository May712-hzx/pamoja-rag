"""Sparse BM25, dense scoring and rank-fusion helpers."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.doc_lengths = np.asarray([len(t) for t in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_lengths.mean()) if self.n_docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for idx, tokens in enumerate(self.doc_tokens):
            counts = Counter(tokens)
            for token, tf in counts.items():
                self.postings[token].append((idx, tf))
                df[token] += 1
        self.df = dict(df)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }
        self.default_idf = math.log(1.0 + (self.n_docs + 0.5) / 0.5)

    def term_idf(self, token: str) -> float:
        return self.idf.get(token, self.default_idf)

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        q_tokens = tokenize(query)
        if not q_tokens:
            return scores
        for token, q_weight in Counter(q_tokens).items():
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf[token]
            for idx, tf in postings:
                dl = float(self.doc_lengths[idx])
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += q_weight * idf * tf * (self.k1 + 1.0) / max(denom, 1e-9)
        return scores

    def score_many(self, queries: list[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.n_docs), dtype=np.float32)
        return np.stack([self.score(q) for q in queries]).astype(np.float32)

    def idf_coverage(self, query: str, text: str) -> float:
        """IDF-weighted fraction of query content tokens present in text."""
        q_tokens = [t for t in tokenize(query) if t not in self.postings or self.df.get(t, 0) <= self.n_docs]
        q_content = list(dict.fromkeys(tokenize(query)))
        if not q_content:
            return 0.0
        doc_terms = set(tokenize(text))
        total = sum(self.term_idf(t) for t in q_content)
        hit = sum(self.term_idf(t) for t in q_content if t in doc_terms)
        return float(hit / max(total, 1e-9))


def zscore_rows(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    mean = scores.mean(axis=-1, keepdims=True)
    std = scores.std(axis=-1, keepdims=True)
    return (scores - mean) / np.maximum(std, 1e-6)


def minmax_rows(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    lo = scores.min(axis=-1, keepdims=True)
    hi = scores.max(axis=-1, keepdims=True)
    return (scores - lo) / np.maximum(hi - lo, 1e-6)


def rrf_from_scores(scores: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion for one or many query rows."""
    single = scores.ndim == 1
    mat = scores[None, :] if single else scores
    out = np.zeros_like(mat, dtype=np.float32)
    n = mat.shape[1]
    for i in range(mat.shape[0]):
        order = np.argsort(-mat[i], kind="stable")
        out[i, order] = 1.0 / (k + np.arange(1, n + 1, dtype=np.float32))
    return out[0] if single else out

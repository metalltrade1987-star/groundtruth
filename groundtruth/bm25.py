"""Минимальная реализация BM25 Okapi (zero-dep)."""
from __future__ import annotations

import math


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        self.df: dict[str, int] = {}
        self.avg_len = 0.0
        self.n = 0

    def fit(self, docs: list[list[str]]) -> None:
        self.docs = docs
        self.n = len(docs)
        self.avg_len = (sum(len(d) for d in docs) / self.n) if self.n else 0.0
        self.df = {}
        for d in docs:
            for tok in set(d):
                self.df[tok] = self.df.get(tok, 0) + 1

    def _idf(self, tok: str) -> float:
        df = self.df.get(tok, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        d = self.docs[doc_idx]
        if not d:
            return 0.0
        tf: dict[str, int] = {}
        for tok in d:
            tf[tok] = tf.get(tok, 0) + 1
        s = 0.0
        for tok in query_tokens:
            f = tf.get(tok, 0)
            if f:
                s += self._idf(tok) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg_len))
        return s

    def top(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        scores = [(i, self.score(query_tokens, i)) for i in range(self.n)]
        scores.sort(key=lambda x: -x[1])
        return [(i, s) for i, s in scores[:k] if s > 0]

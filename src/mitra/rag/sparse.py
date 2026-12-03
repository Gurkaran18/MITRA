"""Okapi BM25 over pre-tokenised documents (local, deterministic)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


class BM25Index:
    def __init__(self, docs: Sequence[tuple[str, Sequence[str]]], *, k1: float, b: float) -> None:
        ids = [doc_id for doc_id, _ in docs]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate document id")
        self.k1, self.b = k1, b
        self._tf = {doc_id: Counter(tokens) for doc_id, tokens in docs}
        self._len = {doc_id: len(tokens) for doc_id, tokens in docs}
        self._n = len(docs)
        self._avgdl = (sum(self._len.values()) / self._n) if self._n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf.values():
            df.update(tf.keys())
        self._idf = {t: math.log(1 + (self._n - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def __len__(self) -> int:
        return self._n

    def score(self, query_tokens: Sequence[str], doc_id: str) -> float:
        tf, dl = self._tf[doc_id], self._len[doc_id]
        total = 0.0
        for term in set(query_tokens):
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1.0))
            total += self._idf[term] * f * (self.k1 + 1) / denom
        return total

    def search(
        self, query_tokens: Sequence[str], top_n: int, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Positive-scoring documents, score descending then id ascending."""
        hits = [
            (doc_id, s)
            for doc_id in self._tf
            if (allowed is None or doc_id in allowed)
            and (s := self.score(query_tokens, doc_id)) > 0
        ]
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:top_n]

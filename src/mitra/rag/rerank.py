"""Reranker interface and a deterministic lexical baseline (cross-encoder later, §4.2.2)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mitra.rag.tokenize import tokenize


class RerankError(RuntimeError):
    """The reranker failed or returned invalid scores."""


@runtime_checkable
class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One score in [0, 1] per passage, higher is more relevant."""
        ...


class LexicalOverlapReranker:
    """Share of distinct query terms found in the passage (unigrams; prefix match >= 5 chars)."""

    @property
    def model_id(self) -> str:
        return "lexical-overlap-v1"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        terms = set(tokenize(query))
        if not terms:
            return [0.0 for _ in passages]
        out = []
        for passage in passages:
            words = set(tokenize(passage))
            hit = sum(
                1
                for t in terms
                if t in words or (len(t) >= 5 and any(w.startswith(t[:5]) for w in words))
            )
            out.append(hit / len(terms))
        return out


def safe_rerank(reranker: Reranker, query: str, passages: Sequence[str]) -> list[float]:
    """Call the reranker and validate its output; raise ``RerankError`` on any problem."""
    try:
        scores = reranker.score(query, passages)
    except RerankError:
        raise
    except Exception as exc:  # model backends raise many types; never echo inputs
        raise RerankError(f"reranker failed ({type(exc).__name__})") from None
    if len(scores) != len(passages):
        raise RerankError("reranker returned the wrong number of scores")
    if not all(isinstance(s, float | int) and math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise RerankError("reranker returned scores outside [0, 1]")
    return [float(s) for s in scores]

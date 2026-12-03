"""Retrieval metrics (ARCHITECTURE.md §4.2.4): Recall@K, MRR, nDCG@K and abstention.

Relevance is judged at **section** level (a hit is relevant if its section is in the
case's relevant set), so a section split into several chunks isn't double-counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from mitra.core.models.base import MitraModel
from mitra.rag.retriever import HybridRetriever


class EvalCase(MitraModel):
    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1, repr=False)
    relevant_sections: tuple[str, ...] = ()  # empty = unanswerable: the retriever should abstain


class CaseResult(MitraModel):
    case_id: str
    answerable: bool
    abstained: bool
    ranked_sections: tuple[str, ...]
    recall_at_k: float | None
    reciprocal_rank: float | None
    ndcg_at_k: float | None


class EvalReport(MitraModel):
    k: int
    cases: tuple[CaseResult, ...]
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    answerable_abstention_rate: float  # false abstentions
    unanswerable_abstention_rate: float  # correct abstentions


def _dedup(sections: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for s in sections:
        if s not in seen:
            seen.append(s)
    return seen


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    return next((1.0 / i for i, s in enumerate(ranked, start=1) if s in rel), 0.0)


def ndcg_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, s in enumerate(ranked[:k], start=1) if s in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(retriever: HybridRetriever, cases: Sequence[EvalCase], k: int = 5) -> EvalReport:
    results = []
    for case in cases:
        res = retriever.retrieve(case.query, top_k=k)
        ranked = _dedup([h.section_id for h in res.hits])
        answerable = bool(case.relevant_sections)
        results.append(
            CaseResult(
                case_id=case.case_id,
                answerable=answerable,
                abstained=res.abstained,
                ranked_sections=tuple(ranked),
                recall_at_k=recall_at_k(ranked, case.relevant_sections, k) if answerable else None,
                reciprocal_rank=reciprocal_rank(ranked, case.relevant_sections)
                if answerable
                else None,
                ndcg_at_k=ndcg_at_k(ranked, case.relevant_sections, k) if answerable else None,
            )
        )
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return EvalReport(
        k=k,
        cases=tuple(results),
        recall_at_k=mean([r.recall_at_k or 0.0 for r in ans]),
        mrr=mean([r.reciprocal_rank or 0.0 for r in ans]),
        ndcg_at_k=mean([r.ndcg_at_k or 0.0 for r in ans]),
        answerable_abstention_rate=mean([1.0 if r.abstained else 0.0 for r in ans]),
        unanswerable_abstention_rate=mean([1.0 if r.abstained else 0.0 for r in una]),
    )

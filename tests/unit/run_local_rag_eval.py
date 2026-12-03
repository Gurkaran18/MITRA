"""SYNTHETIC local-first RAG evaluation (offline; run manually, needs cached models).

    .venv/bin/python tests/unit/run_local_rag_eval.py

Uses ONLY the approved synthetic retrieval fixture (13 sections, in-memory synthetic reviews)
and two query sets: the original keyword-style set and a conversational chat-style set. Loads
the pinned BGE embedder and MS-MARCO cross-encoder from the local Hugging Face cache with
``local_files_only=True`` (never downloads). Results describe this tiny synthetic set only;
the real approved index is empty, so nothing here is real-corpus performance.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synthetic_rag as sr

from mitra.eval.retrieval import EvalCase, evaluate
from mitra.rag.config import SEMANTIC_CONFIG
from mitra.rag.embeddings import Embedder, HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker, Reranker
from mitra.rag.retriever import HybridRetriever, Mode

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "retrieval"


HOLDOUT = Path(__file__).resolve().parents[1] / "fixtures" / "holdout_v2" / "retrieval_queries.yaml"


UNSEEN_V3 = (
    Path(__file__).resolve().parents[1] / "fixtures" / "unseen_v3" / "retrieval_queries.yaml"
)


def conversational_cases(path: Path | None = None) -> list[EvalCase]:
    path = path or FIXTURES / "conversational_eval.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        EvalCase(case_id=c["id"], query=c["query"], relevant_sections=tuple(c["relevant"]))
        for c in data["cases"]
    ]


def build(semantic: bool) -> dict[str, Any]:
    sections, keyword_cases = sr.load_fixture()
    events, registry, auth = sr.approvals(sections), sr.registry(), sr.authorship(sections)
    embedders: dict[str, Embedder] = {"hashing": HashingEmbedder()}
    rerankers: dict[str, Reranker | None] = {"none": None, "lexical": LexicalOverlapReranker()}
    if semantic:
        from mitra.rag.semantic import (
            CrossEncoderReranker,
            EmbedderSpec,
            RerankerSpec,
            SentenceTransformerEmbedder,
        )

        embedders["semantic"] = SentenceTransformerEmbedder(EmbedderSpec(local_files_only=True))
        rerankers["cross_encoder"] = CrossEncoderReranker(RerankerSpec(local_files_only=True))
    indexes = {
        name: build_index(
            sections,
            events,
            registry,
            auth,
            embedder=e,
            label="synthetic",
            config=SEMANTIC_CONFIG if name == "semantic" else None,
        )
        for name, e in embedders.items()
    }
    return {
        "sections": sections,
        "sets": {
            "keyword": keyword_cases,
            "conversational": conversational_cases(),
            "holdout_v2": conversational_cases(HOLDOUT),
            "unseen_v3": conversational_cases(UNSEEN_V3),
        },
        "embedders": embedders,
        "rerankers": rerankers,
        "indexes": indexes,
    }


CONFIGS: list[tuple[str, str, Mode, str]] = [
    ("bm25", "hashing", "sparse", "none"),
    ("hashing_dense", "hashing", "dense", "none"),
    ("bge_dense", "semantic", "dense", "none"),
    ("hybrid_rrf_bge", "semantic", "hybrid", "none"),
    ("hybrid_rrf_bge_cross_encoder", "semantic", "hybrid", "cross_encoder"),
    ("offline_baseline_hashing_lexical", "hashing", "hybrid", "lexical"),
]
REWRITE = os.environ.get("MITRA_EVAL_REWRITE", "both")  # "off" | "on" | "both"


class _Rewriting:
    """Wraps a retriever so every query goes through rag.query_rewrite first."""

    def __init__(self, inner: HybridRetriever) -> None:
        self.inner = inner
        self.index = inner.index

    def retrieve(self, query: str, **kw: Any) -> Any:
        from mitra.rag.query_rewrite import rewrite_query

        return self.inner.retrieve(rewrite_query(query).expanded, **kw)


def run(semantic: bool = True) -> dict[str, Any]:
    env = build(semantic)
    out: dict[str, Any] = {}
    for set_name, cases in env["sets"].items():
        variants = {"off": [False], "on": [True], "both": [False, True]}[REWRITE]
        for (label, emb, mode, rr), rw in [(c, v) for c in CONFIGS for v in variants]:
            if emb not in env["indexes"] or rr not in env["rerankers"]:
                continue
            base = HybridRetriever(
                env["indexes"][emb], env["embedders"][emb], env["rerankers"][rr], mode=mode
            )
            retriever: Any = _Rewriting(base) if rw else base
            label = f"{label}+rewrite" if rw else label
            r5 = evaluate(retriever, cases, k=5)
            r1 = evaluate(retriever, cases, k=1)
            times = []
            for c in cases:
                t = time.perf_counter()
                retriever.retrieve(c.query)
                times.append((time.perf_counter() - t) * 1000)
            out[f"{set_name}/{label}"] = {
                "R@1": round(r1.recall_at_k, 3),
                "R@5": round(r5.recall_at_k, 3),
                "MRR": round(r5.mrr, 3),
                "nDCG@5": round(r5.ndcg_at_k, 3),
                "false_abstain": round(r5.answerable_abstention_rate, 3),
                "correct_abstain": round(r5.unanswerable_abstention_rate, 3),
                "ms_p50": round(statistics.median(times), 1),
                "misses": [c.case_id for c in r5.cases if c.answerable and not c.recall_at_k],
                "answered_unanswerable": [
                    c.case_id for c in r5.cases if not c.answerable and not c.abstained
                ],
            }
    if semantic:
        out["cross_encoder_scores"] = cross_encoder_scores(env)
    return out


def cross_encoder_scores(env: dict[str, Any]) -> dict[str, Any]:
    """Sigmoid scores of the cross-encoder for relevant vs non-relevant (query, section) pairs."""
    ce = env["rerankers"]["cross_encoder"]
    texts = {s.section_id: s.text for s in env["sections"]}
    result: dict[str, Any] = {"threshold": ce.threshold}
    for set_name, cases in env["sets"].items():
        rel: list[float] = []
        non: list[float] = []
        for c in cases:
            scores = ce.score(c.query, list(texts.values()))
            for sid, sc in zip(texts, scores, strict=True):
                (rel if sid in c.relevant_sections else non).append(sc)
        result[set_name] = {
            "relevant_median": round(statistics.median(rel), 3),
            "relevant_below_threshold": round(sum(s < ce.threshold for s in rel) / len(rel), 3),
            "nonrelevant_median": round(statistics.median(non), 4),
            "nonrelevant_above_threshold": round(sum(s >= ce.threshold for s in non) / len(non), 3),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

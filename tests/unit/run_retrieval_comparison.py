"""SYNTHETIC retrieval comparison (not a test; run manually).

    .venv/bin/python tests/unit/run_retrieval_comparison.py

Builds synthetic indexes in memory (synthetic sections, synthetic in-memory reviews)
and compares retrieval configurations on tests/fixtures/retrieval/synthetic_eval.yaml.
Scores describe this small synthetic set only, not real-world performance.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synthetic_rag as sr

from mitra.eval.retrieval import EvalCase, evaluate
from mitra.rag.config import SEMANTIC_CONFIG
from mitra.rag.embeddings import Embedder, HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker, Reranker
from mitra.rag.retriever import HybridRetriever, Mode


def run() -> None:
    sections, cases = sr.load_fixture()
    events, registry, auth = sr.approvals(sections), sr.registry(), sr.authorship(sections)
    hashing = HashingEmbedder()
    embedders: dict[str, Embedder] = {"hashing": hashing}
    rerankers: dict[str, Reranker | None] = {"none": None, "lexical": LexicalOverlapReranker()}
    try:
        from mitra.rag.semantic import CrossEncoderReranker, SentenceTransformerEmbedder

        t = time.perf_counter()
        embedders["semantic"] = SentenceTransformerEmbedder()
        rerankers["cross_encoder"] = CrossEncoderReranker()
        print(f"model load: {time.perf_counter() - t:.2f}s")
    except Exception as exc:  # report and continue offline
        print(f"semantic models unavailable: {type(exc).__name__}")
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
    configs: list[tuple[str, str, Mode, str]] = [
        ("BM25 only", "hashing", "sparse", "none"),
        ("Hashing dense", "hashing", "dense", "none"),
        ("Semantic dense", "semantic", "dense", "none"),
        ("Hybrid (BM25 + semantic)", "semantic", "hybrid", "none"),
        ("Hybrid + cross-encoder", "semantic", "hybrid", "cross_encoder"),
        ("Offline baseline: hybrid hashing + lexical", "hashing", "hybrid", "lexical"),
    ]
    answerable = [c for c in cases if c.relevant_sections]
    print(f"{len(sections)} sections, {len(cases)} queries ({len(answerable)} answerable)\n")
    print(
        "| Config | R@1 | R@3 | R@5 | MRR | nDCG@5 | false abstain | correct abstain "
        "| ms/query (p50 / p95) |"
    )
    print("|" + "---|" * 9)
    for label, emb, mode, rr in configs:
        if emb not in indexes or rr not in rerankers:
            print(f"| {label} | unavailable |")
            continue
        retriever = HybridRetriever(indexes[emb], embedders[emb], rerankers[rr], mode=mode)
        reports = {k: evaluate(retriever, cases, k=k) for k in (1, 3, 5)}
        latencies = _latency(retriever, cases)
        r5 = reports[5]
        print(
            f"| {label} | {reports[1].recall_at_k:.2f} | {reports[3].recall_at_k:.2f} | "
            f"{r5.recall_at_k:.2f} | {r5.mrr:.2f} | {r5.ndcg_at_k:.2f} | "
            f"{r5.answerable_abstention_rate:.2f} | {r5.unanswerable_abstention_rate:.2f} | "
            f"{statistics.median(latencies):.1f} / {_p95(latencies):.1f} |"
        )
        missed = [c.case_id for c in r5.cases if c.answerable and not c.recall_at_k]
        leaked = [c.case_id for c in r5.cases if not c.answerable and not c.abstained]
        print(f"|   misses: {missed or '-'}; answered unanswerable: {leaked or '-'} |")


def _latency(retriever: HybridRetriever, cases: list[EvalCase]) -> list[float]:
    retriever.retrieve(cases[0].query)  # warm-up
    out = []
    for case in cases:
        t = time.perf_counter()
        retriever.retrieve(case.query)
        out.append((time.perf_counter() - t) * 1000)
    return out


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


if __name__ == "__main__":
    run()

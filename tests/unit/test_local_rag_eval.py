"""Local-first RAG checks on the approved SYNTHETIC fixture (no network, no downloads).

Always runs: provenance preservation through retrieval -> evidence, abstention consistency,
and the shape of the conversational query set. With the pinned models cached locally
(``semantic_model``): the BGE + cross-encoder configurations run end to end from the cache,
and the documented weakness on conversational queries is re-checked so the docs stay true.
"""

from __future__ import annotations

import os

import pytest
import run_local_rag_eval as rag
import synthetic_rag as sr

from mitra.rag.adapter import to_evidence
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever


def _baseline() -> tuple[HybridRetriever, dict[str, object]]:
    secs = sr.load_fixture()[0]
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=HashingEmbedder(),
        label="synthetic",
    )
    return HybridRetriever(index, HashingEmbedder(), LexicalOverlapReranker()), index.chunks


def _queries() -> list[str]:
    return [c.query for c in sr.load_fixture()[1] + rag.conversational_cases()]


def test_conversational_set_shape() -> None:
    cases = rag.conversational_cases()
    known = {s.section_id for s in sr.load_fixture()[0]}
    assert len(cases) >= 25
    assert any(not c.relevant_sections for c in cases)
    assert all(set(c.relevant_sections) <= known for c in cases)


@pytest.mark.parametrize("mode", ["sparse", "dense", "hybrid"])
def test_provenance_is_preserved_into_evidence(mode: str) -> None:
    retriever, chunks = _baseline()
    retriever = HybridRetriever(retriever.index, HashingEmbedder(), retriever.reranker, mode=mode)  # type: ignore[arg-type]
    for query in _queries():
        result = retriever.retrieve(query)
        evidence = to_evidence(result)
        assert evidence.abstained == (not result.hits)
        assert evidence.index_label == "synthetic"
        for hit, item in zip(result.hits, evidence.items, strict=True):
            chunk = chunks[hit.chunk_id]
            assert (hit.text, hit.section_id, hit.source_id) == (
                chunk.text,  # type: ignore[attr-defined]
                chunk.section_id,  # type: ignore[attr-defined]
                chunk.source_id,  # type: ignore[attr-defined]
            )
            assert hit.chunk_sha256 == chunk.chunk_sha256  # type: ignore[attr-defined]
            assert hit.citation == chunk.citation  # type: ignore[attr-defined]
            assert (item.chunk_id, item.section_id, item.text) == (
                hit.chunk_id,
                hit.section_id,
                hit.text,
            )
            assert item.citation.url == str(hit.citation.url)
            assert item.locator  # locator survives the adapter


def _models_cached() -> bool:
    home = os.path.expanduser("~/.cache/huggingface/hub")
    return all(
        os.path.isdir(os.path.join(home, d))
        for d in ("models--BAAI--bge-small-en-v1.5", "models--cross-encoder--ms-marco-MiniLM-L6-v2")
    )


@pytest.mark.semantic_model
@pytest.mark.skipif(not _models_cached(), reason="pinned models not in the local cache")
def test_local_semantic_stack_runs_from_cache_and_documented_gap_holds() -> None:
    report = rag.run(semantic=True)
    for set_name in ("keyword", "conversational"):
        for label, *_ in rag.CONFIGS:
            row = report[f"{set_name}/{label}"]
            assert 0.0 <= row["R@5"] <= 1.0
    prod = "hybrid_rrf_bge_cross_encoder"
    # Documented in docs/independent_evaluation.md: thresholds calibrated on keyword queries
    # abstain on most answerable conversational queries. If this changes, update the docs.
    assert report[f"conversational/{prod}"]["false_abstain"] > 0.4
    assert report[f"keyword/{prod}"]["false_abstain"] < 0.3
    ce = report["cross_encoder_scores"]
    assert ce["conversational"]["relevant_below_threshold"] > 0.5

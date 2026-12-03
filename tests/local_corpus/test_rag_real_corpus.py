"""The real corpus has no approvals, so the real retrieval index must be empty (no writes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mitra.ingestion.acquisition import AcquisitionError
from mitra.ingestion.review_cli import Paths, extract_cleared_sections
from mitra.ingestion.reviewers import load_reviewers
from mitra.ingestion.rule_authorship import load_authorship
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]


def test_real_index_is_empty_and_retrieval_abstains() -> None:
    paths = Paths(REPO)
    try:
        bundles = extract_cleared_sections(paths)
    except AcquisitionError as exc:
        pytest.skip(f"local corpus unavailable: {exc}")
    # No review log exists yet, so there are no review events (none are invented here).
    assert not paths.review_log.exists()
    embedder = HashingEmbedder()
    index = build_index(
        [b.section for b in bundles],
        [],
        load_reviewers(paths.reviewers),
        load_authorship(paths.authorship_log, paths.authorship_head),
        embedder=embedder,
        label="real",
    )
    assert len(index) == 0
    assert index.manifest.counts["sections"] == 16
    result = HybridRetriever(index, embedder, LexicalOverlapReranker()).retrieve("mindfulness")
    assert (result.abstained, result.abstain_reason) == (True, "empty_index")

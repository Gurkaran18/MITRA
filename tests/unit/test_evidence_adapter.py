"""RagResult -> EvidenceSet adapter and the revised evidence contract (synthetic data)."""

from __future__ import annotations

import pytest
import synthetic_rag as sr
from pydantic import ValidationError

from mitra.core.models.evidence import EvidenceSet, no_evidence
from mitra.rag.adapter import to_evidence
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever

EMB = HashingEmbedder()
SECS = sr.load_fixture()[0]
INDEX = build_index(
    SECS, sr.approvals(SECS), sr.registry(), sr.authorship(SECS), embedder=EMB, label="synthetic"
)
RETRIEVER = HybridRetriever(INDEX, EMB, LexicalOverlapReranker())


def test_citations_and_locators_copied_verbatim() -> None:
    result = RETRIEVER.retrieve("thought record automatic thoughts")
    evidence = to_evidence(result)
    assert [i.chunk_id for i in evidence.items] == [h.chunk_id for h in result.hits]
    for item, hit in zip(evidence.items, result.hits, strict=True):
        assert item.citation.publisher == hit.citation.publisher
        assert item.citation.url == str(hit.citation.url)
        assert item.citation.attribution == hit.citation.attribution
        assert item.locator["kind"] == hit.locator.kind
        assert item.text == hit.text
        assert item.rerank_score == hit.rerank_score
    assert (evidence.index_label, evidence.abstained) == ("synthetic", False)


def test_abstention_carried_over() -> None:
    evidence = to_evidence(RETRIEVER.retrieve("recipe for banana bread"))
    assert evidence.abstained
    assert evidence.items == ()
    assert evidence.abstain_reason in {"below_threshold", "no_candidates"}


def test_no_invented_fields() -> None:
    fields = set(EvidenceSet.model_fields) | set(
        to_evidence(RETRIEVER.retrieve("box breathing")).items[0].model_fields
    )
    assert not fields & {"modality", "chunk_type", "calibrated_prob", "probability"}


def test_invariants() -> None:
    assert no_evidence("x").abstained
    with pytest.raises(ValidationError, match="abstain_reason"):
        EvidenceSet(abstained=True, index_label="none")
    with pytest.raises(ValidationError, match="abstained"):
        EvidenceSet(abstained=False, index_label="none")

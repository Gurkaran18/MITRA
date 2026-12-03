"""LangChain retriever adapter: provenance round-trip and abstention."""

from __future__ import annotations

import synthetic_rag as sr
from langchain_core.retrievers import BaseRetriever

from mitra.rag.adapter import to_evidence
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.langchain_retriever import MitraEvidenceRetriever, retrieve_evidence
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever

SECS = sr.load_fixture()[0]
INDEX = build_index(
    SECS,
    sr.approvals(SECS),
    sr.registry(),
    sr.authorship(SECS),
    embedder=HashingEmbedder(),
    label="synthetic",
)
RETRIEVER = HybridRetriever(INDEX, HashingEmbedder(), LexicalOverlapReranker())


def test_is_a_langchain_retriever_returning_documents_with_provenance() -> None:
    lc = MitraEvidenceRetriever(retriever=RETRIEVER, top_k=3)
    assert isinstance(lc, BaseRetriever)
    docs = lc.invoke("how do I do box breathing")
    assert docs
    first = docs[0]
    chunk = INDEX.chunks[first.metadata["chunk_id"]]
    assert first.page_content == chunk.text
    assert first.metadata["evidence"]["citation"]["url"] == str(chunk.citation.url)


def test_lossless_round_trip_to_evidence() -> None:
    query = "CBT worksheet for automatic thoughts"
    direct = to_evidence(RETRIEVER.retrieve(query, top_k=3))
    via_langchain = retrieve_evidence(RETRIEVER, query, top_k=3)
    assert via_langchain == direct


def test_abstention_reason_is_preserved() -> None:
    evidence = retrieve_evidence(RETRIEVER, "best pizza toppings", top_k=3)
    direct = to_evidence(RETRIEVER.retrieve("best pizza toppings", top_k=3))
    assert evidence.abstained
    assert evidence.abstain_reason == direct.abstain_reason

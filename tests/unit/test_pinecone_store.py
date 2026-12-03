"""Pinecone adapter with a deterministic fake Pinecone index (no network, no key)."""

from __future__ import annotations

import math
import time
from typing import Any

import pytest
import synthetic_rag as sr

from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.pinecone_store import (
    PineconeSettings,
    PineconeVectorStore,
    VectorStoreError,
    check_namespace,
    make_pinecone_store_factory,
)
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever

DEMO = PineconeSettings(index_name="mitra", namespace="mitra-synthetic-demo", timeout_s=0.5)


class FakeIndex:
    """Mimics ``pinecone.Index``: namespaces, upsert, query with metadata filters, delete."""

    def __init__(self, dimension: int = 512, delay: float = 0.0, fail: bool = False) -> None:
        self.dimension, self.delay, self.fail = dimension, delay, fail
        self.data: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_calls = 0

    def _maybe_fail(self) -> None:
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise ConnectionError("pinecone down")

    def describe_index_stats(self) -> dict[str, Any]:
        self._maybe_fail()
        return {
            "dimension": self.dimension,
            "namespaces": {k: len(v) for k, v in self.data.items()},
        }

    def upsert(self, vectors: list[dict[str, Any]], namespace: str) -> dict[str, int]:
        self._maybe_fail()
        self.upsert_calls += 1
        ns = self.data.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = v
        return {"upserted_count": len(vectors)}

    def query(
        self, vector: list[float], top_k: int, namespace: str, filter: Any = None, **_: Any
    ) -> dict[str, Any]:
        self._maybe_fail()
        ns = self.data.get(namespace, {})

        def ok(meta: dict[str, Any]) -> bool:
            for key, cond in (filter or {}).items():
                if isinstance(cond, dict) and "$in" in cond:
                    if meta.get(key) not in cond["$in"]:
                        return False
                elif meta.get(key) != cond:
                    return False
            return True

        def cos(a: list[float], b: list[float]) -> float:
            na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
            return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb or 1)

        matches = [
            {"id": vid, "score": cos(vector, v["values"])}
            for vid, v in ns.items()
            if ok(v["metadata"])
        ]
        matches.sort(key=lambda m: -m["score"])
        return {"matches": matches[:top_k]}

    def delete(
        self, ids: list[str] | None = None, namespace: str = "", delete_all: bool = False
    ) -> None:
        self._maybe_fail()
        if delete_all:
            self.data.pop(namespace, None)
        else:
            for i in ids or []:
                self.data.get(namespace, {}).pop(i, None)


def _index(factory: Any) -> Any:
    secs = sr.load_fixture()[0]
    return build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=HashingEmbedder(),
        label="synthetic",
        store_factory=factory,
    )


def test_namespace_isolation_rules() -> None:
    check_namespace("mitra-synthetic-demo", "synthetic")
    check_namespace("mitra-real", "real")
    with pytest.raises(VectorStoreError):
        check_namespace("mitra-real", "synthetic")
    with pytest.raises(VectorStoreError):
        check_namespace("mitra-synthetic-demo", "real")


def test_dimension_validated_against_index() -> None:
    with pytest.raises(VectorStoreError, match="dimension"):
        PineconeVectorStore(FakeIndex(dimension=384), 512, DEMO, label="synthetic")


def test_build_index_upserts_vectors_with_provenance_metadata() -> None:
    fake = FakeIndex()
    index = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    stored = fake.data["mitra-synthetic-demo"]
    assert set(stored) == set(index.chunks)
    for cid, record in stored.items():
        meta = record["metadata"]
        chunk = index.chunks[cid]
        assert meta["chunk_id"] == cid
        assert (meta["section_id"], meta["source_id"]) == (chunk.section_id, chunk.source_id)
        assert meta["chunk_sha256"] == chunk.chunk_sha256
        assert meta["citation_url"] == str(chunk.citation.url)
        assert meta["index_label"] == "synthetic"
        assert "text" not in meta  # chunk text never leaves MITRA
    assert "mitra-real" not in fake.data


def test_hybrid_retrieval_over_pinecone_matches_in_memory() -> None:
    fake = FakeIndex()
    remote = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    local = _index(None or __import__("mitra.rag.vector_store", fromlist=["x"]).InMemoryVectorStore)
    emb, rr = HashingEmbedder(), LexicalOverlapReranker()
    for q in (
        "how do I do box breathing",
        "CBT worksheet for automatic thoughts",
        "pizza toppings",
    ):
        a = HybridRetriever(remote, emb, rr).retrieve(q)
        b = HybridRetriever(local, emb, rr).retrieve(q)
        assert [h.chunk_id for h in a.hits] == [h.chunk_id for h in b.hits]
        assert a.abstained == b.abstained


def test_query_filters_allowed_ids_and_metadata() -> None:
    fake = FakeIndex()
    index = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    store = index.vectors
    vec = HashingEmbedder().embed(["breathing"])[0]
    some = set(list(index.chunks)[:2])
    hits = store.query(vec, 10, allowed=some)
    assert {h[0] for h in hits} <= some
    assert store.query(vec, 10, allowed=set()) == []
    source = next(iter(index.chunks.values())).source_id
    hits = store.query(vec, 10, metadata_filter={"source_id": source})  # type: ignore[call-arg]
    assert all(index.chunks[h[0]].source_id == source for h in hits)


def test_ids_unknown_to_the_approved_index_are_dropped() -> None:
    fake = FakeIndex()
    index = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    any_vec = next(iter(fake.data["mitra-synthetic-demo"].values()))["values"]
    fake.data["mitra-synthetic-demo"]["stale#x/c000"] = {
        "id": "stale#x/c000",
        "values": any_vec,
        "metadata": {"chunk_id": "stale#x/c000"},
    }
    result = HybridRetriever(index, HashingEmbedder(), LexicalOverlapReranker()).retrieve(
        "box breathing"
    )
    assert all(h.chunk_id in index.chunks for h in result.hits)


def test_delete_and_delete_namespace() -> None:
    fake = FakeIndex()
    index = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    store = index.vectors
    first = next(iter(index.chunks))
    store.delete([first])  # type: ignore[attr-defined]
    assert first not in fake.data["mitra-synthetic-demo"]
    store.delete_namespace()  # type: ignore[attr-defined]
    assert "mitra-synthetic-demo" not in fake.data
    assert len(store) == 0


def test_timeout_and_errors_become_vector_store_errors() -> None:
    with pytest.raises(VectorStoreError, match="timeout"):
        PineconeVectorStore(FakeIndex(delay=1.0), 512, DEMO, label="synthetic")
    with pytest.raises(VectorStoreError, match="ConnectionError"):
        PineconeVectorStore(FakeIndex(fail=True), 512, DEMO, label="synthetic")


def test_outage_after_build_falls_back_to_bm25() -> None:
    fake = FakeIndex()
    index = _index(make_pinecone_store_factory(DEMO, "synthetic", index=fake))
    fake.fail = True
    result = HybridRetriever(index, HashingEmbedder(), LexicalOverlapReranker()).retrieve(
        "how do I do box breathing"
    )
    assert result.hits  # BM25 still serves approved chunks
    assert result.hits[0].section_id == "synthetic-wellness#box-breathing"


def test_missing_api_key_never_calls_out() -> None:
    factory = make_pinecone_store_factory(DEMO, "synthetic")
    with pytest.raises(VectorStoreError, match="PINECONE_API_KEY"):
        factory(512)


def test_upsert_batches() -> None:
    fake = FakeIndex(dimension=4)
    store = PineconeVectorStore(fake, 4, DEMO, label="synthetic")
    store.upsert([(f"synthetic-x#a/c{i:03d}", (1.0, 0.0, 0.0, float(i))) for i in range(250)])
    assert fake.upsert_calls == 3
    assert len(store) == 250

"""Semantic embedder / cross-encoder adapters. Fake models run offline; one optional real check."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Sequence
from typing import Any

import pytest
import synthetic_rag as sr

from mitra.rag import semantic
from mitra.rag.embeddings import EmbeddingError, HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import RerankError
from mitra.rag.retriever import HybridRetriever
from mitra.rag.semantic import (
    CrossEncoderReranker,
    EmbedderSpec,
    ModelLoadError,
    RerankerSpec,
    SentenceTransformerEmbedder,
)

REV = "0" * 40


class FakeST:
    def __init__(self, dim: int = 8, *, fail: bool = False, bad_shape: bool = False) -> None:
        self.dim, self.fail, self.bad_shape = dim, fail, bad_shape
        self.calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: list[str], **_kw: Any) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("cuda out of memory with secret text")
        n = self.dim - 1 if self.bad_shape else self.dim
        return [[float(len(t) % 7 + i) / 10 for i in range(n)] for t in texts]


class FakeCE:
    def __init__(self, logits: Sequence[float] | None = None, *, fail: bool = False) -> None:
        self.logits, self.fail = logits, fail

    def predict(self, pairs: list[tuple[str, str]], **_kw: Any) -> list[float]:
        if self.fail:
            raise RuntimeError("boom")
        return list(self.logits) if self.logits is not None else [0.0 for _ in pairs]


def loader(model: Any) -> Any:
    return lambda *_args: model


def spec(dim: int = 8) -> EmbedderSpec:
    return EmbedderSpec(model_name="fake/model", revision=REV, expected_dim=dim)


class TestEmbedder:
    def test_identity_and_dimension(self) -> None:
        e = SentenceTransformerEmbedder(spec(), loader=loader(FakeST()))
        assert e.model_id == "st:fake/model@000000000000:d8"
        assert e.dim == 8
        assert len(e.embed(["a", "bb"])) == 2
        assert e.embed([]) == []

    def test_dimension_mismatch_refused(self) -> None:
        with pytest.raises(ModelLoadError, match="dimension"):
            SentenceTransformerEmbedder(spec(16), loader=loader(FakeST(dim=8)))

    def test_inference_failure_is_safe(self) -> None:
        e = SentenceTransformerEmbedder(spec(), loader=loader(FakeST(fail=True)))
        with pytest.raises(EmbeddingError) as info:
            e.embed(["x"])
        assert "secret" not in str(info.value)

    def test_bad_shape_refused(self) -> None:
        e = SentenceTransformerEmbedder(spec(), loader=loader(FakeST(bad_shape=True)))
        with pytest.raises(EmbeddingError, match="shape"):
            e.embed(["x"])

    def test_revision_must_be_pinned(self) -> None:
        with pytest.raises(ValueError, match="revision"):
            EmbedderSpec(revision="main")

    def test_load_failure_raises_model_load_error(self) -> None:
        def broken(*_a: Any) -> Any:
            raise ModelLoadError("embedding model failed to load (OSError)")

        with pytest.raises(ModelLoadError):
            SentenceTransformerEmbedder(spec(), loader=broken)

    def test_models_loaded_once_per_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        semantic.clear_model_cache()
        loads: list[str] = []

        class Module:
            class SentenceTransformer(FakeST):
                def __init__(self, name: str, **_kw: Any) -> None:
                    loads.append(name)
                    super().__init__()

        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", Module)
        for _ in range(3):
            SentenceTransformerEmbedder(spec())
        assert loads == ["fake/model"]
        semantic.clear_model_cache()

    def test_index_and_query_embedder_must_match(self) -> None:
        secs = sr.load_fixture()[0][:2]
        fake = SentenceTransformerEmbedder(spec(), loader=loader(FakeST()))
        index = build_index(
            secs,
            sr.approvals(secs),
            sr.registry(),
            sr.authorship(secs),
            embedder=fake,
            label="synthetic",
        )
        with pytest.raises(ValueError, match="embedder"):
            HybridRetriever(index, HashingEmbedder(), None)
        other = SentenceTransformerEmbedder(
            spec().model_copy(update={"revision": "1" * 40}), loader=loader(FakeST())
        )
        with pytest.raises(ValueError, match="embedder"):
            HybridRetriever(index, other, None)

    def test_embedding_failure_at_query_time_abstains(self) -> None:
        secs = sr.load_fixture()[0][:2]
        model = FakeST()
        e = SentenceTransformerEmbedder(spec(), loader=loader(model))
        index = build_index(
            secs,
            sr.approvals(secs),
            sr.registry(),
            sr.authorship(secs),
            embedder=e,
            label="synthetic",
        )
        model.fail = True
        result = HybridRetriever(index, e, None).retrieve("box breathing")
        assert (result.abstained, result.abstain_reason) == (True, "embedding_failed")


class TestCrossEncoder:
    def test_sigmoid_scores_and_identity(self) -> None:
        r = CrossEncoderReranker(
            RerankerSpec(model_name="fake/ce", revision=REV),
            loader=loader(FakeCE([0.0, 10.0, -10.0])),
        )
        scores = r.score("q", ["a", "b", "c"])
        assert scores[0] == 0.5
        assert scores[1] > 0.99
        assert scores[2] < 0.01
        assert r.model_id == "ce:fake/ce@000000000000"
        assert r.threshold == RerankerSpec().threshold

    @pytest.mark.parametrize(
        "model", [FakeCE(fail=True), FakeCE([float("nan")]), FakeCE([1.0, 2.0])]
    )
    def test_invalid_output_raises(self, model: FakeCE) -> None:
        r = CrossEncoderReranker(
            RerankerSpec(model_name="fake/ce", revision=REV), loader=loader(model)
        )
        with pytest.raises(RerankError):
            r.score("q", ["only one"])

    def test_retriever_falls_back_when_cross_encoder_fails(self) -> None:
        r = CrossEncoderReranker(
            RerankerSpec(model_name="fake/ce", revision=REV), loader=loader(FakeCE(fail=True))
        )
        secs = sr.load_fixture()[0]
        emb = HashingEmbedder()
        index = build_index(
            secs,
            sr.approvals(secs),
            sr.registry(),
            sr.authorship(secs),
            embedder=emb,
            label="synthetic",
        )
        result = HybridRetriever(index, emb, r).retrieve("box breathing count four")
        assert result.reranker_fallback
        assert result.hits[0].section_id == "synthetic-wellness#box-breathing"


def _models_cached() -> bool:
    if importlib.util.find_spec("sentence_transformers") is None:
        return False
    home = os.path.expanduser("~/.cache/huggingface/hub")
    return all(
        os.path.isdir(os.path.join(home, d))
        for d in ("models--BAAI--bge-small-en-v1.5", "models--cross-encoder--ms-marco-MiniLM-L6-v2")
    )


@pytest.mark.semantic_model
@pytest.mark.skipif(not _models_cached(), reason="pinned models not downloaded")
def test_real_pinned_models_end_to_end() -> None:
    """Optional: real models, loaded from the local cache only (no network)."""
    emb = SentenceTransformerEmbedder(EmbedderSpec(local_files_only=True))
    ce = CrossEncoderReranker(RerankerSpec(local_files_only=True))
    assert emb.dim == 384
    secs, _ = sr.load_fixture()
    from mitra.rag.config import SEMANTIC_CONFIG

    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=emb,
        label="synthetic",
        config=SEMANTIC_CONFIG,
    )
    r = HybridRetriever(index, emb, ce)
    assert (
        r.retrieve("how do I do box breathing").hits[0].section_id
        == "synthetic-wellness#box-breathing"
    )
    assert r.retrieve("recipe for banana bread").abstained

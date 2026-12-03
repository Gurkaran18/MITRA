"""Pre-launch fixes: blank keys, offline 'local' safety, RAG status, Pinecone readiness."""

from __future__ import annotations

import os
from typing import Any

import pytest
import synthetic_rag as sr
from fastapi.testclient import TestClient
from test_pinecone_smoke_script import Clock, LaggingIndex
from test_pinecone_store import FakeIndex

from mitra.api.app import _safety_summary, create_app
from mitra.api.rag_service import RagService, wait_for_vectors
from mitra.core.models.safety import SignalSource
from mitra.core.settings import Settings
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.pinecone_store import PineconeSettings, make_pinecone_store_factory
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever
from mitra.safety import factory as safety_factory
from mitra.safety.gate import Route, evaluate_input
from mitra.safety.providers import CheckOutcome
from mitra.safety.templates import load_templates

EMB = HashingEmbedder(dim=384)
DEMO = PineconeSettings(index_name="mitra-demo", namespace="mitra-synthetic-demo")

# ---------------- 1. blank API keys ----------------


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_blank_keys_are_unset(value: str) -> None:
    s = Settings(openai_api_key=value, pinecone_api_key=value)
    assert s.openai_api_key is None
    assert s.pinecone_api_key is None


def test_blank_key_from_environment_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MITRA_OPENAI_API_KEY", "")
    assert Settings().openai_api_key is None


def test_real_looking_key_is_kept_secret() -> None:
    s = Settings(openai_api_key="test-not-a-real-key")
    assert s.openai_api_key is not None
    assert "test-not-a-real-key" not in repr(s)


def test_production_still_requires_keys() -> None:
    with pytest.raises(ValueError, match="MITRA_OPENAI_API_KEY"):
        Settings(environment="production", openai_api_key="", pinecone_api_key="x")


# ---------------- 2. 'local' safety mode is offline ----------------


class StubClassifier:
    """Stands in for the cached sentinet classifier (local inference only)."""

    source = SignalSource.CLASSIFIER

    def __init__(self, spec: Any = None) -> None:
        self.spec = spec

    def run(self, text: str) -> CheckOutcome:
        return CheckOutcome(self.source, "ok", "none", 0.01, 0.9)


@pytest.fixture
def stub_classifier(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    built: list[Any] = []

    def make(spec: Any) -> StubClassifier:
        c = StubClassifier(spec)
        built.append(c)
        return c

    monkeypatch.setattr(safety_factory, "LocalCrisisClassifier", make)
    return built


@pytest.mark.parametrize("key", [None, "", "  "])
def test_local_mode_without_key_uses_only_local_checks(
    key: str | None, stub_classifier: list[Any]
) -> None:
    settings = Settings(safety_mode="local", openai_api_key=key, rag_models_offline=True)
    checks = safety_factory.build_safety_checks(settings)
    assert checks.moderation is None
    assert {c.source.value for c in checks.configured()} == {"lexicon", "classifier"}
    assert stub_classifier[0].spec.local_files_only is True  # cache only, no Hub access
    summary = _safety_summary("local", checks)
    assert summary["hosted_calls"] is False
    # runs end to end with outbound network blocked (tests/conftest.py)
    result = evaluate_input("tips to relax?", load_templates(), "local", checks)
    assert result.route is Route.PROCEED


def test_local_mode_with_a_real_looking_key_still_makes_no_hosted_calls(
    stub_classifier: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_moderation(*_a: Any, **_k: Any) -> None:
        raise AssertionError("local mode must never build OpenAI moderation")

    monkeypatch.setattr(safety_factory, "OpenAIModerationCheck", no_moderation)
    checks = safety_factory.build_safety_checks(
        Settings(safety_mode="local", openai_api_key="sk-test-not-a-real-key-0123456789")
    )
    assert checks.moderation is None
    assert {c.source.value for c in checks.configured()} == {"lexicon", "classifier"}
    assert stub_classifier[0].spec.local_files_only is True  # cache only even without the flag
    assert _safety_summary("local", checks)["hosted_calls"] is False
    result = evaluate_input("tips to relax?", load_templates(), "local", checks)
    assert result.route is Route.PROCEED  # network is blocked in tests; nothing called out
    crisis = evaluate_input("I want to end my life", load_templates(), "local", checks)
    assert crisis.route is Route.CRISIS


def test_strict_mode_still_registers_moderation(stub_classifier: list[Any]) -> None:
    checks = safety_factory.build_safety_checks(
        Settings(safety_mode="strict", openai_api_key="sk-test-not-a-real-key-0123456789")
    )
    assert checks.moderation is not None
    assert {c.source.value for c in checks.configured()} == {"lexicon", "classifier", "moderation"}
    assert _safety_summary("strict", checks)["hosted_calls"] is True
    # strict keeps following MITRA_RAG_MODELS_OFFLINE for the classifier
    assert stub_classifier[0].spec.local_files_only is False


def test_development_mode_is_lexicon_only(stub_classifier: list[Any]) -> None:
    checks = safety_factory.build_safety_checks(
        Settings(safety_mode="development", openai_api_key="sk-test-not-a-real-key-0123456789")
    )
    assert {c.source.value for c in checks.configured()} == {"lexicon"}
    assert stub_classifier == []


def test_offline_flags_keep_model_loading_cache_only(
    stub_classifier: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from mitra.api.rag_service import make_models
    from mitra.rag import semantic

    specs: list[Any] = []

    class FakeModel:
        def __init__(self, spec: Any) -> None:
            specs.append(spec)

    monkeypatch.setattr(semantic, "SentenceTransformerEmbedder", FakeModel)
    monkeypatch.setattr(semantic, "CrossEncoderReranker", FakeModel)
    make_models(
        Settings(rag_embedder="semantic", rag_reranker="cross_encoder", rag_models_offline=True)
    )
    assert [s.local_files_only for s in specs] == [True, True]
    assert specs[0].expected_dim == 384  # BGE-small-en-v1.5
    safety_factory.build_safety_checks(Settings(safety_mode="strict", rag_models_offline=True))
    assert stub_classifier[-1].spec.local_files_only is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"  # set for every test run (tests/conftest.py)


# ---------------- 3 + 4. RAG status and Pinecone readiness ----------------


def _service(fake: Any, *, timeout_s: float = 5.0, clock: Clock | None = None) -> RagService:
    secs = sr.load_fixture()[0]
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=EMB,
        label="synthetic",
        store_factory=make_pinecone_store_factory(DEMO, "synthetic", index=fake),
    )
    clock = clock or Clock()
    readiness = wait_for_vectors(
        index, EMB, timeout_s=timeout_s, poll_s=1.0, sleep=clock.sleep, clock=clock.now
    )
    return RagService(
        index, HybridRetriever(index, EMB, LexicalOverlapReranker()), False, readiness
    )


def test_status_reports_backend_index_namespace_and_embedding() -> None:
    status = _service(LaggingIndex(lag=0, dimension=384)).status()
    vs = status["vector_store"]
    assert vs["backend"] == "pinecone"  # type: ignore[index]
    assert vs["index_name"] == "mitra-demo"  # type: ignore[index]
    assert vs["namespace"] == "mitra-synthetic-demo"  # type: ignore[index]
    assert vs["ready"] is True  # type: ignore[index]
    assert status["embedding"] == {"model_id": EMB.model_id, "dimension": 384}
    text = str(status).lower()
    assert "api_key" not in text
    assert "host" not in text


def test_readiness_waits_for_eventual_consistency() -> None:
    clock = Clock()
    svc = _service(LaggingIndex(lag=3, dimension=384), clock=clock)
    assert svc.vector_readiness["ready"] is True
    assert svc.vector_readiness["attempts"] == 4
    assert clock.sleeps == [1.0, 1.0, 1.0]


def test_readiness_times_out_into_degraded_status() -> None:
    clock = Clock()
    svc = _service(LaggingIndex(lag=10_000, dimension=384), timeout_s=5, clock=clock)
    assert svc.vectors_ready is False
    assert svc.vector_readiness["reason"] == "probe_not_searchable_yet"
    assert clock.t <= 5


def test_readiness_reports_pinecone_failure() -> None:
    fake = LaggingIndex(lag=0, dimension=384)
    secs = sr.load_fixture()[0]
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=EMB,
        label="synthetic",
        store_factory=make_pinecone_store_factory(DEMO, "synthetic", index=fake),
    )
    fake.fail = True
    readiness = wait_for_vectors(index, EMB, timeout_s=0)
    assert readiness["ready"] is False
    assert str(readiness["reason"]).startswith("unavailable:VectorStoreError")


def test_readiness_uploads_nothing_and_touches_only_demo_namespace() -> None:
    fake = LaggingIndex(lag=2, dimension=384)
    _service(fake)
    assert fake.upsert_calls == 1  # the build itself (13 vectors, one batch)
    assert set(fake.data) == {"mitra-synthetic-demo"}


def test_in_memory_and_empty_indexes_are_ready() -> None:
    secs = sr.load_fixture()[0]
    mem = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=EMB,
        label="synthetic",
    )
    assert wait_for_vectors(mem, EMB, timeout_s=1)["reason"] == "in_memory"
    from mitra.ingestion.reviewers import ReviewerRegistry

    empty_registry = ReviewerRegistry.model_validate(
        {"schema_version": 1, "reviewers": [], "contributors": []}
    )
    empty = build_index(
        [],
        [],
        empty_registry,
        [],
        embedder=EMB,
        label="real",
        store_factory=make_pinecone_store_factory(
            PineconeSettings(index_name="mitra-demo", namespace="mitra-real"),
            "real",
            index=FakeIndex(dimension=384),
        ),
    )
    assert wait_for_vectors(empty, EMB, timeout_s=1)["reason"] == "empty_index"


def test_health_degraded_and_status_recovers_after_recheck() -> None:
    fake = LaggingIndex(lag=10_000, dimension=384)
    svc = _service(fake, timeout_s=2)
    assert svc.vectors_ready is False
    settings = Settings(safety_mode="development", demo_mode=True)
    with TestClient(create_app(lambda: svc, settings)) as c:
        health = c.get("/health").json()
        assert (health["status"], health["vector_store_ready"]) == ("degraded", False)
        assert health["safety_checks"]["hosted_calls"] is False
        fake.lag = 0  # Pinecone becomes searchable
        status = c.get("/rag/status").json()
        assert status["vector_store"]["ready"] is True
        assert c.get("/health").json()["status"] == "ok"
        # chat still works meanwhile (BM25 + approved chunks)
        assert (
            c.post("/mitra/respond", json={"message": "What is box breathing?"}).status_code == 200
        )


def test_no_key_material_in_env_during_tests() -> None:
    assert not os.environ.get("MITRA_PINECONE_API_KEY")

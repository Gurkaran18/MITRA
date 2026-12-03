"""scripts/pinecone_smoke_test.py with a fake Pinecone index (no network, no key)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from test_pinecone_store import FakeIndex

from mitra.rag.embeddings import HashingEmbedder

ROOT = Path(__file__).resolve().parents[2]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "pinecone_smoke_test", ROOT / "scripts" / "pinecone_smoke_test.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module via sys.modules
    spec.loader.exec_module(module)
    return module


smoke = _load()
EMB_384 = HashingEmbedder(dim=384)  # stand-in with BGE's dimension (the real model is below)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class LaggingIndex(FakeIndex):
    """Returns no matches for the first ``lag`` queries (eventual consistency)."""

    def __init__(self, lag: int, **kw: Any) -> None:
        super().__init__(**kw)
        self.lag, self.queries = lag, 0

    def query(self, *a: Any, **kw: Any) -> dict[str, Any]:
        self.queries += 1
        if self.queries <= self.lag:
            return {"matches": []}
        return super().query(*a, **kw)


class WrongIdsIndex(FakeIndex):
    def query(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {"matches": [{"id": "synthetic-skills#grounding/c000", "score": 0.9}]}


def test_expected_dimension_is_bge_384() -> None:
    assert smoke.EXPECTED_DIM == 384


def test_success_requires_pinecone_to_return_probe_id() -> None:
    fake, clock = LaggingIndex(lag=0, dimension=384), Clock()
    result = smoke.run_smoke(fake, EMB_384, sleep=clock.sleep, clock=clock.now)
    assert result.probe_id == "synthetic-wellness#box-breathing/c000"
    assert result.attempts == 1
    assert result.vectors_upserted == 13
    assert fake.data == {}  # namespace deleted afterwards


def test_retries_until_eventually_consistent() -> None:
    fake, clock = LaggingIndex(lag=3, dimension=384), Clock()
    result = smoke.run_smoke(fake, EMB_384, poll_s=2.0, sleep=clock.sleep, clock=clock.now)
    assert result.attempts == 4
    assert clock.sleeps == [2.0, 2.0, 2.0]


def test_bounded_timeout_and_cleanup_on_failure() -> None:
    fake, clock = LaggingIndex(lag=10_000, dimension=384), Clock()
    with pytest.raises(smoke.SmokeTestError, match="did not return the probe"):
        smoke.run_smoke(fake, EMB_384, timeout_s=10, poll_s=2, sleep=clock.sleep, clock=clock.now)
    assert clock.t <= 10
    assert fake.data == {}  # namespace deleted even on failure


def test_other_ids_do_not_count_as_success() -> None:
    # BM25 would find box breathing locally; only Pinecone's own answer counts.
    fake, clock = WrongIdsIndex(dimension=384), Clock()
    with pytest.raises(smoke.SmokeTestError):
        smoke.run_smoke(fake, EMB_384, timeout_s=4, poll_s=2, sleep=clock.sleep, clock=clock.now)


@pytest.mark.parametrize("dimension", [512, 1024])
def test_wrong_index_dimension_fails_before_any_upsert(dimension: int) -> None:
    fake = FakeIndex(dimension=dimension)
    with pytest.raises(smoke.SmokeTestError, match="384"):
        smoke.run_smoke(fake, EMB_384)
    assert fake.upsert_calls == 0


def test_index_without_dimension_is_rejected() -> None:
    class NoDim(FakeIndex):
        def describe_index_stats(self) -> dict[str, Any]:
            return {"namespaces": {}}

    fake = NoDim()
    with pytest.raises(smoke.SmokeTestError, match="dense vector index"):
        smoke.run_smoke(fake, EMB_384)
    assert fake.upsert_calls == 0


def test_wrong_embedder_dimension_rejected() -> None:
    with pytest.raises(smoke.SmokeTestError, match="embedder dimension 512"):
        smoke.run_smoke(FakeIndex(dimension=384), HashingEmbedder())


def test_only_the_synthetic_namespace_is_written() -> None:
    fake, clock = LaggingIndex(lag=0, dimension=384), Clock()
    seen: list[str] = []
    original = fake.upsert

    def spy(vectors: list[dict[str, Any]], namespace: str) -> dict[str, int]:
        seen.append(namespace)
        return original(vectors=vectors, namespace=namespace)

    fake.upsert = spy  # type: ignore[method-assign]
    smoke.run_smoke(fake, EMB_384, sleep=clock.sleep, clock=clock.now)
    assert set(seen) == {"mitra-synthetic-demo"}


@pytest.mark.parametrize(
    "argv", [["--index", "mitra-demo"], ["--index", "mitra-demo", "--i-confirmed-free-tier"]]
)
def test_main_refuses_without_flag_or_key(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert "MITRA_PINECONE_API_KEY" not in os.environ
    assert smoke.main(argv) == 2
    assert "refusing" in capsys.readouterr().out


def _models_cached() -> bool:
    return os.path.isdir(
        os.path.expanduser("~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5")
    )


@pytest.mark.semantic_model
@pytest.mark.skipif(not _models_cached(), reason="BGE not in the local cache")
def test_real_cached_bge_embedder_gives_384_and_runs_against_fake_index() -> None:
    from mitra.rag.semantic import EmbedderSpec, SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(EmbedderSpec(local_files_only=True))
    (vector,) = embedder.embed(["box breathing"])
    assert len(vector) == embedder.dim == 384
    clock = Clock()
    result = smoke.run_smoke(
        LaggingIndex(lag=1, dimension=384), embedder, sleep=clock.sleep, clock=clock.now
    )
    assert result.attempts == 2

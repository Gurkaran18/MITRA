"""OPTIONAL live Pinecone check against the SYNTHETIC demo namespace only. Not run in tests.

    MITRA_PINECONE_API_KEY=... .venv/bin/python scripts/pinecone_smoke_test.py \\
        --index mitra-demo --i-confirmed-free-tier

Before running, in the Pinecone console (free Starter plan):

* create a **standard dense vector index** (no integrated embedding model, no schema fields)
  named as above, with **dimension 384** and metric **cosine** (serverless, AWS us-east-1,
  on-demand), and confirm on the console that usage stays within the free plan;
* the pinned BGE model must already be in the local Hugging Face cache (nothing is downloaded:
  the embedder loads with ``local_files_only=True``).

What it does: embeds the 13 synthetic demo chunks **locally** with MITRA's existing
``SentenceTransformerEmbedder`` (BAAI/bge-small-en-v1.5 at its pinned revision, 384 dimensions),
upserts them into the ``mitra-synthetic-demo`` namespace, then queries **Pinecone directly**
with one chunk's own vector, retrying within a bounded time for eventual consistency, until
Pinecone returns that chunk's ID. Only a match returned by Pinecone counts; MITRA's local BM25
search is never used as evidence. It deletes the namespace at the end (also on failure). It
never creates, resizes or upgrades an index and never uses Pinecone's hosted inference.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mitra.demo import synthetic as demo
from mitra.rag.embeddings import Embedder
from mitra.rag.index import build_index, index_text
from mitra.rag.pinecone_store import (
    PineconeSettings,
    VectorStoreError,
    make_pinecone_store_factory,
)
from mitra.rag.semantic import DEFAULT_EMBEDDER

NAMESPACE = "mitra-synthetic-demo"
EXPECTED_DIM = DEFAULT_EMBEDDER.expected_dim  # 384 for BAAI/bge-small-en-v1.5
PROBE_SECTION = "synthetic-wellness#box-breathing"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_POLL_S = 2.0


class SmokeTestError(RuntimeError):
    """The live check failed; the message says which step (never data or credentials)."""


@dataclass(frozen=True)
class SmokeResult:
    probe_id: str
    attempts: int
    elapsed_s: float
    vectors_upserted: int


def check_embedder(embedder: Embedder) -> None:
    if embedder.dim != EXPECTED_DIM:
        raise SmokeTestError(f"embedder dimension {embedder.dim} != {EXPECTED_DIM}")


def check_index_dimension(index_client: Any) -> None:
    """The Pinecone index must report dimension 384 (a dense, bring-your-own-vectors index)."""
    stats = index_client.describe_index_stats()
    dim = stats.get("dimension") if isinstance(stats, dict) else getattr(stats, "dimension", None)
    if dim is None:
        raise SmokeTestError("index did not report a dimension (is it a dense vector index?)")
    if int(dim) != EXPECTED_DIM:
        raise SmokeTestError(f"index dimension {dim} != {EXPECTED_DIM}; recreate it with 384")


def run_smoke(
    index_client: Any,
    embedder: Embedder,
    *,
    index_name: str = "mitra-demo",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    poll_s: float = DEFAULT_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> SmokeResult:
    """Upsert the synthetic chunks, then wait for Pinecone itself to return the probe ID."""
    check_embedder(embedder)
    check_index_dimension(index_client)
    sections, _ = demo.load_fixture()
    settings = PineconeSettings(index_name=index_name, namespace=NAMESPACE)
    index = build_index(
        sections,
        demo.approvals(sections),
        demo.registry(),
        demo.authorship(sections),
        embedder=embedder,
        label="synthetic",
        store_factory=make_pinecone_store_factory(settings, "synthetic", index=index_client),
    )
    store: Any = index.vectors
    try:
        probe = next(c for c in index.chunks.values() if c.section_id == PROBE_SECTION)
        (vector,) = embedder.embed([index_text(probe)])
        start = clock()
        attempts = 0
        while True:
            attempts += 1
            try:
                ids = [cid for cid, _ in store.query(vector, 3)]  # Pinecone only, no BM25
            except VectorStoreError:
                ids = []
            if probe.chunk_id in ids:
                return SmokeResult(probe.chunk_id, attempts, clock() - start, len(index.chunks))
            if clock() - start + poll_s > timeout_s:
                raise SmokeTestError(
                    f"Pinecone did not return the probe vector within {timeout_s:.0f}s "
                    f"({attempts} queries)"
                )
            sleep(poll_s)
    finally:
        try:
            store.delete_namespace()
        except VectorStoreError:
            print(f"warning: could not delete namespace {NAMESPACE}; delete it in the console")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--i-confirmed-free-tier", action="store_true")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    args = parser.parse_args(argv)
    key = os.environ.get("MITRA_PINECONE_API_KEY")
    if not key or not args.i_confirmed_free_tier:
        print("refusing: set MITRA_PINECONE_API_KEY and pass --i-confirmed-free-tier")
        return 2
    from pinecone import Pinecone

    from mitra.rag.semantic import EmbedderSpec, SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(EmbedderSpec(local_files_only=True))  # cache only
    index_client = Pinecone(api_key=key).Index(args.index)
    try:
        result = run_smoke(index_client, embedder, index_name=args.index, timeout_s=args.timeout)
    except (SmokeTestError, VectorStoreError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(
        f"OK: Pinecone returned {result.probe_id} after {result.attempts} queries "
        f"({result.elapsed_s:.1f}s); {result.vectors_upserted} synthetic vectors upserted to "
        f"{NAMESPACE} and the namespace was deleted"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

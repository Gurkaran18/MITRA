"""Builds the retrieval service for the API, once per process.

``build_real_service`` uses only the real, approval-gated corpus: it re-extracts the
cleared sources in memory, reads the **verified** review log (if it exists) and the
verified rule-authorship log, and calls ``rag.index.build_index(label="real")``. It
never creates reviewers, review events or approvals. With no review log there are no
review events, so the real index is empty and every search abstains.

With ``demo_mode`` the clearly labelled synthetic corpus is served instead (``build_demo_service``,
synthetic namespace, refused in production). ``vector_store="pinecone"`` keeps vectors in
Pinecone (``rag.pinecone_store``); text, BM25 and the review gate stay local.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from mitra.core.settings import Settings
from mitra.ingestion import checkpointed_log as cl
from mitra.ingestion.review_cli import Paths, extract_cleared_sections
from mitra.ingestion.review_events import Event, events_from_log
from mitra.ingestion.reviewers import load_reviewers
from mitra.ingestion.rule_authorship import load_authorship
from mitra.observability.logging import get_logger
from mitra.rag.config import SEMANTIC_CONFIG, RetrievalConfig
from mitra.rag.embeddings import Embedder, HashingEmbedder
from mitra.rag.index import RetrievalIndex, build_index, index_text
from mitra.rag.rerank import LexicalOverlapReranker, Reranker
from mitra.rag.retriever import HybridRetriever
from mitra.rag.vector_store import InMemoryVectorStore, VectorStore

log = get_logger(component="rag_service")


@dataclass(frozen=True)
class RagService:
    index: RetrievalIndex
    retriever: HybridRetriever
    review_log_present: bool
    # Dense-vector readiness: {"ready": bool, "reason": str, ...}. In-memory stores are ready at
    # build time; a Pinecone store is ready once it returns a probe chunk (``wait_for_vectors``).
    vector_readiness: dict[str, object] = field(
        default_factory=lambda: {"ready": True, "reason": "in_memory"}
    )

    @property
    def vectors_ready(self) -> bool:
        return bool(self.vector_readiness.get("ready"))

    def recheck_vectors(self) -> None:
        """One read-only probe (no waiting) if not ready yet; updates the readiness in place."""
        if not self.vectors_ready:
            embedder = self.retriever.embedder
            self.vector_readiness.update(wait_for_vectors(self.index, embedder, timeout_s=0))

    def vector_store_info(self) -> dict[str, object]:
        """Backend, index and namespace only: never credentials or hosts."""
        store = self.index.vectors
        settings = getattr(store, "settings", None)
        info: dict[str, object] = {
            "backend": "pinecone" if settings is not None else "memory",
            "vectors": len(store),
            **self.vector_readiness,
        }
        if settings is not None:
            info["index_name"] = settings.index_name
            info["namespace"] = settings.namespace
        return info

    def status(self) -> dict[str, object]:
        counts = self.index.manifest.counts
        return {
            "vector_store": self.vector_store_info(),
            "embedding": {"model_id": self.index.embedder_id, "dimension": self.index.vectors.dim},
            "index_label": self.index.label,
            "chunk_count": len(self.index),
            "sections_total": counts.get("sections", 0),
            "indexable_sections": counts.get("indexable_sections", 0),
            "embedder_id": self.index.embedder_id,
            "reranker_id": self.retriever.reranker_id,
            "config_fingerprint": self.index.config.fingerprint(),
            "corpus_fingerprint": self.index.fingerprint,
            "review_log_present": self.review_log_present,
        }


def make_models(settings: Settings) -> tuple[Embedder, Reranker]:
    """Model instances from settings; semantic models are loaded once and cached."""
    embedder: Embedder
    reranker: Reranker
    if settings.rag_embedder == "semantic":
        from mitra.rag.semantic import EmbedderSpec, SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(
            EmbedderSpec(local_files_only=settings.rag_models_offline)
        )
    else:
        embedder = HashingEmbedder()
    if settings.rag_reranker == "cross_encoder":
        from mitra.rag.semantic import CrossEncoderReranker, RerankerSpec

        reranker = CrossEncoderReranker(RerankerSpec(local_files_only=settings.rag_models_offline))
    else:
        reranker = LexicalOverlapReranker()
    return embedder, reranker


def build_real_service(settings: Settings) -> RagService:
    """The real, approval-gated corpus, or the synthetic demo corpus when ``demo_mode``."""
    if settings.demo_mode:
        return build_demo_service(settings)
    paths = Paths(settings.repo_root.resolve())
    registry = load_reviewers(paths.reviewers)
    authorship = load_authorship(paths.authorship_log, paths.authorship_head)
    present = paths.review_log.exists()
    events: list[Event] = (
        events_from_log(cl.load_pair(paths.review_log, paths.review_head)) if present else []
    )
    sections = [b.section for b in extract_cleared_sections(paths)]
    embedder, reranker = make_models(settings)
    config = SEMANTIC_CONFIG if settings.rag_embedder == "semantic" else RetrievalConfig()
    index = build_index(
        sections,
        events,
        registry,
        authorship,
        embedder=embedder,
        label="real",
        config=config,
        store_factory=make_store_factory(settings, "real"),
    )
    log.info("rag_service_ready", label="real", chunks=len(index), review_log_present=present)
    readiness = wait_for_vectors(index, embedder, timeout_s=settings.pinecone_ready_timeout_s)
    return RagService(index, HybridRetriever(index, embedder, reranker), present, readiness)


def build_demo_service(settings: Settings) -> RagService:
    """SYNTHETIC demo corpus (13 sections, in-memory synthetic reviews). Never production."""
    from mitra.demo import synthetic as demo

    sections, _ = demo.load_fixture()
    embedder, reranker = make_models(settings)
    config = SEMANTIC_CONFIG if settings.rag_embedder == "semantic" else RetrievalConfig()
    index = build_index(
        sections,
        demo.approvals(sections),
        demo.registry(),
        demo.authorship(sections),
        embedder=embedder,
        label="synthetic",
        config=config,
        store_factory=make_store_factory(settings, "synthetic"),
    )
    log.info("rag_service_ready", label="synthetic", chunks=len(index), demo=True)
    readiness = wait_for_vectors(index, embedder, timeout_s=settings.pinecone_ready_timeout_s)
    return RagService(index, HybridRetriever(index, embedder, reranker), False, readiness)


def wait_for_vectors(
    index: RetrievalIndex,
    embedder: Embedder,
    *,
    timeout_s: float,
    poll_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    """Wait (bounded) until a remote store returns a known chunk for that chunk's own vector.

    Read-only: queries the namespace that was just built; uploads nothing. In-memory stores are
    ready immediately; an empty index has nothing to wait for.
    """
    store = index.vectors
    if getattr(store, "settings", None) is None:
        return {"ready": True, "reason": "in_memory"}
    if not index.chunks:
        return {"ready": True, "reason": "empty_index"}
    probe_id, probe = sorted(index.chunks.items())[0]
    try:
        (vector,) = embedder.embed([index_text(probe)])
    except Exception as exc:
        return {"ready": False, "reason": f"probe_embedding_failed:{type(exc).__name__}"}
    start = clock()
    attempts = 0
    while True:
        attempts += 1
        try:
            ids = [cid for cid, _ in store.query(vector, 5)]
            error = None
        except Exception as exc:  # VectorStoreError etc.: type only
            ids, error = [], type(exc).__name__
        if probe_id in ids:
            log.info("vector_store_ready", attempts=attempts)
            return {"ready": True, "reason": "probe_found", "attempts": attempts}
        if clock() - start + poll_s > timeout_s:
            reason = f"unavailable:{error}" if error else "probe_not_searchable_yet"
            log.warning("vector_store_not_ready", attempts=attempts, reason=reason)
            return {"ready": False, "reason": reason, "attempts": attempts}
        sleep(poll_s)


def make_store_factory(
    settings: Settings, label: Literal["real", "synthetic"]
) -> Callable[[int], VectorStore]:
    if settings.vector_store == "memory":
        return InMemoryVectorStore
    from mitra.rag.pinecone_store import PineconeSettings, make_pinecone_store_factory

    namespace = settings.pinecone_namespace if label == "real" else settings.pinecone_demo_namespace
    key = settings.pinecone_api_key.get_secret_value() if settings.pinecone_api_key else None
    return make_pinecone_store_factory(
        PineconeSettings(
            index_name=settings.pinecone_index,
            namespace=namespace,
            timeout_s=settings.pinecone_timeout_s,
        ),
        label,
        api_key=key,
    )

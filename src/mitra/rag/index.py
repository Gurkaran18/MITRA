"""Retrieval index built **only** from the approved corpus builder (ARCHITECTURE.md §4.1.1).

``build_index`` takes extracted sections plus the verified review events, reviewer
registry and rule-authorship records, and:

1. runs ``corpus.build_corpus`` (whose gate is ``is_indexable_from_events``);
2. re-checks every resulting chunk independently (defence in depth): the chunk's
   section must be indexable under ``is_indexable_from_events`` with its current
   authorship status, the manifest entry must say ``indexable``, the chunk must be
   bound to the section's current ``text_sha256``, and the chunk text and header
   must contain no crisis contacts or other forbidden content (``forbidden_hits``);
3. refuses to mix real and synthetic data: a ``real`` index rejects any source ID
   starting with ``synthetic-``; a ``synthetic`` index accepts only such sources.

Chunks can't be supplied directly, so nothing bypasses the corpus builder.
``review.derive_state`` / ``review.is_indexable`` are never used.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from mitra.ingestion.corpus import Chunk, CorpusManifest, build_corpus
from mitra.ingestion.document_model import ExtractedSection
from mitra.ingestion.review_events import Event, is_indexable_from_events
from mitra.ingestion.reviewers import ReviewerRegistry
from mitra.ingestion.rule_authorship import AuthorshipEvent, status_for
from mitra.ingestion.scanners import forbidden_hits
from mitra.observability.logging import get_logger
from mitra.rag.config import RetrievalConfig
from mitra.rag.embeddings import Embedder, embed_in_batches
from mitra.rag.sparse import BM25Index
from mitra.rag.tokenize import tokenize
from mitra.rag.vector_store import InMemoryVectorStore, VectorStore

SYNTHETIC_PREFIX: Final = "synthetic-"
IndexLabel = Literal["real", "synthetic"]

log = get_logger(component="rag_index")


class IndexEligibilityError(ValueError):
    """A chunk failed an eligibility check. Messages carry IDs and codes only."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


def index_text(chunk: Chunk) -> str:
    """What is searched and embedded: the breadcrumb header plus the chunk text."""
    return f"{chunk.context_header}\n{chunk.text}"


@dataclass(frozen=True)
class RetrievalIndex:
    label: IndexLabel
    chunks: dict[str, Chunk]
    bm25: BM25Index
    vectors: VectorStore
    embedder_id: str
    manifest: CorpusManifest
    config: RetrievalConfig

    @property
    def fingerprint(self) -> str:
        return self.manifest.corpus_fingerprint

    def __len__(self) -> int:
        return len(self.chunks)


def _check_label(sections: Sequence[ExtractedSection], label: IndexLabel) -> None:
    synthetic = [s.source_id.startswith(SYNTHETIC_PREFIX) for s in sections]
    if label == "real" and any(synthetic):
        raise IndexEligibilityError(
            "synthetic_in_real", "synthetic fixtures can't enter a real index"
        )
    if label == "synthetic" and not all(synthetic):
        raise IndexEligibilityError(
            "real_in_synthetic", "a synthetic index accepts only synthetic sources"
        )


def build_index(
    sections: Sequence[ExtractedSection],
    events: Sequence[Event],
    registry: ReviewerRegistry,
    authorship: Sequence[tuple[int, AuthorshipEvent]],
    *,
    embedder: Embedder,
    label: IndexLabel,
    config: RetrievalConfig | None = None,
    store_factory: Callable[[int], VectorStore] = InMemoryVectorStore,
    max_words: int = 220,
) -> RetrievalIndex:
    config = config or RetrievalConfig()
    _check_label(sections, label)
    corpus = build_corpus(sections, events, registry, authorship, max_words=max_words)
    by_id = {s.section_id: s for s in sections}
    entries = {e.section_id: e for e in corpus.manifest.sections}
    for chunk in corpus.chunks:
        section = by_id.get(chunk.section_id)
        if section is None or not entries[chunk.section_id].indexable:
            raise IndexEligibilityError("not_indexable", f"{chunk.chunk_id}: section not indexable")
        auth = status_for(section, authorship, registry)
        if not is_indexable_from_events(section, events, registry, authorship=auth):
            raise IndexEligibilityError("not_indexable", f"{chunk.chunk_id}: review gate failed")
        if chunk.section_text_sha256 != section.text_sha256:
            raise IndexEligibilityError("stale_chunk", f"{chunk.chunk_id}: section text changed")
        if forbidden_hits(chunk.text) or forbidden_hits(chunk.context_header):
            raise IndexEligibilityError("forbidden_content", f"{chunk.chunk_id}: forbidden content")
    texts = [index_text(c) for c in corpus.chunks]
    vectors = embed_in_batches(embedder, texts)
    store = store_factory(embedder.dim)
    attach = getattr(store, "attach_metadata", None)
    if callable(attach):  # remote stores (Pinecone) keep provenance metadata with each vector
        from mitra.rag.pinecone_store import chunk_metadata

        attach({c.chunk_id: chunk_metadata(c, label) for c in corpus.chunks})
    store.upsert([(c.chunk_id, v) for c, v in zip(corpus.chunks, vectors, strict=True)])
    bm25 = BM25Index(
        [(c.chunk_id, tokenize(t)) for c, t in zip(corpus.chunks, texts, strict=True)],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    log.info(
        "rag_index_built",
        label=label,
        sections=len(sections),
        chunks=len(corpus.chunks),
        embedder=embedder.model_id,
        corpus_fingerprint=corpus.manifest.corpus_fingerprint[:12],
    )
    return RetrievalIndex(
        label=label,
        chunks={c.chunk_id: c for c in corpus.chunks},
        bm25=bm25,
        vectors=store,
        embedder_id=embedder.model_id,
        manifest=corpus.manifest,
        config=config,
    )

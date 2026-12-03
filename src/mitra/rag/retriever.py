"""Hybrid retrieval: BM25 + dense -> RRF -> rerank -> thresholds -> cited hits (§4.2).

Every hit carries the chunk's own citation, locator, provenance links and
``also_cited_in`` exactly as the corpus builder produced them; nothing is
generated. When evidence is insufficient the result **abstains** with a reason,
so callers give a support-only reply instead of forcing a match. Query text is
never logged. Crisis detection and crisis responses are outside RAG.
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import Field, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.corpus import CitedMember
from mitra.ingestion.document_model import Citation, Locator, ProvenanceLink
from mitra.ingestion.registry import LicenceType
from mitra.observability.logging import get_logger
from mitra.rag.embeddings import Embedder, EmbeddingError, embed_in_batches
from mitra.rag.fusion import reciprocal_rank_fusion
from mitra.rag.index import RetrievalIndex, index_text
from mitra.rag.rerank import Reranker, RerankError, safe_rerank
from mitra.rag.tokenize import tokenize

USAGE_NOTE: Final = (
    "Educational wellness information with source citations; not a diagnosis, treatment "
    "recommendation or crisis resource."
)

AbstainReason = Literal[
    "empty_index",
    "invalid_query",
    "empty_query",
    "filtered_out",
    "no_candidates",
    "below_threshold",
    "embedding_failed",
]

log = get_logger(component="rag_retriever")


class RetrievalFilters(MitraModel):
    source_ids: tuple[str, ...] | None = None  # allow-list
    exclude_source_ids: tuple[str, ...] = ()
    licence_types: tuple[LicenceType, ...] | None = None
    section_ids: tuple[str, ...] | None = None


class CitedHit(MitraModel):
    rank: int = Field(ge=1)
    chunk_id: str
    chunk_sha256: str
    section_id: str
    source_id: str
    text: str = Field(min_length=1, repr=False)
    context_header: str
    licence_type: LicenceType
    citation: Citation
    locator: Locator
    links: tuple[ProvenanceLink, ...] = ()
    also_cited_in: tuple[CitedMember, ...] = ()
    duplicate_group: str | None = None
    section_text_sha256: str
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float
    rerank_score: float | None = None


class RagResult(MitraModel):
    hits: tuple[CitedHit, ...] = ()
    abstained: bool
    abstain_reason: AbstainReason | None = None
    reranker_fallback: bool = False
    # Was dense (vector) retrieval actually used? "unavailable" = the vector store failed and the
    # result is BM25-only; "not_used" = sparse mode or an early exit.
    dense_status: Literal["ok", "unavailable", "not_used"] = "not_used"
    index_label: str
    index_fingerprint: str
    config_fingerprint: str
    embedder_id: str
    reranker_id: str
    usage_note: str = USAGE_NOTE

    @model_validator(mode="after")
    def _consistent(self) -> RagResult:
        if self.abstained != (not self.hits):
            raise ValueError("abstained must be True exactly when there are no hits")
        if self.abstained != (self.abstain_reason is not None):
            raise ValueError("an abstain_reason is required exactly when abstaining")
        ids = [h.chunk_id for h in self.hits]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk_id in result")
        if [h.rank for h in self.hits] != list(range(1, len(self.hits) + 1)):
            raise ValueError("ranks must be 1..n")
        return self


Mode = Literal["hybrid", "sparse", "dense"]


class HybridRetriever:
    """``mode`` selects BM25 only, dense only or both (fused); ``reranker`` may be None."""

    def __init__(
        self,
        index: RetrievalIndex,
        embedder: Embedder,
        reranker: Reranker | None,
        *,
        mode: Mode = "hybrid",
        min_rerank_score: float | None = None,
    ) -> None:
        if embedder.model_id != index.embedder_id:
            raise ValueError("query embedder differs from the index embedder")
        self.index, self.embedder, self.reranker, self.mode = index, embedder, reranker, mode
        self.config = index.config
        own = getattr(reranker, "threshold", None)
        self.min_rerank_score = (
            min_rerank_score
            if min_rerank_score is not None
            else (float(own) if isinstance(own, int | float) else self.config.min_rerank_score)
        )

    @property
    def reranker_id(self) -> str:
        return self.reranker.model_id if self.reranker is not None else "none"

    def _accept(
        self,
        cid: str,
        rr: float | None,
        bm25_of: dict[str, float],
        dense_of: dict[str, float],
        *,
        fallback: bool,
    ) -> bool:
        """Evidence rule. Without enough evidence a candidate is dropped (-> abstention)."""
        strong_dense = (
            self.config.dense_accept_score is not None
            and dense_of.get(cid, -1.0) >= self.config.dense_accept_score
        )
        if rr is not None:  # reranker ran
            return rr >= self.min_rerank_score or strong_dense
        if self.config.dense_accept_score is not None:
            return strong_dense
        if fallback:  # reranker failed: require a lexical match
            return cid in bm25_of
        return cid in bm25_of or cid in dense_of

    def _allowed(self, filters: RetrievalFilters | None) -> set[str] | None:
        if filters is None:
            return None
        allowed = set()
        for chunk_id, c in self.index.chunks.items():
            if filters.source_ids is not None and c.source_id not in filters.source_ids:
                continue
            if c.source_id in filters.exclude_source_ids:
                continue
            if filters.licence_types is not None and c.licence_type not in filters.licence_types:
                continue
            if filters.section_ids is not None and c.section_id not in filters.section_ids:
                continue
            allowed.add(chunk_id)
        return allowed

    def _result(
        self,
        hits: list[CitedHit],
        reason: AbstainReason | None,
        *,
        fallback: bool = False,
        dense: Literal["ok", "unavailable", "not_used"] = "not_used",
    ) -> RagResult:
        result = RagResult(
            hits=tuple(hits),
            abstained=not hits,
            abstain_reason=None if hits else (reason or "below_threshold"),
            reranker_fallback=fallback,
            dense_status=dense,
            index_label=self.index.label,
            index_fingerprint=self.index.fingerprint,
            config_fingerprint=self.config.fingerprint(),
            embedder_id=self.index.embedder_id,
            reranker_id=self.reranker_id,
        )
        log.info(
            "rag_retrieval",
            hits=len(result.hits),
            abstained=result.abstained,
            reason=result.abstain_reason,
            reranker_fallback=fallback,
            dense_status=dense,
        )
        return result

    def retrieve(
        self, query: str, *, top_k: int | None = None, filters: RetrievalFilters | None = None
    ) -> RagResult:
        cfg = self.config
        k = top_k if top_k is not None else cfg.top_k
        if not 1 <= k <= cfg.fused_top_n:
            raise ValueError("top_k must be between 1 and fused_top_n")
        if len(self.index) == 0:
            return self._result([], "empty_index")
        if len(query) > cfg.max_query_chars:
            return self._result([], "invalid_query")
        tokens = tokenize(query)
        if len(tokens) < cfg.min_query_tokens:
            return self._result([], "empty_query")
        allowed = self._allowed(filters)
        if allowed is not None and not allowed:
            return self._result([], "filtered_out")

        sparse = (
            self.index.bm25.search(tokens, cfg.sparse_top_n, allowed)
            if self.mode in ("hybrid", "sparse")
            else []
        )
        dense: list[tuple[str, float]] = []
        dense_status: Literal["ok", "unavailable", "not_used"] = "not_used"
        if self.mode in ("hybrid", "dense"):
            try:
                (qvec,) = embed_in_batches(self.embedder, [query])
            except EmbeddingError:
                return self._result([], "embedding_failed")
            try:
                raw = self.index.vectors.query(qvec, cfg.dense_top_n, allowed)
                dense_status = "ok"
            except Exception as exc:  # remote store down: BM25 only (still approval-gated)
                log.warning("rag_dense_unavailable", error=type(exc).__name__)
                raw = []
                dense_status = "unavailable"
            dense = [
                (cid, s)
                for cid, s in raw
                # a remote store may hold IDs this approval-gated index does not: drop them
                if s >= cfg.min_dense_score and cid in self.index.chunks
            ]
        fused = reciprocal_rank_fusion([[c for c, _ in sparse], [c for c, _ in dense]], cfg.rrf_k)
        fused = fused[: cfg.fused_top_n]
        if not fused:
            return self._result([], "no_candidates", dense=dense_status)

        bm25_of, dense_of = dict(sparse), dict(dense)
        chunks = [self.index.chunks[cid] for cid, _ in fused]
        fallback = False
        rerank: list[float | None] = [None] * len(chunks)
        if self.reranker is not None:
            try:
                rerank = list(safe_rerank(self.reranker, query, [index_text(c) for c in chunks]))
            except RerankError:
                fallback = True

        scored = []
        for (cid, rrf), chunk, rr in zip(fused, chunks, rerank, strict=True):
            if self._accept(cid, rr, bm25_of, dense_of, fallback=fallback):
                scored.append((cid, rrf, rr, chunk))
        scored.sort(key=lambda t: (-(t[2] if t[2] is not None else 0.0), -t[1], t[0]))

        hits = [
            CitedHit(
                rank=i,
                chunk_id=cid,
                chunk_sha256=chunk.chunk_sha256,
                section_id=chunk.section_id,
                source_id=chunk.source_id,
                text=chunk.text,
                context_header=chunk.context_header,
                licence_type=chunk.licence_type,
                citation=chunk.citation,
                locator=chunk.locator,
                links=chunk.links,
                also_cited_in=chunk.also_cited_in,
                duplicate_group=chunk.duplicate_group,
                section_text_sha256=chunk.section_text_sha256,
                bm25_score=bm25_of.get(cid),
                dense_score=dense_of.get(cid),
                rrf_score=rrf,
                rerank_score=rr,
            )
            for i, (cid, rrf, rr, chunk) in enumerate(scored[:k], start=1)
        ]
        return self._result(hits, "below_threshold", fallback=fallback, dense=dense_status)

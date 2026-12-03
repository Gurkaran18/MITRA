"""Retrieved evidence as seen by agents and the API (revised retrieval contract).

``core.models.retrieval.RetrievedChunk`` requires modality, chunk type and a
calibrated probability that the approved corpus does not record. Rather than
invent them, agents use this schema, which carries only what retrieval actually
produces: the chunk text, its section and source, the exact citation and locator
from the corpus builder, and **uncalibrated** ranking scores (never risk or
relevance probabilities). ``mitra.rag.adapter`` converts ``RagResult`` into it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from mitra.core.models.base import MitraModel

LocatorValue = str | int | float | bool | None | tuple[str, ...] | tuple[int, ...]


class SourceCitation(MitraModel):
    publisher: str = Field(min_length=1)
    title: str = Field(min_length=1)
    identifier: str | None = None
    published_date: str | None = None
    url: str = Field(min_length=1)
    final_url: str = Field(min_length=1)
    attribution: str = Field(min_length=1)


class EvidenceItem(MitraModel):
    chunk_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    text: str = Field(min_length=1, repr=False)
    context_header: str
    citation: SourceCitation
    locator: dict[str, LocatorValue]
    also_cited_in: tuple[SourceCitation, ...] = ()
    rank: int = Field(ge=1)
    rerank_score: float | None = None  # uncalibrated ranking score, not a probability
    rrf_score: float = Field(ge=0)


class EvidenceSet(MitraModel):
    items: tuple[EvidenceItem, ...] = ()
    abstained: bool
    abstain_reason: str | None = None  # retrieval reason, or "retrieval_unavailable"/"error"
    index_label: Literal["real", "synthetic", "none"]
    embedder_id: str | None = None
    reranker_id: str | None = None
    # "unavailable" = vector store failed, evidence is BM25-only (see rag.retriever.RagResult)
    dense_status: Literal["ok", "unavailable", "not_used"] = "not_used"

    @model_validator(mode="after")
    def _consistent(self) -> EvidenceSet:
        if self.abstained != (not self.items):
            raise ValueError("abstained must be True exactly when there are no items")
        if self.abstained and not self.abstain_reason:
            raise ValueError("an abstain_reason is required when abstaining")
        ids = [i.chunk_id for i in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk_id in evidence")
        return self

    def by_id(self) -> dict[str, EvidenceItem]:
        return {i.chunk_id: i for i in self.items}


def no_evidence(reason: str) -> EvidenceSet:
    return EvidenceSet(abstained=True, abstain_reason=reason, index_label="none")

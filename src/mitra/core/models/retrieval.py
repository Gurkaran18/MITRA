"""Retrieval results (ARCHITECTURE.md §4.2)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from mitra.core.models.base import ChunkId, MitraModel, Probability, SkillId


class Modality(StrEnum):
    CBT = "CBT"
    DBT = "DBT"
    GENERAL = "general"


class ChunkType(StrEnum):
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    WORKSHEET_FIELD = "worksheet_field"
    HEADING = "heading"


class RetrievedChunk(MitraModel):
    chunk_id: ChunkId
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1, repr=False)
    license: str = Field(min_length=1)  # every indexed chunk must carry its source licence
    modality: Modality
    chunk_type: ChunkType
    section_path: tuple[str, ...] = ()
    page: int | None = Field(default=None, ge=1)
    skill_tags: tuple[SkillId, ...] = ()
    bm25_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None
    calibrated_prob: Probability | None = None


class RetrievalResult(MitraModel):
    query: str = Field(min_length=1, repr=False)
    index_namespace: str = Field(pattern=r"^kb-v\d+$")
    chunks: tuple[RetrievedChunk, ...] = ()
    threshold: Probability
    abstained: bool  # True -> no chunk passed the threshold -> support-only reply

    @model_validator(mode="after")
    def _abstain_iff_empty(self) -> RetrievalResult:
        if self.abstained != (len(self.chunks) == 0):
            raise ValueError("abstained must be True exactly when no chunks are returned")
        ids = [c.chunk_id for c in self.chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate chunk_id in retrieval result")
        return self

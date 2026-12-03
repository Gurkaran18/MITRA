"""Retrieval configuration (ARCHITECTURE.md §4.2). Immutable and fingerprinted."""

from __future__ import annotations

import hashlib
import json

from pydantic import Field, model_validator

from mitra.core.models.base import MitraModel


class RetrievalConfig(MitraModel):
    # BM25 (Okapi)
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    # candidate depths
    sparse_top_n: int = Field(default=25, ge=1, le=500)
    dense_top_n: int = Field(default=25, ge=1, le=500)
    fused_top_n: int = Field(default=25, ge=1, le=500)
    top_k: int = Field(default=5, ge=1, le=50)
    # Reciprocal Rank Fusion
    rrf_k: int = Field(default=60, ge=1)
    # abstention (scores are uncalibrated; ARCHITECTURE §4.2.3 calibration is future work)
    min_rerank_score: float = Field(default=0.34, ge=0, le=1)
    min_dense_score: float = Field(default=0.12, ge=-1, le=1)  # dense candidate floor
    # Optional acceptance by a strong dense match alone. When set, a candidate is kept if
    # its rerank score passes OR its dense cosine >= this value; BM25 alone no longer
    # suffices. Needed for semantic models whose cosines are high for everything.
    dense_accept_score: float | None = Field(default=None, ge=-1, le=1)
    min_query_tokens: int = Field(default=1, ge=1)
    max_query_chars: int = Field(default=2000, ge=1)

    @model_validator(mode="after")
    def _depths(self) -> RetrievalConfig:
        if self.top_k > self.fused_top_n:
            raise ValueError("top_k must not exceed fused_top_n")
        return self

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


# Profile for BAAI/bge-small-en-v1.5 + ms-marco cross-encoder. Values were chosen on the
# small SYNTHETIC evaluation set (see ARCHITECTURE.md §4.2.0); recalibrate on a gold set.
SEMANTIC_CONFIG = RetrievalConfig(min_dense_score=0.30, dense_accept_score=0.62)

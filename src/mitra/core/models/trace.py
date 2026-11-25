"""Per-node trace record (ARCHITECTURE.md §13.2). Holds IDs and numbers, never text."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import Field

from mitra.core.models.base import MitraModel, NonNegativeMs


class NodeStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    SKIPPED = "skipped"
    FALLBACK = "fallback"


class NodeTrace(MitraModel):
    request_id: UUID
    session_id: UUID
    node: str = Field(min_length=1, max_length=64)
    started_at: datetime
    latency_ms: NonNegativeMs
    status: NodeStatus
    model_id: str | None = None
    model_version: str | None = None
    prompt_id: str | None = None
    prompt_version: str | None = None
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    error_type: str | None = None  # exception class name only

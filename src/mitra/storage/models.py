"""Stored conversation records. Only what the app needs to show history.

Never stored: API keys, safety-classifier scores or inputs, model prompts, or chain-of-thought.
Message text is stored because conversation history is the feature; it is never logged.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import Field

from mitra.core.models.base import MitraModel


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_session_id() -> str:
    return uuid4().hex


class StoredCitation(MitraModel):
    marker: int = Field(ge=1)
    chunk_id: str
    source_id: str
    title: str
    url: str
    locator: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AssistantMetadata(MitraModel):
    """Coarse response metadata: route kind, agents, sources and citations (no scores)."""

    kind: str
    agents_run: tuple[str, ...] = ()
    agent_sources: dict[str, str] = Field(default_factory=dict)
    safety_decision: str = "unknown"
    template_id: str | None = None
    evidence_used: bool = False
    index_label: str = "none"
    citations: tuple[StoredCitation, ...] = ()


class Message(MitraModel):
    session_id: str = Field(min_length=8, max_length=64)
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=8000, repr=False)
    created_at: datetime = Field(default_factory=utcnow)
    metadata: AssistantMetadata | None = None  # assistant messages only


class Session(MitraModel):
    session_id: str = Field(default_factory=new_session_id, min_length=8, max_length=64)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    title: str = Field(default="New conversation", max_length=80)
    message_count: int = Field(default=0, ge=0)

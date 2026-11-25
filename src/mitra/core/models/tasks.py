"""Task recommendations / exercises (ARCHITECTURE.md §3.2, Task Agent)."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field

from mitra.core.models.base import ChunkId, MitraModel, SkillId


class Difficulty(StrEnum):
    GENTLE = "gentle"
    STANDARD = "standard"
    STRETCH = "stretch"


class TaskRecommendation(MitraModel):
    exercise_id: UUID = Field(default_factory=uuid4)
    skill_id: SkillId
    title: str = Field(min_length=1, max_length=120)
    steps: tuple[str, ...] = Field(min_length=1, max_length=10)
    duration_minutes: int = Field(ge=1, le=60)
    difficulty: Difficulty = Difficulty.STANDARD
    reflection_prompt: str | None = Field(default=None, max_length=300)
    source_chunk_ids: tuple[ChunkId, ...] = ()  # where the technique came from
    template_id: str | None = None  # worksheet template it was built from, if any

"""Base model configuration shared by every schema."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class MitraModel(BaseModel):
    """Immutable, closed schema: unknown fields are rejected, values can't be mutated."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


Probability = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeMs = Annotated[float, Field(ge=0.0)]
# Dotted, lowercase ids such as "dbt.tipp" or "cbt.thought_record" (closed skill catalogue).
SkillId = Annotated[str, Field(pattern=r"^(cbt|dbt|general)\.[a-z0-9_]+$")]
ChunkId = Annotated[str, Field(min_length=1, max_length=128)]

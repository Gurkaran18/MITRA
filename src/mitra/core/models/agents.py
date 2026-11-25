"""Agent outputs (ARCHITECTURE.md §3.2)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from mitra.core.models.base import ChunkId, MitraModel, Probability, SkillId


class EmotionLabel(StrEnum):
    ANXIOUS = "anxious"
    SAD = "sad"
    ANGRY = "angry"
    OVERWHELMED = "overwhelmed"
    LONELY = "lonely"
    ASHAMED = "ashamed"
    HOPEFUL = "hopeful"
    NEUTRAL = "neutral"


class EmotionReading(MitraModel):
    primary: EmotionLabel
    secondary: tuple[EmotionLabel, ...] = Field(default=(), max_length=3)
    probabilities: dict[EmotionLabel, Probability] = Field(default_factory=dict)
    intensity: Probability
    concerns: tuple[str, ...] = Field(default=(), max_length=5)  # short topic tags, not quotes

    @model_validator(mode="after")
    def _primary_not_in_secondary(self) -> EmotionReading:
        if self.primary in self.secondary:
            raise ValueError("primary emotion must not be repeated in secondary")
        return self


class StrategyModality(StrEnum):
    CBT = "CBT"
    DBT = "DBT"
    SUPPORT_ONLY = "support_only"


class StrategyPlan(MitraModel):
    modality: StrategyModality
    skill_ids: tuple[SkillId, ...] = Field(default=(), max_length=3)
    retrieval_query: str | None = Field(default=None, min_length=1, repr=False)
    suggest_exercise: bool = False
    rationale: str = Field(min_length=1, max_length=500, repr=False)

    @model_validator(mode="after")
    def _support_only_has_no_retrieval(self) -> StrategyPlan:
        if self.modality is StrategyModality.SUPPORT_ONLY:
            if self.skill_ids or self.retrieval_query or self.suggest_exercise:
                raise ValueError("support_only plans have no skills, retrieval or exercise")
        elif not self.skill_ids or not self.retrieval_query:
            raise ValueError("CBT/DBT plans need at least one skill_id and a retrieval_query")
        return self


class TherapyResponse(MitraModel):
    text: str = Field(min_length=1, repr=False)
    citations: tuple[ChunkId, ...] = ()
    grounded: bool
    retries: int = Field(default=0, ge=0, le=1)  # bounded regeneration (§5)

    @model_validator(mode="after")
    def _grounded_requires_citations(self) -> TherapyResponse:
        if self.grounded and not self.citations:
            raise ValueError("a grounded response must cite at least one chunk")
        return self

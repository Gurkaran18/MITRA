"""Typed shared state for the MITRA agent graph and the user-facing reply.

Agents read this state and return partial updates; they never call each other. The
state holds message text only in fields excluded from ``repr``; nothing here is
logged. ``MitraReply`` is the only thing returned to callers: the reply, citations
drawn from retrieved evidence, task suggestions and safe metadata. No internal
reasoning is stored or returned.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from mitra.core.models.agents import EmotionLabel
from mitra.core.models.base import MitraModel
from mitra.core.models.evidence import EvidenceSet, LocatorValue, SourceCitation

DISCLAIMER: Final = (
    "MITRA offers general wellness support and educational information. It is not therapy, "
    "a diagnosis or a crisis service."
)
MAX_GRAPH_MESSAGE_CHARS: Final = 2000


AgentSource = Literal["llm", "deterministic", "fallback"]


class Intent(StrEnum):
    COPING = "coping"
    EDUCATION = "education"
    TASK = "task"


class AgentName(StrEnum):
    STRATEGY = "strategy"
    THERAPY_SUPPORT = "therapy_support"
    TASK = "task"


AGENT_ORDER: Final = (AgentName.STRATEGY, AgentName.THERAPY_SUPPORT, AgentName.TASK)


class EmotionAssessment(MitraModel):
    labels: tuple[EmotionLabel, ...] = Field(default=(), max_length=3)
    certainty: Literal["low", "moderate"]  # lexical cues only; never a probability
    cue_count: int = Field(ge=0)
    summary: str = Field(min_length=1, max_length=400, repr=False)


class RoutePlan(MitraModel):
    intents: tuple[Intent, ...] = ()
    agents: tuple[AgentName, ...] = Field(min_length=1, max_length=3)
    gentle: bool = False  # elevated distress: supportive only, no tasks or intense exercises
    retrieval_query: str = Field(min_length=1, repr=False)  # focused clause(s) for retrieval


class CitedSnippet(MitraModel):
    chunk_id: str
    text: str = Field(min_length=1, repr=False)  # excerpt used in the reply


class StrategyOutput(MitraModel):
    suggestions: tuple[str, ...] = Field(min_length=1, max_length=4)  # general, not sourced
    related: tuple[str, ...] = ()  # chunk IDs of approved resources mentioned


class TherapyOutput(MitraModel):
    grounded: bool
    snippets: tuple[CitedSnippet, ...] = ()
    general_note: str = Field(min_length=1, repr=False)


class TaskSuggestion(MitraModel):
    title: str = Field(min_length=1, max_length=160)
    steps: tuple[str, ...] = Field(min_length=1, max_length=6)
    duration_minutes: int = Field(ge=1, le=60)
    follow_up: str = Field(min_length=1, max_length=200)


class ReplyCitation(MitraModel):
    marker: int = Field(ge=1)
    chunk_id: str
    section_id: str
    source_id: str
    citation: SourceCitation
    locator: dict[str, LocatorValue]


class SafetyMeta(MitraModel):
    decision: str
    risk_level: str
    check_status: str
    profile: str
    template_id: str | None = None
    template_review_status: str | None = None
    output_violations: tuple[str, ...] = ()


class EvidenceMeta(MitraModel):
    used: bool
    index_label: str
    abstain_reason: str | None = None
    # "unavailable": the vector store failed and any evidence came from BM25 only
    dense_status: str = "not_used"


ReplyKind = Literal[
    "agents",
    "crisis_template",
    "degraded_template",
    "medical_boundary",
    "third_party_template",
    "fallback",
]


class MitraReply(MitraModel):
    reply_text: str = Field(min_length=1)
    kind: ReplyKind
    citations: tuple[ReplyCitation, ...] = ()
    tasks: tuple[TaskSuggestion, ...] = ()
    agents_run: tuple[AgentName, ...] = ()
    # Which implementation produced each section: "llm", "deterministic" or "fallback".
    agent_sources: dict[str, AgentSource] = Field(default_factory=dict)
    intents: tuple[Intent, ...] = ()
    safety: SafetyMeta
    evidence: EvidenceMeta
    disclaimer: str = DISCLAIMER


class MitraState(BaseModel):
    """LangGraph state. Mutable container of immutable parts; updates are partial dicts."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    message: str = Field(repr=False)
    route: str | None = None  # safety route
    safety_profile: str | None = None
    verdict: dict[str, object] | None = None  # SafetyVerdict dump (no text)
    emotion: EmotionAssessment | None = None
    plan: RoutePlan | None = None
    evidence: EvidenceSet | None = None
    strategy: StrategyOutput | None = None
    therapy: TherapyOutput | None = None
    task: TaskSuggestion | None = None
    failures: tuple[str, ...] = ()  # node names that failed (no messages)
    agent_sources: dict[str, AgentSource] = Field(
        default_factory=dict
    )  # agent -> llm|deterministic|fallback
    draft_text: str | None = Field(default=None, repr=False)
    draft_citations: tuple[ReplyCitation, ...] = ()
    reply: MitraReply | None = None
    steps: int = 0  # node counter: hard bound against loops

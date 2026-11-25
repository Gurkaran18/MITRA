"""Shared conversation state passed between graph nodes (ARCHITECTURE.md §3.1).

Each agent reads this state and returns a partial update; it never messages
another agent directly. Wiring into LangGraph happens in Phase 6.
"""

from __future__ import annotations

from pydantic import Field

from mitra.core.models.agents import EmotionReading, StrategyPlan, TherapyResponse
from mitra.core.models.base import MitraModel
from mitra.core.models.conversation import Message, UserInput
from mitra.core.models.retrieval import RetrievalResult
from mitra.core.models.safety import SafetyVerdict
from mitra.core.models.tasks import TaskRecommendation
from mitra.core.models.trace import NodeTrace

MAX_HISTORY_MESSAGES = 20


class ConversationState(MitraModel):
    user_input: UserInput
    history: tuple[Message, ...] = Field(default=(), max_length=MAX_HISTORY_MESSAGES)
    input_safety: SafetyVerdict | None = None
    emotion: EmotionReading | None = None
    strategy: StrategyPlan | None = None
    retrieval: RetrievalResult | None = None
    response: TherapyResponse | None = None
    tasks: tuple[TaskRecommendation, ...] = ()
    output_safety: SafetyVerdict | None = None
    trace: tuple[NodeTrace, ...] = ()

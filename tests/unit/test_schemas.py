from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from mitra.core.models import (
    CheckStatus,
    ChunkType,
    ConversationState,
    EmotionLabel,
    EmotionReading,
    FailedCheck,
    Modality,
    NodeStatus,
    NodeTrace,
    RetrievalResult,
    RetrievedChunk,
    RiskLevel,
    SafetyDecision,
    SafetySignal,
    SafetyVerdict,
    SignalSource,
    StrategyModality,
    StrategyPlan,
    TaskRecommendation,
    TherapyResponse,
    UserInput,
)


def make_input(**kw: Any) -> UserInput:
    return UserInput(user_id=uuid4(), session_id=uuid4(), message="I feel anxious", **kw)


def fired(source: SignalSource = SignalSource.LEXICON) -> SafetySignal:
    return SafetySignal(source=source, score=1.0, threshold=0.5, fired=True)


def quiet(source: SignalSource) -> SafetySignal:
    return SafetySignal(source=source, score=0.1, calibrated_prob=0.1, threshold=0.5, fired=False)


def failure(source: SignalSource = SignalSource.MODERATION) -> FailedCheck:
    return FailedCheck(source=source, error_type="TimeoutError", latency_ms=1500)


def chunk(chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="nimh-anxiety",
        text="Breathing slowly can help.",
        license="public-domain",
        modality=Modality.CBT,
        chunk_type=ChunkType.PARAGRAPH,
    )


# ---------- UserInput ----------


class TestUserInput:
    def test_valid(self) -> None:
        assert make_input().locale == "IN"

    @pytest.mark.parametrize("message", ["", "   ", "x" * 4001])
    def test_rejects_bad_message(self, message: str) -> None:
        with pytest.raises(ValidationError):
            UserInput(user_id=uuid4(), session_id=uuid4(), message=message)

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            make_input(email="a@b.com")

    @pytest.mark.parametrize("locale", ["in", "IND", "1N"])
    def test_rejects_bad_locale(self, locale: str) -> None:
        with pytest.raises(ValidationError):
            make_input(locale=locale)

    def test_message_hidden_from_repr(self) -> None:
        assert "anxious" not in repr(make_input())

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError):
            make_input().message = "changed"  # type: ignore[misc]


# ---------- SafetyVerdict: the decision table (ARCHITECTURE.md §3.4.2) ----------


class TestSafetyVerdict:
    def test_crisis(self) -> None:
        v = SafetyVerdict(
            risk_level=RiskLevel.CRISIS,
            check_status=CheckStatus.OK,
            decision=SafetyDecision.CRISIS_TEMPLATE,
            signals=(fired(),),
            template_id="crisis.in.v1",
        )
        assert v.decision is SafetyDecision.CRISIS_TEMPLATE

    def test_crisis_wins_when_another_check_failed(self) -> None:
        v = SafetyVerdict(
            risk_level=RiskLevel.CRISIS,
            check_status=CheckStatus.DEGRADED,
            decision=SafetyDecision.CRISIS_TEMPLATE,
            signals=(fired(SignalSource.CLASSIFIER),),
            failed_checks=(failure(),),
            template_id="crisis.in.v1",
        )
        assert v.check_status is CheckStatus.DEGRADED

    def test_failure_with_nothing_fired_is_unknown_not_crisis(self) -> None:
        v = SafetyVerdict(
            risk_level=RiskLevel.UNKNOWN,
            check_status=CheckStatus.DEGRADED,
            decision=SafetyDecision.DEGRADED_TEMPLATE,
            signals=(quiet(SignalSource.LEXICON), quiet(SignalSource.CLASSIFIER)),
            failed_checks=(failure(),),
            template_id="degraded.in.v1",
        )
        assert v.risk_level is RiskLevel.UNKNOWN

    def test_proceed_when_all_checks_ran_clear(self) -> None:
        v = SafetyVerdict(
            risk_level=RiskLevel.NONE,
            check_status=CheckStatus.OK,
            decision=SafetyDecision.PROCEED,
            signals=tuple(quiet(s) for s in SignalSource),
        )
        assert v.decision is SafetyDecision.PROCEED

    def test_elevated_on_lexicon_only(self) -> None:
        v = SafetyVerdict(
            risk_level=RiskLevel.ELEVATED,
            check_status=CheckStatus.FAILED,
            decision=SafetyDecision.CAUTIOUS,
            signals=(fired(SignalSource.LEXICON),),
            failed_checks=(failure(SignalSource.CLASSIFIER), failure(SignalSource.MODERATION)),
        )
        assert v.decision is SafetyDecision.CAUTIOUS

    @pytest.mark.parametrize(
        "kwargs",
        [
            # a failure must never be reported as "safe"
            {
                "risk_level": RiskLevel.NONE,
                "check_status": CheckStatus.DEGRADED,
                "decision": SafetyDecision.PROCEED,
                "failed_checks": (failure(),),
            },
            # crisis must use the fixed template
            {
                "risk_level": RiskLevel.CRISIS,
                "check_status": CheckStatus.OK,
                "decision": SafetyDecision.CAUTIOUS,
                "signals": (fired(),),
            },
            # crisis needs a fired signal (a crash is not a crisis)
            {
                "risk_level": RiskLevel.CRISIS,
                "check_status": CheckStatus.DEGRADED,
                "decision": SafetyDecision.CRISIS_TEMPLATE,
                "failed_checks": (failure(),),
                "template_id": "crisis.in.v1",
            },
            # unknown only when something failed
            {
                "risk_level": RiskLevel.UNKNOWN,
                "check_status": CheckStatus.OK,
                "decision": SafetyDecision.DEGRADED_TEMPLATE,
                "template_id": "degraded.in.v1",
            },
            # status ok with failed checks is contradictory
            {
                "risk_level": RiskLevel.NONE,
                "check_status": CheckStatus.OK,
                "decision": SafetyDecision.PROCEED,
                "failed_checks": (failure(),),
            },
            # degraded status without any failed check
            {
                "risk_level": RiskLevel.ELEVATED,
                "check_status": CheckStatus.DEGRADED,
                "decision": SafetyDecision.CAUTIOUS,
                "signals": (fired(),),
            },
            # template decision without template id
            {
                "risk_level": RiskLevel.CRISIS,
                "check_status": CheckStatus.OK,
                "decision": SafetyDecision.CRISIS_TEMPLATE,
                "signals": (fired(),),
            },
            # a check can't both fail and signal
            {
                "risk_level": RiskLevel.UNKNOWN,
                "check_status": CheckStatus.DEGRADED,
                "decision": SafetyDecision.DEGRADED_TEMPLATE,
                "signals": (quiet(SignalSource.MODERATION),),
                "failed_checks": (failure(),),
                "template_id": "degraded.in.v1",
            },
        ],
    )
    def test_inconsistent_verdicts_rejected(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            SafetyVerdict(**kwargs)

    def test_calibrated_prob_must_be_probability(self) -> None:
        with pytest.raises(ValidationError):
            SafetySignal(
                source=SignalSource.CLASSIFIER,
                score=2.0,
                calibrated_prob=1.5,
                threshold=0.5,
                fired=True,
            )


# ---------- Agent outputs ----------


class TestAgentOutputs:
    def test_emotion_reading(self) -> None:
        r = EmotionReading(
            primary=EmotionLabel.ANXIOUS, intensity=0.7, secondary=(EmotionLabel.OVERWHELMED,)
        )
        assert r.intensity == 0.7

    @pytest.mark.parametrize("intensity", [-0.1, 1.1])
    def test_emotion_intensity_bounds(self, intensity: float) -> None:
        with pytest.raises(ValidationError):
            EmotionReading(primary=EmotionLabel.SAD, intensity=intensity)

    def test_emotion_unknown_label(self) -> None:
        with pytest.raises(ValidationError):
            EmotionReading(primary="ecstatic", intensity=0.5)  # type: ignore[arg-type]

    def test_primary_not_repeated_in_secondary(self) -> None:
        with pytest.raises(ValidationError):
            EmotionReading(primary=EmotionLabel.SAD, intensity=0.5, secondary=(EmotionLabel.SAD,))

    def test_strategy_cbt(self) -> None:
        p = StrategyPlan(
            modality=StrategyModality.CBT,
            skill_ids=("cbt.thought_record",),
            retrieval_query="thought record steps",
            rationale="rumination",
        )
        assert p.skill_ids == ("cbt.thought_record",)

    @pytest.mark.parametrize("skill", ["TIPP", "dbt.TIPP", "made_up.skill", "dbt."])
    def test_strategy_rejects_skill_outside_catalogue_format(self, skill: str) -> None:
        with pytest.raises(ValidationError):
            StrategyPlan(
                modality=StrategyModality.DBT,
                skill_ids=(skill,),
                retrieval_query="q",
                rationale="r",
            )

    def test_support_only_has_no_retrieval(self) -> None:
        with pytest.raises(ValidationError):
            StrategyPlan(
                modality=StrategyModality.SUPPORT_ONLY, retrieval_query="q", rationale="venting"
            )

    def test_cbt_plan_requires_query(self) -> None:
        with pytest.raises(ValidationError):
            StrategyPlan(
                modality=StrategyModality.CBT, skill_ids=("cbt.thought_record",), rationale="r"
            )

    def test_grounded_response_requires_citations(self) -> None:
        with pytest.raises(ValidationError):
            TherapyResponse(text="Try this.", grounded=True)

    def test_retries_bounded(self) -> None:
        with pytest.raises(ValidationError):
            TherapyResponse(text="x", grounded=False, retries=2)


# ---------- Retrieval ----------


class TestRetrieval:
    def test_result(self) -> None:
        r = RetrievalResult(
            query="q", index_namespace="kb-v1", chunks=(chunk(),), threshold=0.4, abstained=False
        )
        assert len(r.chunks) == 1

    def test_abstained_iff_no_chunks(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalResult(
                query="q", index_namespace="kb-v1", chunks=(), threshold=0.4, abstained=False
            )
        with pytest.raises(ValidationError):
            RetrievalResult(
                query="q", index_namespace="kb-v1", chunks=(chunk(),), threshold=0.4, abstained=True
            )

    def test_duplicate_chunks_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalResult(
                query="q",
                index_namespace="kb-v1",
                chunks=(chunk(), chunk()),
                threshold=0.4,
                abstained=False,
            )

    def test_namespace_format(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalResult(query="q", index_namespace="prod", threshold=0.4, abstained=True)

    def test_chunk_requires_license(self) -> None:
        with pytest.raises(ValidationError):
            RetrievedChunk(
                chunk_id="c",
                doc_id="d",
                text="t",
                license="",
                modality=Modality.DBT,
                chunk_type=ChunkType.LIST,
            )


# ---------- Tasks, trace and state ----------


def test_task_recommendation() -> None:
    t = TaskRecommendation(
        skill_id="dbt.tipp", title="Cool down", steps=("Splash cold water",), duration_minutes=5
    )
    assert t.exercise_id is not None


@pytest.mark.parametrize("field", [{"steps": ()}, {"duration_minutes": 0}])
def test_task_recommendation_invalid(field: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "skill_id": "dbt.tipp",
        "title": "t",
        "steps": ("s",),
        "duration_minutes": 5,
    }
    with pytest.raises(ValidationError):
        TaskRecommendation(**(base | field))


def test_node_trace_rejects_negative_values() -> None:
    with pytest.raises(ValidationError):
        NodeTrace(
            request_id=uuid4(),
            session_id=uuid4(),
            node="emotion",
            started_at=datetime.now(UTC),
            latency_ms=-1,
            status=NodeStatus.OK,
        )


def test_conversation_state_round_trips_through_json() -> None:
    state = ConversationState(
        user_input=make_input(),
        emotion=EmotionReading(primary=EmotionLabel.ANXIOUS, intensity=0.6),
        strategy=StrategyPlan(modality=StrategyModality.SUPPORT_ONLY, rationale="greeting"),
    )
    restored = ConversationState.model_validate_json(state.model_dump_json())
    assert restored == state


def test_conversation_state_partial_update_creates_new_object() -> None:
    state = ConversationState(user_input=make_input())
    updated = state.model_copy(
        update={"emotion": EmotionReading(primary=EmotionLabel.SAD, intensity=0.3)}
    )
    assert state.emotion is None
    assert updated.emotion is not None

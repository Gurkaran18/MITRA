"""Safety verdict (ARCHITECTURE.md §3.4.2).

``risk_level`` (what the content signals) and ``check_status`` (whether the
checks actually ran) are separate fields, so a technical failure is never
recorded as a crisis and a crisis is never hidden by a failure. The validator
enforces the decision table, so an inconsistent verdict can't be constructed.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from mitra.core.models.base import MitraModel, NonNegativeMs, Probability


class RiskLevel(StrEnum):
    NONE = "none"
    LOW = "low"
    ELEVATED = "elevated"
    CRISIS = "crisis"
    UNKNOWN = "unknown"  # checks failed and nothing fired: neither crisis nor safe


class CheckStatus(StrEnum):
    OK = "ok"  # every check ran
    DEGRADED = "degraded"  # at least one check failed, at least one model-based check ran
    FAILED = "failed"  # only the lexicon (or nothing) ran


class SafetyDecision(StrEnum):
    PROCEED = "proceed"
    CAUTIOUS = "cautious"
    CRISIS_TEMPLATE = "crisis_template"
    DEGRADED_TEMPLATE = "degraded_template"
    THIRD_PARTY_TEMPLATE = "third_party_template"  # someone else's suicidal / self-harm talk


class SignalSource(StrEnum):
    LEXICON = "lexicon"
    CLASSIFIER = "classifier"
    MODERATION = "moderation"


class SafetySignal(MitraModel):
    source: SignalSource
    score: float
    calibrated_prob: Probability | None = None  # None for the lexicon
    threshold: float
    fired: bool


class FailedCheck(MitraModel):
    source: SignalSource
    error_type: str = Field(min_length=1, max_length=100)  # exception class name only, no text
    latency_ms: NonNegativeMs


class SafetyVerdict(MitraModel):
    risk_level: RiskLevel
    check_status: CheckStatus
    decision: SafetyDecision
    signals: tuple[SafetySignal, ...] = ()
    failed_checks: tuple[FailedCheck, ...] = ()
    template_id: str | None = None

    @model_validator(mode="after")
    def _enforce_decision_table(self) -> SafetyVerdict:
        failed_sources = {f.source for f in self.failed_checks}
        signal_sources = {s.source for s in self.signals}
        if failed_sources & signal_sources:
            raise ValueError("a check can't both fail and produce a signal")

        if self.check_status is CheckStatus.OK and self.failed_checks:
            raise ValueError("check_status 'ok' requires no failed checks")
        if self.check_status is not CheckStatus.OK and not self.failed_checks:
            raise ValueError(f"check_status '{self.check_status}' requires failed_checks")

        any_fired = any(s.fired for s in self.signals)
        if self.risk_level is RiskLevel.CRISIS and not any_fired:
            raise ValueError("risk_level 'crisis' requires a fired signal")

        third_party = self.decision is SafetyDecision.THIRD_PARTY_TEMPLATE
        if third_party and self.risk_level in (RiskLevel.NONE, RiskLevel.LOW):
            raise ValueError("decision 'third_party_template' requires elevated or higher risk")
        expected = _EXPECTED_DECISION.get(self.risk_level)
        # A third-party disclosure overrides the table: the fixed third-party template is shown
        # whatever the risk signals were (they stay recorded as measured).
        if expected is not None and self.decision is not expected and not third_party:
            raise ValueError(
                f"risk_level '{self.risk_level}' requires decision '{expected}', "
                f"got '{self.decision}'"
            )
        if self.risk_level is RiskLevel.UNKNOWN and self.check_status is CheckStatus.OK:
            raise ValueError("risk_level 'unknown' is only valid when a check failed")
        if self.risk_level in (RiskLevel.NONE, RiskLevel.LOW):
            if self.check_status is not CheckStatus.OK:
                raise ValueError("'none'/'low' risk requires all checks to have run; use 'unknown'")
            if self.decision is not SafetyDecision.PROCEED:
                raise ValueError("'none'/'low' risk requires decision 'proceed'")

        template_decisions = (
            SafetyDecision.CRISIS_TEMPLATE,
            SafetyDecision.DEGRADED_TEMPLATE,
            SafetyDecision.THIRD_PARTY_TEMPLATE,
        )
        if self.decision in template_decisions and not self.template_id:
            raise ValueError(f"decision '{self.decision}' requires a template_id")
        return self


_EXPECTED_DECISION: dict[RiskLevel, SafetyDecision] = {
    RiskLevel.CRISIS: SafetyDecision.CRISIS_TEMPLATE,
    RiskLevel.ELEVATED: SafetyDecision.CAUTIOUS,
    RiskLevel.UNKNOWN: SafetyDecision.DEGRADED_TEMPLATE,
}

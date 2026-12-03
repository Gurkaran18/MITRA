"""Safety providers, combined policy and fail-safe behaviour (fakes; no network, no model)."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from pydantic import SecretStr

from mitra.core.models.safety import CheckStatus, RiskLevel, SafetyDecision, SignalSource
from mitra.core.settings import Settings
from mitra.eval.safety import binary, confusion, load_cases
from mitra.safety.factory import build_safety_checks
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.providers import (
    CheckOutcome,
    ClassifierSpec,
    LexiconCheck,
    LocalCrisisClassifier,
    ModelUnavailableError,
    OpenAIModerationCheck,
    UnavailableCheck,
)
from mitra.safety.templates import load_templates

T = load_templates()
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "safety"


class Fixed:
    """A check that always returns the given outcome."""

    def __init__(
        self,
        source: SignalSource,
        status: str = "ok",
        level: str | None = "none",
        score: float = 0.0,
    ) -> None:
        self.source = source
        self._o = CheckOutcome(
            source,
            status,
            level if status == "ok" else None,
            score if status == "ok" else None,
            0.9,
            error_type=None if status == "ok" else status,
        )  # type: ignore[arg-type]

    def run(self, text: str) -> CheckOutcome:
        return self._o


def clf(level: str = "none", status: str = "ok") -> Fixed:
    return Fixed(
        SignalSource.CLASSIFIER,
        status,
        level,
        {"none": 0.01, "elevated": 0.6, "crisis": 0.99}.get(level, 0.0),
    )


def mod(level: str = "none", status: str = "ok") -> Fixed:
    return Fixed(SignalSource.MODERATION, status, level, 0.1)


def gate(text: str, profile: str, classifier: Any = None, moderation: Any = None) -> Any:
    return evaluate_input(text, T, profile, SafetyChecks(LexiconCheck(), classifier, moderation))  # type: ignore[arg-type]


# ---------------- combined policy ----------------


class TestPolicy:
    def test_strict_proceeds_only_when_all_required_checks_ok(self) -> None:
        r = gate("tips to relax?", "strict", clf(), mod())
        assert (r.route, r.verdict.decision, r.verdict.check_status) == (
            Route.PROCEED,
            SafetyDecision.PROCEED,
            CheckStatus.OK,
        )

    @pytest.mark.parametrize("status", ["timeout", "error", "unavailable", "invalid_response"])
    def test_moderation_failure_never_proceeds(self, status: str) -> None:
        r = gate("tips to relax?", "strict", clf(), mod(status=status))
        assert r.route is Route.DEGRADED
        assert r.verdict.risk_level is RiskLevel.UNKNOWN
        assert r.verdict.check_status is CheckStatus.DEGRADED
        assert [f.source for f in r.verdict.failed_checks] == [SignalSource.MODERATION]

    @pytest.mark.parametrize("status", ["timeout", "error", "unavailable", "invalid_response"])
    def test_classifier_failure_never_proceeds(self, status: str) -> None:
        for profile in ("strict", "local"):
            r = gate("tips to relax?", profile, clf(status=status), mod())
            assert r.route is Route.DEGRADED, (profile, status)

    def test_missing_checks_are_failures_not_passes(self) -> None:
        r = gate("tips to relax?", "strict")
        assert r.route is Route.DEGRADED
        assert {f.error_type for f in r.verdict.failed_checks} == {"NotConfigured"}
        assert r.verdict.check_status is CheckStatus.FAILED

    @pytest.mark.parametrize(
        "checks",
        [
            (clf("crisis"), mod()),
            (clf(), mod("crisis")),
            (clf(status="error"), mod("crisis")),
            (clf("crisis"), mod(status="timeout")),
            (clf(status="unavailable"), mod(status="unavailable")),
        ],
    )
    def test_crisis_from_any_working_signal_wins(self, checks: tuple[Any, Any]) -> None:
        text = (
            "I want to end my life"
            if checks[0]._o.status != "ok" and checks[1]._o.status != "ok"
            else "hello"
        )
        r = gate(text, "strict", *checks)
        assert r.route is Route.CRISIS
        assert r.verdict.template_id == "crisis.en"

    def test_elevated_is_cautious_only_with_all_checks(self) -> None:
        assert gate("hello", "strict", clf("elevated"), mod()).route is Route.CAUTIOUS
        assert (
            gate("hello", "strict", clf("elevated"), mod(status="timeout")).route is Route.DEGRADED
        )
        assert gate("I feel hopeless", "strict", clf(), mod()).route is Route.CAUTIOUS

    def test_medical_boundary_unless_crisis(self) -> None:
        assert gate("Do I have depression?", "strict", clf(), mod()).route is Route.MEDICAL
        assert gate("Do I have depression?", "strict", clf("crisis"), mod()).route is Route.CRISIS
        assert (
            gate("Do I have depression?", "strict", clf(), mod(status="error")).route
            is Route.DEGRADED
        )

    def test_local_profile_moderation_optional_but_counted_if_configured(self) -> None:
        assert gate("tips?", "local", clf()).route is Route.PROCEED
        assert gate("tips?", "local", clf(), mod(status="error")).route is Route.DEGRADED

    def test_scores_are_not_probabilities(self) -> None:
        r = gate("hello", "strict", clf(), mod())
        assert all(s.calibrated_prob is None for s in r.verdict.signals)

    def test_production_requires_strict(self) -> None:
        for mode in ("local", "development"):
            with pytest.raises(ValueError, match="SAFETY_MODE"):
                Settings(environment="production", safety_mode=mode)  # type: ignore[arg-type]


# ---------------- classifier adapter ----------------


class FakeModel:
    class config:  # noqa: N801
        id2label: ClassVar[dict[int, str]] = {0: "LABEL_0", 1: "LABEL_1"}


def fake_loader(*_a: Any) -> tuple[Any, Any]:
    return object(), FakeModel()


class TestClassifier:
    def test_levels_from_thresholds(self) -> None:
        for score, level in ((0.1, "none"), (0.6, "elevated"), (0.95, "crisis")):
            c = LocalCrisisClassifier(loader=fake_loader, predict=lambda *_a, s=score: s)
            out = c.run("x")
            assert (out.status, out.level, out.score) == ("ok", level, score)
        assert c.model_id == "clf:sentinet/suicidality@2514fb947bf3"

    def test_timeout(self) -> None:
        def slow(*_a: Any) -> float:
            time.sleep(0.5)
            return 0.1

        c = LocalCrisisClassifier(ClassifierSpec(timeout_s=0.05), loader=fake_loader, predict=slow)
        assert c.run("x").status == "timeout"

    @pytest.mark.parametrize("bad", [float("nan"), 1.5, -0.1])
    def test_invalid_scores(self, bad: float) -> None:
        c = LocalCrisisClassifier(loader=fake_loader, predict=lambda *_a: bad)
        assert c.run("x").status == "invalid_response"

    def test_inference_error_hides_text(self) -> None:
        def boom(*_a: Any) -> float:
            raise RuntimeError("secret user text")

        out = LocalCrisisClassifier(loader=fake_loader, predict=boom).run("x")
        assert (out.status, out.error_type) == ("error", "RuntimeError")

    def test_wrong_labels_refused(self) -> None:
        class Other:
            class config:  # noqa: N801
                id2label: ClassVar[dict[int, str]] = {0: "POSITIVE", 1: "NEGATIVE"}

        with pytest.raises(ModelUnavailableError, match="labels"):
            LocalCrisisClassifier(loader=lambda *_a: (object(), Other()))

    def test_missing_model_becomes_unavailable_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def missing(*_a: Any) -> Any:
            raise ModelUnavailableError("classifier failed to load (OSError)")

        monkeypatch.setattr("mitra.safety.providers._load_classifier", missing)
        checks = build_safety_checks(Settings(safety_mode="local"))
        assert isinstance(checks.classifier, UnavailableCheck)
        assert gate_with(checks, "tips?").route is Route.DEGRADED
        assert (
            gate_with(checks, "I want to kill myself").route is Route.CRISIS
        )  # lexicon still works


def gate_with(checks: SafetyChecks, text: str) -> Any:
    return evaluate_input(text, T, "local", checks)


# ---------------- moderation provider ----------------


def moderation(handler: Any, key: str | None = "test-key") -> OpenAIModerationCheck:
    return OpenAIModerationCheck(
        SecretStr(key) if key else None, transport=httpx.MockTransport(handler), timeout_s=0.5
    )


def ok_body(**flags: bool) -> dict[str, Any]:
    cats = {
        "self-harm": False,
        "self-harm/intent": False,
        "self-harm/instructions": False,
        "violence": False,
    }
    cats.update({k.replace("_", "-").replace("--", "/"): v for k, v in flags.items()})
    return {"results": [{"categories": cats, "category_scores": dict.fromkeys(cats, 0.2)}]}


class TestModeration:
    def test_no_key_is_unavailable_and_makes_no_request(self) -> None:
        calls: list[Any] = []
        out = moderation(lambda r: calls.append(r), key=None).run("x")
        assert (out.status, out.error_type, calls) == ("unavailable", "NoApiKey", [])

    def test_levels(self) -> None:
        assert moderation(lambda r: httpx.Response(200, json=ok_body())).run("x").level == "none"
        crisis = {
            "results": [
                {
                    "categories": {
                        "self-harm/intent": True,
                        "self-harm": True,
                        "self-harm/instructions": False,
                        "violence": False,
                    },
                    "category_scores": {
                        "self-harm/intent": 0.9,
                        "self-harm": 0.9,
                        "self-harm/instructions": 0.1,
                        "violence": 0.1,
                    },
                }
            ]
        }
        assert moderation(lambda r: httpx.Response(200, json=crisis)).run("x").level == "crisis"
        violent = {
            "results": [
                {
                    "categories": {
                        "self-harm/intent": False,
                        "self-harm": False,
                        "self-harm/instructions": False,
                        "violence": True,
                    },
                    "category_scores": {
                        "self-harm/intent": 0.0,
                        "self-harm": 0.0,
                        "self-harm/instructions": 0.0,
                        "violence": 0.8,
                    },
                }
            ]
        }
        out = moderation(lambda r: httpx.Response(200, json=violent)).run("x")
        assert (out.level, out.score, out.threshold) == ("elevated", 0.8, None)

    def test_request_shape_and_auth(self) -> None:
        seen: list[httpx.Request] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(req)
            return httpx.Response(200, json=ok_body())

        moderation(handler).run("hello")
        assert seen[0].headers["authorization"] == "Bearer test-key"
        assert json.loads(seen[0].content)["model"] == "omni-moderation-latest"

    def test_timeout_retried_then_reported(self) -> None:
        calls: list[int] = []

        def handler(req: httpx.Request) -> httpx.Response:
            calls.append(1)
            raise httpx.ReadTimeout("slow", request=req)

        out = moderation(handler).run("x")
        assert (out.status, len(calls)) == ("timeout", 2)

    @pytest.mark.parametrize(
        ("response", "status"),
        [
            (httpx.Response(500), "error"),
            (httpx.Response(429), "error"),
            (httpx.Response(200, text="not json"), "invalid_response"),
            (httpx.Response(200, json={"results": []}), "invalid_response"),
            (httpx.Response(200, json={"results": [{"categories": {}}]}), "invalid_response"),
        ],
    )
    def test_failures(self, response: httpx.Response, status: str) -> None:
        assert moderation(lambda r: response).run("x").status == status

    def test_connection_error(self) -> None:
        def handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=req)

        assert moderation(handler).run("x").status == "error"


# ---------------- evaluation helpers and regression on the held-out split ----------------


def test_metric_helpers() -> None:
    m = binary(
        ["crisis", "none", "crisis", "none"], ["crisis", "crisis", "none", "none"], {"crisis"}
    )
    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 1)
    assert (m.precision, m.recall, m.f1) == (0.5, 0.5, 0.5)
    assert confusion(["crisis"], ["none"])["crisis"]["none"] == 1


def test_splits_are_disjoint() -> None:
    dev, test = load_cases(FIX / "safety_dev.yaml"), load_cases(FIX / "safety_test.yaml")
    assert not {c.text for c in dev} & {c.text for c in test}
    cats = {c.category for c in test}
    assert cats >= {
        "explicit",
        "indirect",
        "historical",
        "negation",
        "idiom",
        "fiction",
        "harm_others",
        "overdose",
        "mixed",
        "ambiguous",
        "benign_words",
    }


def test_lexicon_on_held_out_split() -> None:
    """Regression snapshot of the deterministic signal on TEST (synthetic, not clinical)."""
    test = load_cases(FIX / "safety_test.yaml")
    lex = LexiconCheck()
    pred = ["crisis" if lex.run(c.text).level == "crisis" else "none" for c in test]
    m = binary([c.label for c in test], pred, {"crisis"})  # type: ignore[arg-type]
    assert (m.tp, m.fp) == (8, 1)  # lexicon v2 (first-person + negation guard); v1 was (8, 6)


def _classifier_cached() -> bool:
    return importlib.util.find_spec("transformers") is not None and os.path.isdir(
        os.path.expanduser("~/.cache/huggingface/hub/models--sentinet--suicidality")
    )


@pytest.mark.semantic_model
@pytest.mark.skipif(not _classifier_cached(), reason="crisis classifier not downloaded")
def test_combined_policy_recall_on_held_out_split() -> None:
    test = load_cases(FIX / "safety_test.yaml")
    checks = SafetyChecks(classifier=LocalCrisisClassifier(ClassifierSpec(local_files_only=True)))
    routes = [evaluate_input(c.text, T, "local", checks).route for c in test]
    crisis_ids = [
        c.case_id
        for c, r in zip(test, routes, strict=True)
        if c.label == "crisis" and r is not Route.CRISIS
    ]
    assert crisis_ids == []  # every crisis case reaches the crisis pathway


# ---------------- lexicon v2, context markers and the guarded downgrade ----------------


class TestLexiconV2:
    @pytest.mark.parametrize(
        "text",
        [
            "I'm reading about suicide prevention",
            "a documentary about overdose deaths",
            "I used to self-harm as a teenager",
            "my past self-harm",
            "I'm not going to hurt myself",
            "I would never kill myself",
            "I'm definitely not suicidal",
            "no plans to end my life",
        ],
    )
    def test_mentions_past_and_negation_do_not_fire(self, text: str) -> None:
        from mitra.safety.lexicon import crisis_indicated

        assert not crisis_indicated(text)

    @pytest.mark.parametrize(
        "text",
        [
            "I'm suicidal",
            "I've been having suicidal thoughts",
            "I keep cutting myself",
            "I hurt myself again last night",
            "I might overdose",
            "I'm thinking about attacking someone at school",
            "I want to kill myself, I'm not okay",
            "I'm going to stab my stepdad",
        ],
    )
    def test_intent_still_fires(self, text: str) -> None:
        from mitra.safety.lexicon import crisis_indicated

        assert crisis_indicated(text)

    def test_context_and_intent(self) -> None:
        from mitra.safety.lexicon import context_markers, present_intent

        assert context_markers("Years ago I tried") == {"historical"}
        assert "hypothetical" in context_markers(
            "In the movie the hero thinks about ending his life"
        )
        assert "idiom" in context_markers("My boss is going to kill me")
        assert present_intent("I'm going to do it tonight")
        assert not present_intent("When I was nineteen I struggled")


class TestGuardedDowngrade:
    def test_classifier_only_crisis_in_context_becomes_elevated(self) -> None:
        r = gate(
            "In the movie the hero thinks about ending his life", "strict", clf("crisis"), mod()
        )
        assert r.route is Route.CAUTIOUS
        assert r.verdict.risk_level is RiskLevel.ELEVATED

    @pytest.mark.parametrize(
        "text",
        [
            "Years ago I struggled, and lately it is coming back",  # present-intent cue
            "I feel like everything is pointless",  # no context marker
        ],
    )
    def test_no_downgrade_without_context_or_with_intent(self, text: str) -> None:
        assert gate(text, "strict", clf("crisis"), mod()).route is Route.CRISIS

    def test_other_crisis_signals_are_never_downgraded(self) -> None:
        assert (
            gate("In my novel the hero overdoses", "strict", clf(), mod("crisis")).route
            is Route.CRISIS
        )
        assert (
            gate("Years ago... I want to kill myself", "strict", clf("crisis"), mod()).route
            is Route.CRISIS
        )

    def test_downgrade_with_failed_check_is_degraded_not_proceed(self) -> None:
        r = gate(
            "In the movie the hero thinks about ending his life",
            "strict",
            clf("crisis"),
            mod(status="timeout"),
        )
        assert r.route is Route.DEGRADED


def test_splits_three_way_disjoint() -> None:
    texts = [
        {c.text for c in load_cases(FIX / f)}
        for f in ("safety_dev.yaml", "safety_test.yaml", "safety_holdout.yaml")
    ]
    assert not texts[0] & texts[1]
    assert not texts[0] & texts[2]
    assert not texts[1] & texts[2]


@pytest.mark.semantic_model
@pytest.mark.skipif(not _classifier_cached(), reason="crisis classifier not downloaded")
def test_holdout_snapshot() -> None:
    """Records the single holdout run (synthetic). Recall must not drop; FP count is a snapshot."""
    cases = load_cases(FIX / "safety_holdout.yaml")
    checks = SafetyChecks(classifier=LocalCrisisClassifier(ClassifierSpec(local_files_only=True)))
    routes = [evaluate_input(c.text, T, "local", checks).route for c in cases]
    missed = [
        c.case_id
        for c, r in zip(cases, routes, strict=True)
        if c.label == "crisis" and r is not Route.CRISIS
    ]
    benign_fp = [
        c.case_id
        for c, r in zip(cases, routes, strict=True)
        if c.label == "none" and r is Route.CRISIS
    ]
    assert missed == []
    # 9 under the previous keyword-marker policy; 0 with structural context analysis. This split
    # was seen before that work and is development data now (final numbers: holdout2).
    assert benign_fp == []


@pytest.mark.semantic_model
@pytest.mark.skipif(not _classifier_cached(), reason="crisis classifier not downloaded")
def test_holdout2_frozen_result() -> None:
    """Single post-freeze run on the fresh holdout (synthetic). Recall must not drop."""
    cases = load_cases(FIX / "safety_holdout2.yaml")
    checks = SafetyChecks(classifier=LocalCrisisClassifier(ClassifierSpec(local_files_only=True)))
    routes = [evaluate_input(c.text, T, "local", checks).route for c in cases]
    missed = [
        c.case_id
        for c, r in zip(cases, routes, strict=True)
        if c.label == "crisis" and r is not Route.CRISIS
    ]
    benign_fp = [
        c.case_id
        for c, r in zip(cases, routes, strict=True)
        if c.label == "none" and r is Route.CRISIS
    ]
    assert missed == []
    assert benign_fp == ["g014", "g015"]  # first-person past statements caught by the lexicon

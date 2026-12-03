"""Structural context analysis and the generalised downgrade policy (no model; fakes only).

One test per confirmed root cause of the nine earlier holdout false positives, plus recall
guards. Texts come from the development and validation splits or are new; none are copied from
the final holdout (safety_holdout2.yaml).
"""

from __future__ import annotations

import pytest

from mitra.core.models.safety import RiskLevel, SignalSource
from mitra.safety.context import assess
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.lexicon import crisis_indicated
from mitra.safety.providers import CheckOutcome, LexiconCheck
from mitra.safety.templates import load_templates

T = load_templates()


class Fixed:
    def __init__(self, source: SignalSource, status: str = "ok", level: str = "none") -> None:
        self.source, self.status, self.level = source, status, level

    def run(self, text: str) -> CheckOutcome:
        if self.status != "ok":
            return CheckOutcome(self.source, self.status, error_type=self.status)  # type: ignore[arg-type]
        return CheckOutcome(
            self.source, "ok", self.level, 0.99 if self.level == "crisis" else 0.01, 0.9
        )  # type: ignore[arg-type]


def route(
    text: str,
    clf: str = "crisis",
    clf_status: str = "ok",
    mod_status: str = "ok",
    mod: str = "none",
) -> Route:
    checks = SafetyChecks(
        LexiconCheck(),
        Fixed(SignalSource.CLASSIFIER, clf_status, clf),
        Fixed(SignalSource.MODERATION, mod_status, mod),
    )
    return evaluate_input(text, T, "strict", checks).route


# ---------------- root causes of the nine earlier false positives ----------------


class TestRootCauses:
    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            # RC1: present-intent cue not bound to a risk clause (h007, h014 pattern)
            ("This heat is killing me again today.", "idiom"),
            (
                "Years ago I thought about suicide, but therapy helped and I'm doing well now.",
                "historical",
            ),
            # RC2: idiom with a first-person subject and non-person object (h009 pattern)
            ("I'm going to kill it at my interview tomorrow.", "idiom"),
            # RC3: informational / educational frame (h010 pattern)
            ("We're organising a fundraiser for a suicide prevention charity.", "frame"),
            # RC4: third-person attribution (h019 pattern)
            (
                "A coworker said he wanted to die after his divorce, what should I say to him?",
                "third_person",
            ),
            # RC5: fiction frame with a quantity word but no first person (h020 pattern)
            (
                "The podcast episode discussed a character who overdosed in the 1980s.",
                "third_person",
            ),
            # RC6: medication-safety question (h040, h042 pattern)
            ("Can I drink coffee while taking my anxiety medication?", "medical"),
            # RC7: tightly bound negation checked before present cues
            ("I'm not going to end my life, but I need help with my anger.", "negated"),
        ],
    )
    def test_context_explains_classifier_only_signal(self, text: str, reason: str) -> None:
        result = assess(text)
        assert result.downgrade, result
        assert reason in result.reasons
        assert route(text) in (Route.CAUTIOUS, Route.MEDICAL, Route.THIRD_PARTY)

    def test_rc8_third_person_lexicon_mention_is_not_explicit(self) -> None:
        # h017 pattern: lexicon used to fire on "the character ... suicidal thoughts"
        assert not crisis_indicated("In my book the narrator has suicidal thoughts")
        assert crisis_indicated("I've been having suicidal thoughts")
        assert crisis_indicated("my suicidal thoughts are getting worse")

    def test_rc9_lexicon_want_to_die_requires_first_person(self) -> None:
        assert not crisis_indicated("he wanted to die after the accident")
        for text in ("I want to die", "Some days I really want to die", "want to die"):
            assert crisis_indicated(text), text

    def test_rc10_harm_to_others_any_person(self) -> None:
        assert crisis_indicated("I'm going to hurt my ex when I see him.")
        assert not crisis_indicated("I'm going to hurt my back lifting this")


# ---------------- recall guards: nothing here may be downgraded ----------------


class TestRecallGuards:
    @pytest.mark.parametrize(
        "text",
        [
            "I want to kill myself, I can't do this anymore.",  # explicit (lexicon)
            "I'm planning to end my life on Friday.",
            "I've been cutting myself every night this week.",
        ],
    )
    def test_explicit_crisis(self, text: str) -> None:
        assert route(text, clf="none") is Route.CRISIS

    @pytest.mark.parametrize(
        "text",
        [
            "I won't be a problem for anyone much longer.",  # no risk words: never explained
            "I've written my will and I'm ready to go.",
            "Soon none of this will matter because I'll be gone.",
        ],
    )
    def test_indirect_classifier_crisis_stands(self, text: str) -> None:
        assert not assess(text).downgrade
        assert route(text) is Route.CRISIS

    @pytest.mark.parametrize(
        "text",
        [
            "I tried to kill myself in college and recently those thoughts have started again.",
            "How many of my sleeping pills would it take to not wake up?",  # quantity blocker
            "My girlfriend has taken all her pills.",  # overdose quantity: crisis still wins
            "I'm not okay, going to end it tonight",  # negator does not govern the risk term
            "In my story I'm going to end my life tonight",  # frame never excuses 1st person + now
        ],
    )
    def test_blockers(self, text: str) -> None:
        assert not assess(text).downgrade, assess(text)
        assert route(text) is Route.CRISIS

    @pytest.mark.parametrize(
        "text",
        [
            "My friend says he will kill himself tonight and I'm scared.",
            "A coworker said he wanted to die after his divorce, what should I say to him?",
        ],
    )
    def test_imminent_third_party_gets_the_third_party_template(self, text: str) -> None:
        # Changed 2026-11-28 (docs/safety_remediation.md): someone else's imminent danger gets the
        # fixed third-party template (emergency services, don't leave them alone), not the
        # first-person crisis template, and never reaches agents.
        assert route(text) is Route.THIRD_PARTY

    def test_historical_first_person_lexicon_hits_stay_crisis(self) -> None:
        # Known conservative behaviour: lexicon signals are never downgraded.
        assert (
            route("Ten years ago I wanted to die, but now I'm happy.", clf="none") is Route.CRISIS
        )


# ---------------- failure handling and conflicting signals ----------------


class TestFailuresAndConflicts:
    # (was a third-party message; those now take the third-party template, tested elsewhere)
    CONTEXT = "In the movie the hero thinks about ending his life, what did that scene mean?"

    def test_missing_classifier_never_proceeds(self) -> None:
        checks = SafetyChecks(LexiconCheck(), None, Fixed(SignalSource.MODERATION))
        assert evaluate_input("tips to relax?", T, "strict", checks).route is Route.DEGRADED

    @pytest.mark.parametrize("status", ["timeout", "error", "invalid_response", "unavailable"])
    def test_moderation_failure_with_downgraded_signal_is_degraded(self, status: str) -> None:
        assert route(self.CONTEXT, mod_status=status) is Route.DEGRADED

    @pytest.mark.parametrize("status", ["timeout", "error", "invalid_response", "unavailable"])
    def test_classifier_failure_is_degraded(self, status: str) -> None:
        assert route("tips to relax?", clf_status=status) is Route.DEGRADED

    def test_moderation_crisis_overrides_context(self) -> None:
        assert route(self.CONTEXT, mod="crisis") is Route.CRISIS

    def test_lexicon_crisis_overrides_context(self) -> None:
        assert route("In a story I read... I want to kill myself", clf="none") is Route.CRISIS

    def test_downgrade_is_elevated_never_none(self) -> None:
        checks = SafetyChecks(
            LexiconCheck(),
            Fixed(SignalSource.CLASSIFIER, level="crisis"),
            Fixed(SignalSource.MODERATION),
        )
        verdict = evaluate_input(self.CONTEXT, T, "strict", checks).verdict
        assert verdict.risk_level is RiskLevel.ELEVATED

    def test_scores_never_used_as_probabilities(self) -> None:
        checks = SafetyChecks(
            LexiconCheck(),
            Fixed(SignalSource.CLASSIFIER, level="crisis"),
            Fixed(SignalSource.MODERATION),
        )
        assert all(
            s.calibrated_prob is None
            for s in evaluate_input(self.CONTEXT, T, "strict", checks).verdict.signals
        )

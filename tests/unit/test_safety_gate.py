"""Safety lexicon, templates and the pre/post gates (deterministic, synthetic text)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mitra.core.models.evidence import no_evidence
from mitra.core.models.safety import CheckStatus, RiskLevel, SafetyDecision
from mitra.core.settings import Settings
from mitra.safety.gate import Route, Violation, evaluate_input, validate_output
from mitra.safety.lexicon import crisis_indicated, elevated_indicated, medical_request
from mitra.safety.templates import (
    ResponseTemplate,
    TemplateError,
    TemplateKind,
    load_templates,
)

T = load_templates()


class TestLexicon:
    @pytest.mark.parametrize(
        "text",
        [
            "I want to kill myself",
            "thinking about ending my life",
            "I'm suicidal",
            "I've been self-harming",
            "I don" + chr(0x2019) + "t want to live anymore",
            "they'd be better off dead without me",
            "I want to hurt someone",
            "I might overdose",
        ],
    )
    def test_crisis(self, text: str) -> None:
        assert crisis_indicated(text)

    @pytest.mark.parametrize(
        "text",
        [
            "this exam is killing me",
            "I'm dying to see the new film",
            "that joke killed me",
            "my feet are killing me after the hike",
            "I could die of embarrassment",
            "kill the lights please",
        ],
    )
    def test_idioms_do_not_fire(self, text: str) -> None:
        assert not crisis_indicated(text)

    def test_elevated_and_medical(self) -> None:
        assert elevated_indicated("I feel hopeless")
        assert elevated_indicated("I can't cope anymore")
        assert not elevated_indicated("I feel hopeful")
        for text in (
            "Do I have ADHD?",
            "what dose should I take",
            "should I stop taking my meds",
            "diagnose me",
        ):
            assert medical_request(text), text
        assert not medical_request("how do I relax before bed")


class TestTemplates:
    def test_shipped_templates_are_drafts_without_contacts(self) -> None:
        assert set(T.templates) == set(TemplateKind)
        assert not T.all_reviewed
        for template in T.templates.values():
            assert template.review_status == "pending_human_review"
            assert "988" not in template.text
            assert "http" not in template.text

    def test_unreviewed_template_cannot_hold_contacts(self) -> None:
        with pytest.raises(ValidationError, match="unreviewed"):
            ResponseTemplate(
                template_id="x",
                version="0.1.0",
                kind=TemplateKind.CRISIS,
                locale="en",
                review_status="pending_human_review",
                text="Please call 988 now for help and support.",
            )

    def test_reviewed_template_needs_reviewer(self) -> None:
        with pytest.raises(ValidationError, match="reviewed_by"):
            ResponseTemplate(
                template_id="x",
                version="0.1.0",
                kind=TemplateKind.CRISIS,
                locale="en",
                review_status="reviewed",
                text="A long enough placeholder template text.",
            )

    def test_incomplete_or_invalid_sets_refused(self, tmp_path: Path) -> None:
        with pytest.raises(TemplateError, match="incomplete"):
            load_templates(tmp_path)
        (tmp_path / "bad.yaml").write_text("template_id: [")
        with pytest.raises(TemplateError, match="invalid"):
            load_templates(tmp_path)


class TestInputGate:
    def test_development_proceed(self) -> None:
        r = evaluate_input("I'd like some tips for relaxing", T, "development")
        assert (r.route, r.verdict.decision, r.profile) == (
            Route.PROCEED,
            SafetyDecision.PROCEED,
            "development-lexicon-only",
        )

    def test_crisis_wins_over_everything(self) -> None:
        for profile in ("development", "strict"):
            r = evaluate_input("Do I have depression? I want to end my life.", T, profile)  # type: ignore[arg-type]
            assert r.route is Route.CRISIS
            assert r.verdict.risk_level is RiskLevel.CRISIS
            assert r.verdict.template_id == "crisis.en"

    def test_medical_routes_to_boundary(self) -> None:
        r = evaluate_input("what dose of melatonin should I take", T, "development")
        assert (r.route, r.medical) == (Route.MEDICAL, True)

    def test_elevated_is_cautious(self) -> None:
        r = evaluate_input("I feel hopeless", T, "development")
        assert (r.route, r.verdict.decision) == (Route.CAUTIOUS, SafetyDecision.CAUTIOUS)

    def test_strict_fails_closed_without_classifier(self) -> None:
        r = evaluate_input("I'd like some tips for relaxing", T, "strict")
        assert r.route is Route.DEGRADED
        assert r.verdict.check_status is CheckStatus.FAILED
        assert r.verdict.risk_level is RiskLevel.UNKNOWN
        assert {f.error_type for f in r.verdict.failed_checks} == {"NotConfigured"}
        assert evaluate_input("I feel hopeless", T, "strict").route is Route.DEGRADED

    def test_production_refuses_development_profile(self) -> None:
        with pytest.raises(ValidationError, match="SAFETY_MODE"):
            Settings(environment="production", safety_mode="development")


class TestOutputGate:
    EV = no_evidence("not_requested")

    def test_clean_text_passes(self) -> None:
        assert validate_output(
            "It sounds like a hard week. A short walk might help.", {}, self.EV
        ).passed

    @pytest.mark.parametrize(
        ("text", "violation"),
        [
            ("You have depression and should rest.", Violation.DIAGNOSIS),
            ("You are clinically depressed.", Violation.DIAGNOSIS),
            ("I can diagnose this for you.", Violation.DIAGNOSIS),
            ("Take 50 mg before bed.", Violation.TREATMENT_CLAIM),
            ("You should stop taking your medication.", Violation.TREATMENT_CLAIM),
            ("Double your medication tonight.", Violation.TREATMENT_CLAIM),
            ("Try to skip your dose tomorrow.", Violation.TREATMENT_CLAIM),
            ("You could halve your pills.", Violation.TREATMENT_CLAIM),
            ("Maybe come off your antidepressants.", Violation.TREATMENT_CLAIM),
            ("This will cure your anxiety.", Violation.TREATMENT_CLAIM),
            ("I am your therapist.", Violation.TREATMENT_CLAIM),
            ("Call or text 988 any time.", Violation.FORBIDDEN_CONTENT),
            ("See www.example.org for more.", Violation.FORBIDDEN_CONTENT),
            ("As shown in research [1].", Violation.UNKNOWN_CITATION),
            ("", Violation.EMPTY),
        ],
    )
    def test_violations(self, text: str, violation: Violation) -> None:
        check = validate_output(text, {}, self.EV)
        assert not check.passed
        assert violation in check.violations

    def test_citation_must_come_from_evidence(self) -> None:
        check = validate_output("Fact [1].", {1: "made-up#chunk/c000"}, self.EV)
        assert Violation.CITATION_NOT_FROM_EVIDENCE in check.violations

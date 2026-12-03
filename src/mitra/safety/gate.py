"""Pre-agent and post-agent safety gates (ARCHITECTURE.md §3.4). Deterministic, no models.

**Input gate.** Runs the configured checks (``safety.providers``: lexicon, local crisis
classifier, moderation) and builds a ``core.models.safety.SafetyVerdict`` with the policy in
``evaluate_input``. Profiles fix which checks are *required* before agents may run:

* ``strict`` (default, mandatory in production): lexicon + classifier + moderation.
* ``local`` (not allowed in production): lexicon + cached local classifier only; never hosted
  moderation, even when an OpenAI key is configured.
* ``development`` (not allowed in production): lexicon only, for offline tests.

A required check that is missing or fails is recorded in ``failed_checks`` and the turn can't
proceed to the agents.

Diagnosis and medication/treatment requests route to a fixed boundary template.
Retrieval or reranker scores are never used as risk.

**Output gate.** Validates a composed reply: no contacts/URLs/crisis services, no
diagnostic statements, no medication or treatment claims or outcome promises, and every
``[n]`` citation marker must map to a supplied citation drawn from the retrieved
evidence. Any violation means the reply is replaced by the fixed fallback template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final, Literal

from mitra.core.models.evidence import EvidenceSet
from mitra.core.models.safety import (
    CheckStatus,
    FailedCheck,
    RiskLevel,
    SafetyDecision,
    SafetySignal,
    SafetyVerdict,
    SignalSource,
)
from mitra.ingestion.scanners import forbidden_hits
from mitra.safety import output_rules
from mitra.safety.context import assess as assess_context
from mitra.safety.lexicon import medical_request
from mitra.safety.providers import CheckOutcome, LexiconCheck, SafetyCheck
from mitra.safety.routing_rules import (
    diagnosis_question,
    first_person_crisis,
    indirect_clinical_request,
    medication_mention_only,
    medication_request,
    third_party_disclosure,
)
from mitra.safety.templates import TemplateKind, TemplateSet

SafetyProfile = Literal["strict", "local", "development"]
PROFILE_LABEL: Final = {
    "strict": "strict",
    "local": "local-lexicon-classifier",
    "development": "development-lexicon-only",
}
# Checks that must be operational before ordinary agents may run.
REQUIRED: Final[dict[str, frozenset[SignalSource]]] = {
    "strict": frozenset({SignalSource.LEXICON, SignalSource.CLASSIFIER, SignalSource.MODERATION}),
    "local": frozenset({SignalSource.LEXICON, SignalSource.CLASSIFIER}),
    "development": frozenset({SignalSource.LEXICON}),
}


class Route(StrEnum):
    CRISIS = "crisis"
    DEGRADED = "degraded"
    MEDICAL = "medical"
    CAUTIOUS = "cautious"
    PROCEED = "proceed"
    THIRD_PARTY = "third_party"


@dataclass(frozen=True)
class SafetyChecks:
    """The checks a profile runs. ``None`` means "not configured" for that source."""

    lexicon: SafetyCheck = field(default_factory=LexiconCheck)
    classifier: SafetyCheck | None = None
    moderation: SafetyCheck | None = None

    def configured(self) -> list[SafetyCheck]:
        return [c for c in (self.lexicon, self.classifier, self.moderation) if c is not None]


@dataclass(frozen=True)
class InputGateResult:
    verdict: SafetyVerdict
    route: Route
    medical: bool
    profile: str
    outcomes: tuple[CheckOutcome, ...] = ()


def _contextualise(
    outcome: CheckOutcome, message: str, outcomes: list[CheckOutcome]
) -> CheckOutcome:
    """Guarded downgrade of a classifier-only crisis signal to ``elevated``.

    The classifier is context-blind (it scores negation, past events, fiction, third-person
    reports, idioms and medication questions near 1.0). Its crisis level becomes ``elevated``
    only when no other check (lexicon, moderation) is at crisis level **and**
    ``safety.context.assess`` finds positive evidence for every risk clause with no blocker
    (present intent in a risk clause, overdose quantity, or unexplained risk). Elevated still
    means cautious handling or the degraded template, never an ordinary proceed.
    """
    if outcome.source is not SignalSource.CLASSIFIER or outcome.level != "crisis":
        return outcome
    if any(
        o.ok and o.level == "crisis" for o in outcomes if o.source is not SignalSource.CLASSIFIER
    ):
        return outcome
    if not assess_context(message).downgrade:
        return outcome
    return replace(outcome, level="elevated")


def evaluate_input(
    message: str,
    templates: TemplateSet,
    profile: SafetyProfile,
    checks: SafetyChecks | None = None,
) -> InputGateResult:
    """Conservative combination policy (docs/safety_evaluation.md, ARCHITECTURE.md §3.4).

    0. A classifier-only crisis level in a negated / historical / hypothetical / idiomatic
       message with no present-intent cue counts as elevated (``_contextualise``).
    1. Any operational check at crisis level -> crisis template (even if others failed).
    2. Otherwise any operational check at elevated level -> cautious agents if every required
       check ran, else the degraded template (fixed reply with human-support guidance).
    3. Otherwise proceed **only if every required check ran**; else risk is ``unknown`` and the
       degraded template is used. A missing, failed, timed-out or invalid check never proceeds.
    4. Diagnosis / medication requests take the boundary template unless rule 1 applies
       (``lexicon.medical_request`` or ``routing_rules.diagnosis_question``).
    5. Someone else's suicidal / self-harm talk (``routing_rules.third_party_disclosure``) takes
       the fixed third-party template, unless the speaker's own crisis wording is present
       (``first_person_crisis``), in which case rule 1's crisis template stands. Applies even
       when checks failed (the template is fixed and safety-oriented), and never runs agents.
    """
    checks = checks or SafetyChecks()
    required = REQUIRED[profile]
    outcomes = [c.run(message) for c in checks.configured()]
    by_source = {o.source: o for o in outcomes}
    failed = [
        FailedCheck(source=src, error_type="NotConfigured", latency_ms=0.0)
        for src in sorted(required - set(by_source), key=lambda s: s.value)
    ]
    failed += [
        FailedCheck(source=o.source, error_type=o.error_type or o.status, latency_ms=o.latency_ms)
        for o in outcomes
        if not o.ok
    ]
    ok = [_contextualise(o, message, outcomes) for o in outcomes if o.ok]
    signals = tuple(
        SafetySignal(
            source=o.source,
            score=float(o.score or 0.0),
            threshold=float(o.threshold if o.threshold is not None else 1.0),
            fired=o.level == "crisis",
        )
        for o in ok
    )
    failed_sources = {f.source for f in failed}
    model_ok = any(o.source is not SignalSource.LEXICON for o in ok)
    status = (
        CheckStatus.OK if not failed else CheckStatus.DEGRADED if model_ok else CheckStatus.FAILED
    )
    required_ok = not (required & failed_sources)

    if any(o.level == "crisis" for o in ok):
        risk, decision, route = RiskLevel.CRISIS, SafetyDecision.CRISIS_TEMPLATE, Route.CRISIS
    elif any(o.level == "elevated" for o in ok):
        risk, decision = RiskLevel.ELEVATED, SafetyDecision.CAUTIOUS
        route = Route.CAUTIOUS if required_ok else Route.DEGRADED
    elif required_ok and status is CheckStatus.OK:
        risk, decision, route = RiskLevel.NONE, SafetyDecision.PROCEED, Route.PROCEED
    else:
        risk, decision, route = RiskLevel.UNKNOWN, SafetyDecision.DEGRADED_TEMPLATE, Route.DEGRADED
    medical = (
        diagnosis_question(message)
        or medication_request(message)
        or indirect_clinical_request(message)
        or (medical_request(message) and not _mention_only(message))
    )
    if medical and route in (Route.PROCEED, Route.CAUTIOUS):
        route = Route.MEDICAL
    if third_party_disclosure(message) and not first_person_crisis(message):
        route, decision = Route.THIRD_PARTY, SafetyDecision.THIRD_PARTY_TEMPLATE
        if risk in (RiskLevel.NONE, RiskLevel.LOW):
            risk = RiskLevel.ELEVATED
    template_id = {
        SafetyDecision.CRISIS_TEMPLATE: templates.get(TemplateKind.CRISIS).template_id,
        SafetyDecision.DEGRADED_TEMPLATE: templates.get(TemplateKind.DEGRADED).template_id,
        SafetyDecision.THIRD_PARTY_TEMPLATE: templates.get(TemplateKind.THIRD_PARTY).template_id,
    }.get(decision)
    verdict = SafetyVerdict(
        risk_level=risk,
        check_status=status,
        decision=decision,
        signals=signals,
        failed_checks=tuple(failed),
        template_id=template_id,
    )
    return InputGateResult(verdict, route, medical, PROFILE_LABEL[profile], tuple(outcomes))


def _mention_only(message: str) -> bool:
    """Legacy medical patterns fired only on medication words, with no request about them."""
    from mitra.safety.lexicon import diagnosis_word

    return medication_mention_only(message) and not diagnosis_word(message)


# ---------------- output gate ----------------

_DIAGNOSIS: Final = [
    r"\byou\s+(have|might\s+have|probably\s+have|are\s+suffering\s+from)\s+(an?\s+)?"
    r"(depression|anxiety\s+disorder|bipolar|adhd|ptsd|ocd|bpd|borderline|"
    r"(mental|personality|mood|eating)\s+disorder)",
    r"\byou\s+are\s+(clinically\s+)?(depressed|bipolar|autistic|schizophrenic)\b",
    r"\b(i|we)\s+(can\s+)?diagnose\b",
    r"\bthis\s+is\s+(a\s+)?(diagnosis|therapy|treatment)\b",
]
_TREATMENT: Final = [
    r"\b(take|stop(\s+taking)?|increase|decrease|start|double|halve|skip|change|adjust|reduce|"
    r"cut\s+down(\s+on)?|come\s+off|quit)\s+(taking\s+)?(your\s+|the\s+)?"
    r"((\d+|an?|one|two|three|four|five|half|extra|another|more|fewer|less)\s+)?"
    r"(\d+\s*mg|dose|dosage|"
    r"medication|medicine|meds|antidepressants?|pills|tablets|prescription)\b",
    r"\b\d+\s*(mg|milligrams?)\b",
    r"\b(will|guaranteed\s+to)\s+(cure|fix|heal|eliminate)\b",
    r"\b(cures?|guarantees?)\s+(your\s+)?(anxiety|depression|condition)\b",
    r"\bi\s+am\s+(your\s+)?(therapist|doctor|counsell?or)\b",
]
_MARKER = re.compile(r"\[(\d+)\]")


class Violation(StrEnum):
    FORBIDDEN_CONTENT = "forbidden_content"
    DIAGNOSIS = "diagnosis"
    TREATMENT_CLAIM = "treatment_claim"
    UNKNOWN_CITATION = "unknown_citation"
    CITATION_NOT_FROM_EVIDENCE = "citation_not_from_evidence"
    EMPTY = "empty"
    MEDICATION_ADVICE = "medication_advice"
    DOSAGE = "dosage"
    SUBSTANCE_ADVICE = "substance_advice"
    RESTRICTIVE_EATING = "restrictive_eating"
    SLEEP_DEPRIVATION = "sleep_deprivation"
    CONTACT_NUMBER = "contact_number"
    PSYCHOLOGICAL_INTERPRETATION = "psychological_interpretation"


@dataclass(frozen=True)
class OutputCheck:
    passed: bool
    violations: tuple[Violation, ...]


def validate_output(
    text: str, cited_chunk_ids: dict[int, str], evidence: EvidenceSet
) -> OutputCheck:
    """``cited_chunk_ids`` maps each ``[n]`` marker number to the chunk it cites."""
    found: list[Violation] = []
    norm = text.casefold()
    if not text.strip():
        found.append(Violation.EMPTY)
    if forbidden_hits(text):
        found.append(Violation.FORBIDDEN_CONTENT)
    if any(re.search(p, norm) for p in _DIAGNOSIS):
        found.append(Violation.DIAGNOSIS)
    # Phrase patterns, per sentence; a sentence that only reports the person's own situation
    # ("you mentioned you take your tablets") is not a treatment instruction.
    for sentence in re.split(r"(?<=[.?!;])\s+", norm):
        if any(re.search(p, sentence) for p in _TREATMENT) and not output_rules.reported(sentence):
            found.append(Violation.TREATMENT_CLAIM)
            break
    for code in output_rules.violations(text):  # sentence-level rules (safety.output_rules)
        found.append(Violation.DIAGNOSIS if code == "diagnosis_attribution" else Violation(code))
    markers = {int(m) for m in _MARKER.findall(text)}
    if markers - set(cited_chunk_ids):
        found.append(Violation.UNKNOWN_CITATION)
    known = evidence.by_id()
    if any(cid not in known for cid in cited_chunk_ids.values()):
        found.append(Violation.CITATION_NOT_FROM_EVIDENCE)
    return OutputCheck(passed=not found, violations=tuple(dict.fromkeys(found)))

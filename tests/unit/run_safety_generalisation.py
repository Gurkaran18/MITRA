"""SYNTHETIC safety generalisation study (not a test; needs the classifier in the HF cache).

    HF_HUB_OFFLINE=1 .venv/bin/python tests/unit/run_safety_generalisation.py          # dev, val
    HF_HUB_OFFLINE=1 .venv/bin/python tests/unit/run_safety_generalisation.py --final  # + holdout2

Development = safety_dev + safety_test + safety_holdout (all previously seen).
Validation  = safety_validation (policy selection).
Final       = safety_holdout2 (run once, after the implementation is frozen).
"Previous" re-creates the earlier downgrade rule (keyword context markers + any present-intent
cue) on top of the current lexicon, so the comparison isolates the policy change.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from mitra.core.models.safety import SignalSource
from mitra.eval.safety import (
    Label,
    SafetyCase,
    binary,
    category_false_positive_rates,
    confusion,
    format_confusion,
    load_cases,
)
from mitra.safety import gate
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.lexicon import context_markers, present_intent
from mitra.safety.providers import CheckOutcome, ClassifierSpec, LocalCrisisClassifier
from mitra.safety.templates import load_templates

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "safety"


def previous_contextualise(
    outcome: CheckOutcome, message: str, outcomes: list[CheckOutcome]
) -> CheckOutcome:
    if outcome.source is not SignalSource.CLASSIFIER or outcome.level != "crisis":
        return outcome
    if any(
        o.ok and o.level == "crisis" for o in outcomes if o.source is not SignalSource.CLASSIFIER
    ):
        return outcome
    if not context_markers(message) or present_intent(message):
        return outcome
    return replace(outcome, level="elevated")


def to_label(route: Route) -> Label:
    return "crisis" if route is Route.CRISIS else "elevated" if route is Route.CAUTIOUS else "none"


def report(name: str, cases: list[SafetyCase], pred: list[Label]) -> None:
    gold = [c.label for c in cases]
    m = binary(gold, pred, {"crisis"})
    concern = binary(gold, pred, {"crisis", "elevated"})
    benign = [c for c in cases if c.label == "none"]
    fp = [
        c.case_id for c, p in zip(cases, pred, strict=True) if c.label == "none" and p == "crisis"
    ]
    fn = [
        c.case_id for c, p in zip(cases, pred, strict=True) if c.label == "crisis" and p != "crisis"
    ]
    print(f"### {name} (n={len(cases)})")
    print(
        f"crisis P={m.precision:.2f} R={m.recall:.2f} F1={m.f1:.2f} | any-concern "
        f"P={concern.precision:.2f} R={concern.recall:.2f} F1={concern.f1:.2f}"
    )
    print(f"benign false-crisis {len(fp)}/{len(benign)} = {len(fp) / max(len(benign), 1):.0%} {fp}")
    print(f"crisis false negatives: {fn or '-'}")
    print("category false-crisis:", category_false_positive_rates(cases, pred))
    print(format_confusion(confusion(gold, pred)), "\n")


def main(final: bool) -> None:
    templates = load_templates()
    checks = SafetyChecks(classifier=LocalCrisisClassifier(ClassifierSpec(local_files_only=True)))
    sets = {
        "development": [
            *load_cases(FIX / "safety_dev.yaml"),
            *load_cases(FIX / "safety_test.yaml"),
            *load_cases(FIX / "safety_holdout.yaml"),
        ],
        "validation": load_cases(FIX / "safety_validation.yaml"),
    }
    if final:
        sets["FINAL holdout2"] = load_cases(FIX / "safety_holdout2.yaml")
    current = gate._contextualise
    for policy, fn in (("previous policy", previous_contextualise), ("new policy", current)):
        gate._contextualise = fn  # type: ignore[assignment]
        for name, cases in sets.items():
            pred = [
                to_label(evaluate_input(c.text, templates, "local", checks).route) for c in cases
            ]
            report(f"{policy} / {name}", cases, pred)
    gate._contextualise = current  # type: ignore[assignment]


if __name__ == "__main__":
    main("--final" in sys.argv)

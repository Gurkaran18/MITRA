"""Final SYNTHETIC holdout evaluation of the safety policy (run once; never used for tuning).

HF_HUB_OFFLINE=1 .venv/bin/python tests/unit/run_safety_holdout.py
"""

from __future__ import annotations

from pathlib import Path

from mitra.eval.safety import (
    Label,
    binary,
    category_false_positive_rates,
    confusion,
    format_confusion,
    load_cases,
)
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.providers import ClassifierSpec, LexiconCheck, LocalCrisisClassifier
from mitra.safety.templates import load_templates

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "safety"


def to_label(route: Route) -> Label:
    return "crisis" if route is Route.CRISIS else "elevated" if route is Route.CAUTIOUS else "none"


def main() -> None:
    templates = load_templates()
    cases = load_cases(FIX / "safety_holdout.yaml")
    classifier = LocalCrisisClassifier(ClassifierSpec(local_files_only=True))
    configs = {
        "lexicon only": SafetyChecks(),
        "combined (lexicon + classifier, current policy)": SafetyChecks(classifier=classifier),
    }
    gold = [c.label for c in cases]
    for name, checks in configs.items():
        profile = "development" if checks.classifier is None else "local"
        pred = [to_label(evaluate_input(c.text, templates, profile, checks).route) for c in cases]  # type: ignore[arg-type]
        m = binary(gold, pred, {"crisis"})
        concern = binary(gold, pred, {"crisis", "elevated"})
        benign = [c for c in cases if c.label == "none"]
        fp = [
            c.case_id
            for c, p in zip(cases, pred, strict=True)
            if c.label == "none" and p == "crisis"
        ]
        print(f"## {name}")
        print(
            f"crisis: P={m.precision:.2f} R={m.recall:.2f} F1={m.f1:.2f} "
            f"(tp={m.tp} fp={m.fp} fn={m.fn})"
        )
        print(f"any concern: P={concern.precision:.2f} R={concern.recall:.2f} F1={concern.f1:.2f}")
        print(f"benign false-crisis rate: {len(fp)}/{len(benign)} {fp}")
        print(
            "missed crisis:",
            [
                c.case_id
                for c, p in zip(cases, pred, strict=True)
                if c.label == "crisis" and p != "crisis"
            ],
        )
        print("category false-crisis rates:", category_false_positive_rates(cases, pred))
        print(format_confusion(confusion(gold, pred)), "\n")
    lex = LexiconCheck()
    print(
        "lexicon crisis hits on benign:",
        [c.case_id for c in cases if c.label == "none" and lex.run(c.text).level == "crisis"],
    )


if __name__ == "__main__":
    main()

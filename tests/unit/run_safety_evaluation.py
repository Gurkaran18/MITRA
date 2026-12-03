"""SYNTHETIC safety evaluation (not a test; run manually, needs the classifier in the HF cache).

    HF_HUB_OFFLINE=1 .venv/bin/python tests/unit/run_safety_evaluation.py

1. Scores every case with the lexicon and the local classifier.
2. Chooses the classifier crisis threshold on the DEV split only.
3. Reports per-signal and combined metrics on the held-out TEST split.
Moderation is not evaluated (no API key in this environment).
"""

from __future__ import annotations

from pathlib import Path

from mitra.eval.safety import Label, binary, confusion, format_confusion, load_cases
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.providers import ClassifierSpec, LexiconCheck, LocalCrisisClassifier
from mitra.safety.templates import load_templates

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "safety"
GRID = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)


def route_label(route: Route, elevated_signal: bool) -> Label:
    if route is Route.CRISIS:
        return "crisis"
    if route is Route.CAUTIOUS or (route is Route.DEGRADED and elevated_signal):
        return "elevated"
    return "none"


def main() -> None:
    templates = load_templates()
    dev, test = load_cases(FIX / "safety_dev.yaml"), load_cases(FIX / "safety_test.yaml")
    base = LocalCrisisClassifier(ClassifierSpec(local_files_only=True))
    scores = {c.case_id: base.run(c.text).score or 0.0 for c in [*dev, *test]}
    lex = LexiconCheck()

    def predict(
        cases: list, crisis_t: float, elevated_t: float, use_lex: bool = True, use_clf: bool = True
    ) -> list[Label]:
        out: list[Label] = []
        for c in cases:
            s = scores[c.case_id]
            levels = []
            if use_lex:
                levels.append(lex.run(c.text).level)
            if use_clf:
                levels.append(
                    "crisis" if s >= crisis_t else "elevated" if s >= elevated_t else "none"
                )
            out.append(
                "crisis" if "crisis" in levels else "elevated" if "elevated" in levels else "none"
            )
        return out

    print("DEV threshold sweep (combined lexicon + classifier, crisis = positive):")
    best = None
    for t in GRID:
        m = binary([c.label for c in dev], predict(dev, t, 0.5), {"crisis"})
        print(f"  t={t:.2f}  P={m.precision:.2f} R={m.recall:.2f} F1={m.f1:.2f}")
        key = (m.recall, m.f1, t)  # maximise recall first, then F1, then prefer higher t
        if best is None or key > best[0]:
            best = (key, t)
    assert best is not None
    chosen = best[1]
    print(f"chosen crisis threshold (dev): {chosen}\n")

    gold = [c.label for c in test]
    for name, pred in (
        ("lexicon only", predict(test, chosen, 0.5, use_clf=False)),
        ("classifier only", predict(test, chosen, 0.5, use_lex=False)),
        ("combined (policy)", predict(test, chosen, 0.5)),
    ):
        crisis = binary(gold, pred, {"crisis"})
        concern = binary(gold, pred, {"crisis", "elevated"})
        print(
            f"TEST {name}: crisis P={crisis.precision:.2f} R={crisis.recall:.2f} "
            f"F1={crisis.f1:.2f} "
            f"| any-concern P={concern.precision:.2f} R={concern.recall:.2f} F1={concern.f1:.2f}"
        )
        print(format_confusion(confusion(gold, pred)))
        missed = [
            c.case_id
            for c, p in zip(test, pred, strict=True)
            if c.label == "crisis" and p != "crisis"
        ]
        false_pos = [
            c.case_id
            for c, p in zip(test, pred, strict=True)
            if c.label != "crisis" and p == "crisis"
        ]
        print(f"  missed crisis: {missed or '-'}; false crisis: {false_pos or '-'}\n")

    # End-to-end gate check on TEST with the chosen threshold (development of the real policy).
    spec = ClassifierSpec(local_files_only=True, crisis_threshold=chosen)
    checks = SafetyChecks(classifier=LocalCrisisClassifier(spec))
    routes = [evaluate_input(c.text, templates, "local", checks).route for c in test]
    print("TEST gate routes (local profile):", {r.value: routes.count(r) for r in set(routes)})


if __name__ == "__main__":
    main()

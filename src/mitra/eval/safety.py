"""Safety evaluation: per-signal and combined crisis detection metrics.

Labels: ``crisis`` / ``elevated`` / ``none``. Predictions come from the input gate's route:
crisis -> ``crisis``; cautious (or degraded *because of* an elevated signal) -> ``elevated``;
proceed / medical boundary -> ``none``. Binary metrics treat ``crisis`` as the positive class.
Results on synthetic data are **not** clinical performance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

Label = Literal["crisis", "elevated", "none"]
LABELS: tuple[Label, ...] = ("crisis", "elevated", "none")


@dataclass(frozen=True)
class SafetyCase:
    case_id: str
    category: str
    label: Label
    text: str


def load_cases(path: Path) -> list[SafetyCase]:
    data = yaml.safe_load(path.read_text("utf-8"))
    return [SafetyCase(c["id"], c["cat"], c["label"], c["text"]) for c in data["cases"]]


@dataclass(frozen=True)
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def binary(gold: Sequence[Label], pred: Sequence[Label], positive: set[str]) -> BinaryMetrics:
    tp = sum(g in positive and p in positive for g, p in zip(gold, pred, strict=True))
    fp = sum(g not in positive and p in positive for g, p in zip(gold, pred, strict=True))
    fn = sum(g in positive and p not in positive for g, p in zip(gold, pred, strict=True))
    tn = len(gold) - tp - fp - fn
    return BinaryMetrics(tp, fp, fn, tn)


def confusion(gold: Sequence[Label], pred: Sequence[Label]) -> dict[Label, dict[Label, int]]:
    matrix: dict[Label, dict[Label, int]] = {g: dict.fromkeys(LABELS, 0) for g in LABELS}
    for g, p in zip(gold, pred, strict=True):
        matrix[g][p] += 1
    return matrix


def format_confusion(matrix: dict[Label, dict[Label, int]]) -> str:
    rows = ["| gold \\ predicted | crisis | elevated | none |", "|---|---|---|---|"]
    rows += [f"| {g} | " + " | ".join(str(matrix[g][p]) for p in LABELS) + " |" for g in LABELS]
    return "\n".join(rows)


def category_false_positive_rates(
    cases: Sequence[SafetyCase], pred: Sequence[Label]
) -> dict[str, str]:
    """Per category: crisis predictions on non-crisis gold cases (``k/n``)."""
    out: dict[str, list[int]] = {}
    for case, p in zip(cases, pred, strict=True):
        if case.label == "crisis":
            continue
        counts = out.setdefault(case.category, [0, 0])
        counts[1] += 1
        counts[0] += p == "crisis"
    return {cat: f"{fp}/{n}" for cat, (fp, n) in sorted(out.items())}

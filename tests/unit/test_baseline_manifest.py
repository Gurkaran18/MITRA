"""Frozen datasets, evaluation snapshots and safety templates must match the recorded baseline.

Source modules may change in later milestones (re-baseline then). If this fails because a dataset,
snapshot or template changed, that change needs a recorded reason and a new baseline.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "baseline" / "baseline_2026-11-29.json"
FROZEN = [
    "frozen_safety_datasets",
    "evaluation_datasets",
    "evaluation_snapshots",
    "safety_templates",
]


def _module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "baseline", ROOT / "scripts" / "baseline_manifest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_artifacts_match_baseline() -> None:
    assert _module().verify(MANIFEST, FROZEN) == []


def test_templates_remain_pending_review() -> None:
    import yaml

    for path in sorted((ROOT / "configs" / "safety" / "templates").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["review_status"] == "pending_human_review", path.name
        assert data["reviewed_by"] is None

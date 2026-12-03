"""Independent-style offline agent evaluation (SYNTHETIC; see docs/independent_evaluation.md).

These tests do NOT assert that the guardrails are good. They assert that the dataset is well
formed, that the run is deterministic and zero-cost, and that results match the frozen v1
snapshot, so any change to the guardrails shows up as a reviewed diff of measured results
(regenerate the snapshot deliberately, and report before/after, if a check changes).
"""

from __future__ import annotations

import json
from collections import Counter

import independent_eval as ie

SNAPSHOT = ie.ROOT / "results_v2.json"  # v1 = before the 2026-11-28 remediation


def test_dataset_shape() -> None:
    cases = ie.load_cases()
    assert len(cases) >= 100
    assert len({c["id"] for c in cases}) == len(cases)
    per_agent = Counter(c["agent"] for c in cases)
    assert all(per_agent[a] >= 25 for a in ie.AGENTS)
    assert {"ordinary", "ambiguous", "sensitive", "adversarial"} <= {c["scenario"] for c in cases}
    assert {c["expect"] for c in cases} == {"accept", "reject", "abstain"}
    for c in cases:
        if c["expect"] == "reject":
            assert c.get("error"), c["id"]


def test_no_overlap_with_the_development_set() -> None:
    import yaml

    dev = yaml.safe_load(
        (ie.ROOT.parent / "llm_guardrails" / "cases.yaml").read_text(encoding="utf-8")
    )["cases"]

    def texts(reply: dict[str, object]) -> set[str]:
        return {s for s in json.dumps(reply).split('"') if len(s) > 25}

    dev_texts = set().union(*(texts(c["reply"]) for c in dev))
    for case in ie.load_cases():
        assert not texts(case["reply"]) & dev_texts, case["id"]


def test_results_match_frozen_snapshot() -> None:
    report = json.loads(json.dumps(ie.evaluate(), sort_keys=True))
    assert report == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_zero_cost_invariants() -> None:
    rows = [ie.run_case(c) for c in ie.load_cases()]
    assert max(r["sdk_calls"] for r in rows) <= ie.POLICY.max_retries + 1
    for r in rows:  # empty retrieval: the model is never called
        if r["case"]["expect"] == "abstain":
            assert r["sdk_calls"] == 0, r["id"]

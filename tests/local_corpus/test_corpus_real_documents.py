"""Corpus preparation dry run on the real cleared sources (no review records exist yet).

Gated by the clearance checks inside ``extract_cleared_sections``. Asserts counts and
states only; writes nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mitra.ingestion.acquisition import AcquisitionError
from mitra.ingestion.corpus import (
    CURRENT_PARAMS,
    PROPOSED_PARAMS,
    assess_overlap,
    build_corpus,
    find_duplicate_groups,
    overlap_candidates,
    similarity,
)
from mitra.ingestion.review_cli import Paths, extract_cleared_sections
from mitra.ingestion.reviewers import load_reviewers
from mitra.ingestion.rule_authorship import load_authorship

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]


def test_real_corpus_has_no_indexable_chunks_without_reviews() -> None:
    paths = Paths(REPO)
    try:
        bundles = extract_cleared_sections(paths)
    except AcquisitionError as exc:
        pytest.skip(f"local corpus unavailable: {exc}")
    registry = load_reviewers(paths.reviewers)
    authorship = load_authorship(paths.authorship_log, paths.authorship_head)
    result = build_corpus([b.section for b in bundles], [], registry, authorship)
    counts = result.manifest.counts
    assert counts["sections"] == 16
    assert counts["extracted"] == 11
    assert counts["quarantined"] == 5
    assert counts["indexable_sections"] == 0
    assert counts["indexable_chunks"] == 0
    assert result.chunks == ()
    assert all(e.authorship_established for e in result.manifest.sections)
    labels = {e.section_id: e.reason for e in result.manifest.sections}
    assert sum(v == "pending review" for v in labels.values()) == 11
    assert sum(v == "pending sensitive review" for v in labels.values()) == 5
    assert not (REPO / "data" / "processed" / "section_reviews.jsonl").exists()
    assert result.manifest.dedup_method == PROPOSED_PARAMS.method  # active configuration
    assert result.manifest.duplicate_groups == ()
    assert [(c.section_a, c.section_b, c.reason) for c in result.manifest.overlap_candidates] == [
        (
            "nccih-8-things-meditation-mindfulness#intro",
            "nccih-meditation-and-mindfulness#what-are",
            "partial_overlap",
        )
    ]


def test_dedup_calibration_on_real_nccih_pairs() -> None:
    """Metrics only. Records why the proposed settings keep both NCCIH pairs ungrouped."""
    paths = Paths(REPO)
    try:
        sections = {b.section.section_id: b.section for b in extract_cleared_sections(paths)}
    except AcquisitionError as exc:
        pytest.skip(f"local corpus unavailable: {exc}")
    intro = sections["nccih-8-things-meditation-mindfulness#intro"]
    what_are = sections["nccih-meditation-and-mindfulness#what-are"]
    point8 = sections["nccih-8-things-meditation-mindfulness#point-8"]
    safety = sections["nccih-meditation-and-mindfulness#safety"]
    c_intro, _ = similarity(intro.text, what_are.text, 4)
    c_safety, _ = similarity(point8.text, safety.text, 4)
    assert 0.6 < c_intro < 0.7
    assert c_safety < 0.3
    assert assess_overlap(intro, what_are, PROPOSED_PARAMS).reason == "partial_overlap"
    assert assess_overlap(point8, safety, PROPOSED_PARAMS).relation == "distinct"
    values = list(sections.values())
    assert find_duplicate_groups(values, PROPOSED_PARAMS) == []
    assert find_duplicate_groups(values, CURRENT_PARAMS) == []
    pairs = [(a, b) for a, b, _ in overlap_candidates(values, PROPOSED_PARAMS)]
    assert pairs == [(intro.section_id, what_are.section_id)]

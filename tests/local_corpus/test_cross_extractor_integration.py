"""Cross-extractor integration tests on the six real cleared sources (audit tests 1-5).

Skips unless every planned source passes ``require_cleared`` (licence approved,
review cleared, SHA-256 unchanged). Assertions use IDs, states, hashes and
counts only; no extracted text is stored. Review records are built in memory
and never written anywhere.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from mitra.ingestion.acquisition import AcquisitionError, require_cleared
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import load_rules
from mitra.ingestion.extractors import extract_epub, extract_html, extract_pdf
from mitra.ingestion.registry import DocumentFormat, load_registry
from mitra.ingestion.review import (
    ReviewError,
    SectionReview,
    check_review,
    derive_state,
    is_indexable,
    required_reasons,
)

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "data" / "processed" / "acquisition_manifest.jsonl"
T0 = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)

# docs/extraction_plan.md §2: the 16 planned sections and their initial states.
Q, E = SectionState.QUARANTINED, SectionState.EXTRACTED
PLANNED: dict[str, SectionState] = {
    "nimh-psychotherapies#what-is": E,
    "nimh-psychotherapies#elements": Q,
    "nimh-psychotherapies#choosing-therapist": E,
    "nimh-caring-for-your-mental-health#overview": E,
    "nimh-caring-for-your-mental-health#self-care-tips": E,
    "nimh-so-stressed-out-fact-sheet#stress-or-anxiety": E,
    "nimh-so-stressed-out-fact-sheet#stress-vs-anxiety": E,
    "nimh-so-stressed-out-fact-sheet#coping": E,
    "nimh-borderline-personality-disorder#dbt": Q,
    "nimh-borderline-personality-disorder#cbt": Q,
    "nccih-meditation-and-mindfulness#what-are": E,
    "nccih-meditation-and-mindfulness#safety": Q,
    "nccih-meditation-and-mindfulness#how-it-works": E,
    "nccih-meditation-and-mindfulness#tips": E,
    "nccih-8-things-meditation-mindfulness#intro": E,
    "nccih-8-things-meditation-mindfulness#point-8": Q,
}
QUARANTINED = sorted(k for k, v in PLANNED.items() if v is Q)
LOCATOR_KIND = {DocumentFormat.HTML: "html", DocumentFormat.PDF: "pdf", DocumentFormat.EPUB: "epub"}
EXTRACTORS: dict[DocumentFormat, Callable[..., tuple[ExtractedSection, ...]]] = {
    DocumentFormat.HTML: extract_html,
    DocumentFormat.PDF: extract_pdf,
    DocumentFormat.EPUB: extract_epub,
}


@cache
def _corpus() -> tuple[tuple[ExtractedSection, ...], dict[str, Any]]:
    """Extract every planned source; skip the module if any gate fails."""
    registry = load_registry(REPO / "data" / "sources.yaml")
    sections: list[ExtractedSection] = []
    context: dict[str, Any] = {}
    for source_id in sorted({sid.split("#", 1)[0] for sid in PLANNED}):
        try:
            record = require_cleared(registry, source_id, path=MANIFEST, repo_root=REPO)
        except AcquisitionError as exc:
            pytest.skip(f"local corpus unavailable for {source_id}: {exc}")
        entry = registry.get(source_id)
        assert entry is not None
        loaded = load_rules(REPO / "data" / "extraction_rules" / f"{source_id}.yaml")
        out = EXTRACTORS[entry.format](
            source=entry, record=record, file_path=REPO / record.stored_path, loaded=loaded
        )
        context[source_id] = (entry, record, loaded)
        sections.extend(out)
    return tuple(sections), context


def corpus() -> tuple[ExtractedSection, ...]:
    return _corpus()[0]


def by_id() -> dict[str, ExtractedSection]:
    return {s.section_id: s for s in corpus()}


def review(section: ExtractedSection, **over: Any) -> SectionReview:
    data: dict[str, Any] = {
        "section_id": section.section_id,
        "text_sha256": section.text_sha256,
        "source_sha256": section.source_sha256,
        "rules_sha256": section.rules.rules_sha256,
        "extractor_version": section.rules.extractor_version,
        "decision": "approve",
        "review_type": "standard",
        "note": "Synthetic in-memory review record for integration testing.",
        "reviewed_at": T0,
    }
    data.update(over)
    return SectionReview.model_validate(data)


def sensitive(section: ExtractedSection, **over: Any) -> SectionReview:
    over.setdefault("reasons", sorted(required_reasons(section)))
    return review(section, review_type="sensitive", **over)


# ---------------- 1. corpus section completeness ----------------


def test_all_16_planned_sections_with_expected_states() -> None:
    sections = corpus()
    ids = [s.section_id for s in sections]
    assert len(ids) == len(set(ids)) == 16
    assert {s.section_id: s.state for s in sections} == PLANNED
    assert sorted(s.section_id for s in sections if s.state is Q) == QUARANTINED


# ---------------- 2. provenance completeness ----------------


def test_provenance_complete_for_every_section() -> None:
    context = _corpus()[1]
    for s in corpus():
        entry, record, loaded = context[s.source_id]
        assert s.source_sha256 == record.sha256 == loaded.rules.source_sha256, s.section_id
        assert s.rules.rules_sha256 == loaded.file_sha256, s.section_id
        assert s.rules.rules_version == loaded.rules.rules_version, s.section_id
        assert s.rules.extractor_version, s.section_id
        assert s.locator.kind == LOCATOR_KIND[entry.format], s.section_id
        assert s.licence_type == entry.licence.type, s.section_id
        c = s.citation
        assert c.publisher == entry.publisher, s.section_id
        assert c.title == entry.name, s.section_id
        assert str(c.url) == str(entry.source_url), s.section_id
        assert str(c.final_url) == str(record.final_url), s.section_id
        assert c.attribution, s.section_id
        assert s.text_sha256 == compute_text_fingerprint(s.text, s.structured), s.section_id


# ---------------- 3. nothing indexable without a valid review ----------------


def test_no_section_indexable_without_review() -> None:
    for s in corpus():
        assert derive_state(s, []) is s.state, s.section_id
        assert not is_indexable(s, []), s.section_id


def test_reviews_for_other_sections_do_not_transfer() -> None:
    sections = by_id()
    donor = sections["nimh-caring-for-your-mental-health#overview"]
    for s in corpus():
        if s.section_id != donor.section_id:
            assert not is_indexable(s, [review(donor)]), s.section_id


# ---------------- 4. quarantined-section review requirements ----------------


@pytest.mark.parametrize("section_id", QUARANTINED)
def test_quarantined_requires_exact_sensitive_review(section_id: str) -> None:
    s = by_id()[section_id]
    required = sorted(required_reasons(s))
    assert required  # every quarantined section has at least one flag to cover

    blocked = {
        "standard approval": review(s, reasons=required),
        "missing reasons": sensitive(s, reasons=[]),
        "incomplete reasons": sensitive(s, reasons=required[:-1]),
        "unexpected reason": sensitive(s, reasons=[*required, "overdose-placeholder"]),
        "stale text": sensitive(s, text_sha256="0" * 64),
        "stale source": sensitive(s, source_sha256="0" * 64),
        "stale rules": sensitive(s, rules_sha256="0" * 64),
        "stale extractor": sensitive(s, extractor_version="0.0.0"),
    }
    for label, record in blocked.items():
        with pytest.raises(ReviewError):
            check_review(s, record)
        assert derive_state(s, [record]) is Q, (section_id, label)
        assert not is_indexable(s, [record]), (section_id, label)

    assert is_indexable(s, [sensitive(s)])  # only the exact, current sensitive review clears


# ---------------- 5. timestamp tie-break ----------------


@pytest.mark.parametrize(
    "section_id",
    ["nimh-caring-for-your-mental-health#overview", *QUARANTINED],
)
def test_reject_wins_on_identical_timestamp(section_id: str) -> None:
    s = by_id()[section_id]
    make = sensitive if s.state is Q else review
    approve, reject = make(s), make(s, decision="reject")
    assert derive_state(s, [approve, reject]) is SectionState.REJECTED
    assert derive_state(s, [reject, approve]) is SectionState.REJECTED

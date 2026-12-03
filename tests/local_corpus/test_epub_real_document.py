"""Opt-in validation of the ePub extractor against the real acquired BPD ePub.

Skips unless ``require_cleared`` passes (licence approved, review cleared,
SHA-256 unchanged). Assertions use IDs, locators, counts, short anchors, markers
and hashes; no extracted text is stored. ``EXPECTED_FINGERPRINTS`` are drift
detectors, not approvals (plan §4.3).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mitra.ingestion.acquisition import AcquisitionError, require_cleared
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import load_rules
from mitra.ingestion.extractors import extract_epub
from mitra.ingestion.registry import load_registry
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]
SOURCE_ID = "nimh-borderline-personality-disorder"

EXPECTED_FINGERPRINTS = {
    "dbt": "4a8d32be1c7ef4f4f68fab7d65ba8a7192aebe7fce416898dd674cd59c74c11e",
    "cbt": "3de010dce9961776c725ae694c00f3b87c4d98718044eb01dc6b5a8ee0b7a70f",
}
NEVER_EMITTED = (
    "first-line treatment",
    "Two examples of psychotherapies",
    "******",
    "signs and symptoms",
    "Medications",
    "clinical trial",
    "Where Can I Find Help",
    "988",
    "Reprints",
    "QF 17-4928",
    "linehaninstitute",
    "http",
)


def _extract() -> tuple[ExtractedSection, ...]:
    registry = load_registry(REPO / "data" / "sources.yaml")
    try:
        record = require_cleared(
            registry,
            SOURCE_ID,
            path=REPO / "data" / "processed" / "acquisition_manifest.jsonl",
            repo_root=REPO,
        )
    except AcquisitionError as exc:
        pytest.skip(f"local corpus unavailable for {SOURCE_ID}: {exc}")
    entry = registry.get(SOURCE_ID)
    assert entry is not None
    rules = load_rules(REPO / "data" / "extraction_rules" / f"{SOURCE_ID}.yaml")
    return extract_epub(
        source=entry, record=record, file_path=REPO / record.stored_path, loaded=rules
    )


def test_two_paragraphs_locators_and_quarantine() -> None:
    sections = _extract()
    assert [s.section_id for s in sections] == [f"{SOURCE_ID}#dbt", f"{SOURCE_ID}#cbt"]
    assert [
        (s.locator.kind, s.locator.file, s.locator.heading_text, s.locator.paragraph_index)
        for s in sections
    ] == [
        ("epub", "ch001.xhtml", "Psychotherapy", 3),
        ("epub", "ch001.xhtml", "Psychotherapy", 4),
    ]
    assert all(s.state is SectionState.QUARANTINED for s in sections)  # plan C2
    dbt, cbt = sections
    assert dbt.flags.sensitive_terms == ("self-destructive",)
    assert cbt.flags.sensitive_terms == ("self-harming", "suicidal")


def test_boundaries() -> None:
    dbt, cbt = _extract()
    assert dbt.text.startswith(
        "DBT, which was developed for individuals with borderline personality disorder"
    )
    assert dbt.text.endswith("and improve relationships.")
    assert cbt.text.startswith("CBT can help people with borderline personality disorder")
    assert cbt.text.endswith("suicidal or self-harming behaviors.")
    assert "\n" not in dbt.text  # one paragraph each
    assert "\n" not in cbt.text


def test_link_provenance() -> None:
    dbt, cbt = _extract()
    assert [(str(link.href), link.removed_sentence) for link in dbt.links] == [
        ("https://linehaninstitute.org/evidence-for-dbt/", False)
    ]
    assert dbt.links[0].text in dbt.text  # wording kept (Q7)
    assert cbt.links == ()


def test_exclusions_and_scanners() -> None:
    for section in _extract():
        for phrase in NEVER_EMITTED:
            assert phrase.casefold() not in section.text.casefold(), (section.section_id, phrase)
        assert forbidden_hits(section.text) == ()
        assert sensitive_terms(section.text) == section.flags.sensitive_terms


def test_provenance() -> None:
    for section in _extract():
        assert section.citation.identifier == "NIH Publication No. QF 17-4928"
        assert section.citation.published_date is None
        assert section.source_sha256.startswith("d3a04d0d7d23")
        assert section.structured is None


def test_fingerprints_deterministic_and_pinned() -> None:
    first, second = _extract(), _extract()
    for a, b in zip(first, second, strict=True):
        rule_id = a.section_id.split("#", 1)[1]
        assert a.text_sha256 == b.text_sha256 == compute_text_fingerprint(a.text, None)
        assert a.text_sha256 == EXPECTED_FINGERPRINTS[rule_id]

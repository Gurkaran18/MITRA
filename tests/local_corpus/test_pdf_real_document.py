"""Opt-in validation of the PDF extractor against the real acquired fact sheet.

Skips unless ``require_cleared`` passes (licence approved, review cleared,
SHA-256 unchanged). Assertions use IDs, pages, regions, counts, short anchors,
markers and hashes; no extracted text is stored. ``EXPECTED_FINGERPRINTS`` are
drift detectors, not approvals (plan §4.3).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mitra.ingestion.acquisition import AcquisitionError, require_cleared
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import load_rules
from mitra.ingestion.extractors import extract_pdf
from mitra.ingestion.registry import load_registry
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]
SOURCE_ID = "nimh-so-stressed-out-fact-sheet"
URL = "https://www.nimh.nih.gov/anxietydisorders"

EXPECTED_FINGERPRINTS = {
    "stress-or-anxiety": "0d74c16c56668d26e6f8172198fa3aa70e4e7d82741a252bea2b6ca647474975",
    "stress-vs-anxiety": "94d8835dc793372a273efcd125b521861d690b545ddf8e16744e6a81a3ef7c9e",
    "coping": "a77be76b244d9eebd272a2e3e57977ea17746119371039c514669ceae8eaa276",
}
NEVER_EMITTED = (
    "seek help",
    "Recognize When You Need More Help",
    "More Resources",
    "988",
    "important to manage your stress",
    "So Stressed Out",
    "anxietydisorders",
    "More information about anxiety disorders",
    "www.",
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
    return extract_pdf(
        source=entry, record=record, file_path=REPO / record.stored_path, loaded=rules
    )


def _by_rule() -> dict[str, ExtractedSection]:
    return {s.section_id.split("#", 1)[1]: s for s in _extract()}


def test_sections_pages_regions_and_states() -> None:
    sections = _extract()
    assert [s.section_id for s in sections] == [
        f"{SOURCE_ID}#stress-or-anxiety",
        f"{SOURCE_ID}#stress-vs-anxiety",
        f"{SOURCE_ID}#coping",
    ]
    assert [(s.locator.kind, s.locator.page) for s in sections] == [
        ("pdf", 1),
        ("pdf", 1),
        ("pdf", 2),
    ]
    assert [s.locator.region_ids for s in sections] == [
        ("a1", "a2"),
        ("b0", "b1", "b2", "b3"),
        ("c",),
    ]
    assert [s.title for s in sections] == [
        "Is it stress or anxiety?",
        "Stress vs. Anxiety",
        "Coping With Stress and Anxiety",
    ]
    assert all(s.state is SectionState.EXTRACTED for s in sections)
    assert all(s.flags.sensitive_terms == () and not s.flags.review_note for s in sections)


def test_definitions_boundaries_and_c1() -> None:
    section = _by_rule()["stress-or-anxiety"]
    assert section.text.startswith("Life can be stressful")
    assert section.text.endswith("an anxiety disorder or depression.")
    assert "\nIf that anxiety doesn\u2019t go away" in section.text  # A2 follows A1
    assert [(str(link.href), link.removed_sentence) for link in section.links] == [(URL, True)]


def test_comparison_columns() -> None:
    section = _by_rule()["stress-vs-anxiety"]
    assert section.structured is not None
    cols = section.structured.columns
    assert [(c.key, c.label, len(c.items)) for c in cols] == [
        ("stress", "Stress", 3),
        ("both", "Both Stress and Anxiety", 6),
        ("anxiety", "Anxiety", 3),
    ]
    stress, both, anxiety = cols
    assert stress.items[0].startswith("Generally is a response to an external cause")
    assert both.lead is not None
    assert both.lead.startswith("Both stress and anxiety can affect your mind and body.")
    assert both.items[0] == "Excessive worry"
    assert both.items[-1] == "Loss of sleep"
    assert anxiety.items[0].startswith("Generally is internal")
    assert anxiety.items[1].endswith("with how you live your life.")  # split block rejoined
    lines = section.text.split("\n")
    assert (
        lines.index("Stress:") < lines.index("Both Stress and Anxiety:") < lines.index("Anxiety:")
    )


def test_seven_coping_tips() -> None:
    section = _by_rule()["coping"]
    items = [line for line in section.text.split("\n") if line.startswith("- ")]
    assert len(items) == 7
    assert items[0] == "- Keep a journal."
    assert items[-1].endswith("help you cope in a positive way.")


def test_exclusions_and_scanners() -> None:
    for section in _extract():
        for phrase in NEVER_EMITTED:
            assert phrase.casefold() not in section.text.casefold(), (section.section_id, phrase)
        assert forbidden_hits(section.text) == ()
        assert sensitive_terms(section.text) == ()
        assert "•" not in section.text


def test_provenance() -> None:
    for section in _extract():
        assert section.citation.identifier == "NIH Publication No. 20-MH-8125"
        assert section.citation.published_date is None
        assert section.source_sha256.startswith("017b39f139fa")


def test_fingerprints_deterministic_and_pinned() -> None:
    first, second = _extract(), _extract()
    for a, b in zip(first, second, strict=True):
        rule_id = a.section_id.split("#", 1)[1]
        assert a.text_sha256 == b.text_sha256 == compute_text_fingerprint(a.text, a.structured)
        assert a.text_sha256 == EXPECTED_FINGERPRINTS[rule_id]

"""Opt-in validation of the HTML extractor against the real acquired files.

Runs only when ``data/raw`` holds the acquired files **and** they pass
``require_cleared`` (licence approved, review cleared, SHA-256 unchanged).
Otherwise every test skips with a reason, so CI (which has no raw files) is
unaffected. Deselect explicitly with ``-m "not local_corpus"``.

Assertions use IDs, counts, short anchors, markers and hashes. No extracted
text is stored or written anywhere by these tests.

The pinned ``EXPECTED_FINGERPRINTS`` are **drift detectors, not approvals**
(plan §4.3): a mismatch means the extractor or rules now produce different
text, which voids any review of that section. Nothing here grants indexing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mitra.ingestion.acquisition import AcquisitionError, AcquisitionRecord, require_cleared
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import LoadedRules, load_rules
from mitra.ingestion.extractors import extract_html
from mitra.ingestion.registry import LicenceRegistry, SourceEntry, load_registry
from mitra.ingestion.scanners import forbidden_hits

pytestmark = pytest.mark.local_corpus

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "data" / "processed" / "acquisition_manifest.jsonl"
RULES_DIR = REPO / "data" / "extraction_rules"

HTML_SOURCES = (
    "nimh-psychotherapies",
    "nimh-caring-for-your-mental-health",
    "nccih-meditation-and-mindfulness",
    "nccih-8-things-meditation-mindfulness",
)

# section_id -> (state, heading id or None, heading text)
EXPECTED: dict[str, list[tuple[str, SectionState, str | None, str]]] = {
    "nimh-psychotherapies": [
        ("what-is", SectionState.EXTRACTED, "part_2490", "What is psychotherapy?"),
        (
            "elements",
            SectionState.QUARANTINED,
            "part_2493",
            "What are the elements of psychotherapy?",
        ),
        (
            "choosing-therapist",
            SectionState.EXTRACTED,
            "part_2494",
            "What should I look for in a therapist?",
        ),
    ],
    "nimh-caring-for-your-mental-health": [
        ("overview", SectionState.EXTRACTED, "part_8444", "Overview"),
        (
            "self-care-tips",
            SectionState.EXTRACTED,
            "part_8445",
            "How can I take care of my mental health?",
        ),
    ],
    "nccih-meditation-and-mindfulness": [
        (
            "what-are",
            SectionState.EXTRACTED,
            "what-are-meditation-and-mindfulness",
            "What are meditation and mindfulness?",
        ),
        (
            "safety",
            SectionState.QUARANTINED,
            "are-meditation-and-mindfulness-practices-safe",
            "Are meditation and mindfulness practices safe?",
        ),
        (
            "how-it-works",
            SectionState.EXTRACTED,
            "how-do-meditation-and-mindfulness-work",
            "How do meditation and mindfulness work?",
        ),
        ("tips", SectionState.EXTRACTED, "tips-to-consider", "Tips To Consider"),
    ],
    "nccih-8-things-meditation-mindfulness": [
        (
            "intro",
            SectionState.EXTRACTED,
            None,
            "8 Things to Know About Meditation and Mindfulness",
        ),
        (
            "point-8",
            SectionState.QUARANTINED,
            None,
            "8 Things to Know About Meditation and Mindfulness",
        ),
    ],
}

EXPECTED_PUBLISHED = {
    "nimh-psychotherapies": "2024-02",
    "nimh-caring-for-your-mental-health": "2026-04",
    "nccih-meditation-and-mindfulness": "2022-06",
    "nccih-8-things-meditation-mindfulness": None,  # plan Q6: no visible date
}

# Phrases from excluded sections / page chrome that must never appear in any output.
NEVER_EMITTED = {
    "nimh-psychotherapies": [
        "How can I find a therapist",
        "digital health care",
        "Health hotlines",
        "Last Reviewed",
    ],
    "nimh-caring-for-your-mental-health": [
        "When should I seek professional help",
        "How can I find help",
        "Featured videos",
        "Learn more about",
        "Last Reviewed",
    ],
    "nccih-meditation-and-mindfulness": [
        "How popular",
        "Why do people practice",
        "health benefits of meditation",
        "NCCIH-Funded Research",
        "For More Information",
        "Key References",
        "Thinkstock",
        "Last Updated",
    ],
    "nccih-8-things-meditation-mindfulness": ["Here are 8 things", "Find out more"],
}

EXPECTED_FINGERPRINTS: dict[str, dict[str, str]] = {
    "nimh-psychotherapies": {
        "what-is": "e1bb35ee4cc0b815c02c86c68dc186fe8ff7a9f1ced1ef61660dbb7c088c77ec",
        "elements": "626d87fb0897b6c4511aeb346646e19c9945e96a10879036b4a18b6512b09b30",
        "choosing-therapist": "d5c18fa2fbdb9d3550987bc96ca3345afdb8122d474b03aee38c0de78fb739e7",
    },
    "nimh-caring-for-your-mental-health": {
        "overview": "490652cd279fdfd10dedc1f406a60ca13e08f3889ad4c47872bd479f9b48835d",
        "self-care-tips": "40d18425c736099bc03ce4092fd6ebd3a885fc3306dcd118e02875ea24f549e5",
    },
    "nccih-meditation-and-mindfulness": {
        "what-are": "d6bffb308e6a0aa579aa864c6d9fea20e0795421647eb56753ee60c86794187f",
        "safety": "b5c8fe22ffb9194ce674a7d9f77be034c41d4088f8022e0a772d21a9cedb48e9",
        "how-it-works": "59287d041dc0d5491283d19510c58d76824fac1bdd3678e147a3ff45f5592032",
        "tips": "bbfe3f02ecfd490a71aac8d34893ab865b22c3ffab74a9e3cf5154494aefc89d",
    },
    "nccih-8-things-meditation-mindfulness": {
        "intro": "6f3e3174b3b2e843309bb6acc1f9ad2e8af2c4ea07015daacbea1ab18e230572",
        "point-8": "ea7377bfeaf98d06ebee3eda6d5a43c49eaa44f287dee800c2507b3009b83782",
    },
}


def _registry() -> LicenceRegistry:
    return load_registry(REPO / "data" / "sources.yaml")


def _inputs(source_id: str) -> tuple[SourceEntry, AcquisitionRecord, Path, LoadedRules]:
    registry = _registry()
    try:
        record = require_cleared(registry, source_id, path=MANIFEST, repo_root=REPO)
    except AcquisitionError as exc:
        pytest.skip(f"local corpus unavailable for {source_id}: {exc}")
    entry = registry.get(source_id)
    assert entry is not None
    return entry, record, REPO / record.stored_path, load_rules(RULES_DIR / f"{source_id}.yaml")


def _extract(source_id: str) -> tuple[ExtractedSection, ...]:
    entry, record, path, rules = _inputs(source_id)
    return extract_html(source=entry, record=record, file_path=path, loaded=rules)


@pytest.mark.parametrize("source_id", HTML_SOURCES)
class TestRealHtmlSources:
    def test_sections_headings_and_states(self, source_id: str) -> None:
        sections = _extract(source_id)
        expected = EXPECTED[source_id]
        assert [s.section_id for s in sections] == [f"{source_id}#{e[0]}" for e in expected]
        for section, (_, state, heading_id, heading_text) in zip(sections, expected, strict=True):
            assert section.state is state
            assert section.locator.kind == "html"
            assert section.locator.heading_id == heading_id
            assert section.locator.heading_text == heading_text
        assert [s.order for s in sections] == list(range(1, len(sections) + 1))

    def test_exclusions_and_forbidden_content(self, source_id: str) -> None:
        for section in _extract(source_id):
            for phrase in NEVER_EMITTED[source_id]:
                assert phrase.casefold() not in section.text.casefold(), (
                    section.section_id,
                    phrase,
                )
            assert forbidden_hits(section.text) == ()
            for token in ("http", "www.", "<", "{"):
                assert token not in section.text, (section.section_id, token)

    def test_provenance(self, source_id: str) -> None:
        _, record, _, rules = _inputs(source_id)
        for section in _extract(source_id):
            assert section.source_sha256 == record.sha256 == rules.rules.source_sha256
            assert section.rules.rules_sha256 == rules.file_sha256
            assert section.citation.published_date == EXPECTED_PUBLISHED[source_id]
            assert section.citation.final_url == record.final_url
            for link in section.links:
                assert link.href.scheme == "https"
                assert str(link.href) not in section.text

    def test_fingerprints_deterministic_and_pinned(self, source_id: str) -> None:
        first, second = _extract(source_id), _extract(source_id)
        for a, b in zip(first, second, strict=True):
            assert a.text_sha256 == b.text_sha256 == compute_text_fingerprint(a.text)
            rule_id = a.section_id.split("#", 1)[1]
            assert a.text_sha256 == EXPECTED_FINGERPRINTS[source_id][rule_id], a.section_id


class TestCorpusWide:
    def test_eleven_html_sections_three_quarantined(self) -> None:
        sections = [s for sid in HTML_SOURCES for s in _extract(sid)]
        assert len(sections) == 11
        quarantined = {s.section_id for s in sections if s.state is SectionState.QUARANTINED}
        assert quarantined == {
            "nimh-psychotherapies#elements",  # scanner: self-harm, suicide
            "nccih-meditation-and-mindfulness#safety",  # review note flag
            "nccih-8-things-meditation-mindfulness#point-8",  # review note flag
        }

    def test_quarantine_reasons(self) -> None:
        by_id = {s.section_id: s for sid in HTML_SOURCES for s in _extract(sid)}
        elements = by_id["nimh-psychotherapies#elements"]
        assert elements.flags.sensitive_terms == ("self-harm", "suicide")
        assert elements.flags.review_note is False
        for sid in (
            "nccih-meditation-and-mindfulness#safety",
            "nccih-8-things-meditation-mindfulness#point-8",
        ):
            assert by_id[sid].flags.review_note is True
            assert by_id[sid].flags.sensitive_terms == ()

    def test_counts_and_boundaries(self) -> None:
        by_id = {s.section_id: s for sid in HTML_SOURCES for s in _extract(sid)}

        def bullets(section_id: str) -> int:
            return sum(line.startswith("- ") for line in by_id[section_id].text.split("\n"))

        assert bullets("nimh-caring-for-your-mental-health#self-care-tips") == 8
        assert bullets("nccih-meditation-and-mindfulness#tips") == 3
        assert bullets("nimh-psychotherapies#elements") == 8
        assert bullets("nimh-psychotherapies#choosing-therapist") == 6
        safety = by_id["nccih-meditation-and-mindfulness#safety"].text
        assert "\nMore\n" in safety  # the h4#more subsection stays inside the safety passage
        what_is = by_id["nimh-psychotherapies#what-is"].text
        assert "\nPsychotherapy and other treatment options\n" in what_is  # the H3 is included

    def test_removed_navigation_kept_in_provenance(self) -> None:
        by_id = {s.section_id: s for sid in HTML_SOURCES for s in _extract(sid)}
        for sid in (
            "nimh-caring-for-your-mental-health#self-care-tips",
            "nccih-8-things-meditation-mindfulness#point-8",
        ):
            removed = [link for link in by_id[sid].links if link.removed_sentence]
            assert len(removed) == 1, sid


# Fingerprint of point 8 *before* the bullet marker was restored (rules 1.0.0).
POINT8_WORDING_FINGERPRINT = "db848768d3ec798adbca3a605f3a187809dfff854ed23671ae265fdd4ed0086b"
POINT8_LINK = "https://www.nccih.nih.gov/health/meditation-and-mindfulness-what-you-need-to-know"


class TestPoint8Regression:
    """nccih-8-things#point-8: wording intact, link line removed, marker restored, quarantined."""

    def _point8(self) -> ExtractedSection:
        sections = _extract("nccih-8-things-meditation-mindfulness")
        return next(s for s in sections if s.section_id.endswith("#point-8"))

    def test_substantive_wording_unchanged(self) -> None:
        text = self._point8().text
        assert compute_text_fingerprint(text.removeprefix("- ")) == POINT8_WORDING_FINGERPRINT

    def test_bullet_marker_preserved(self) -> None:
        text = self._point8().text
        assert text.startswith("- Meditation and mindfulness practices are usually considered")
        assert sum(line.startswith("- ") for line in text.split("\n")) == 1

    def test_find_out_more_excluded_but_kept_in_provenance(self) -> None:
        point8 = self._point8()
        assert "find out more" not in point8.text.casefold()
        assert "What You Need To Know" not in point8.text
        assert [(str(link.href), link.removed_sentence) for link in point8.links] == [
            (POINT8_LINK, True)
        ]
        assert point8.links[0].text.startswith("Find out more")

    def test_still_quarantined(self) -> None:
        point8 = self._point8()
        assert point8.state is SectionState.QUARANTINED
        assert point8.flags.review_note is True

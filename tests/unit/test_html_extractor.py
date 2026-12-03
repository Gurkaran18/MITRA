"""HTML extraction engine tests on a synthetic fixture (placeholder text only).

The fixture copies the *structure* of the approved sources (section/h2 ids,
inline <style> inside a heading, nav/aside/script/iframe/img, ol.tipsol) but no
real source text. Every failure must be all-or-nothing: an ``ExtractionError``
and zero sections.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from mitra.ingestion.acquisition import AcquisitionRecord
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import (
    ExtractionRuleSet,
    LoadedRules,
)
from mitra.ingestion.extractors import ExtractionError, extract_html
from mitra.ingestion.extractors.html import EXTRACTOR_VERSION
from mitra.ingestion.registry import SourceEntry
from mitra.ingestion.review import ReviewDecision, ReviewType, SectionReview, derive_state

FIXTURE = Path(__file__).parents[1] / "fixtures" / "extraction" / "synthetic_page.html"
SOURCE_ID = "synthetic-source"
FINAL_URL = "https://site.example/health/topics/placeholder"
REVIEW_NOTE = "Synthetic review note: use alpha, beta and tip three only; flag tip three."
RULES_FILE_SHA = "f" * 64
ROOT = "article#main_content_inner"

ALPHA_TEXT = (
    "Alpha placeholder opening sentence. Alpha continues with alpha link wording here.\n"
    "- Alpha item one.\n"
    "- Alpha item two.\n"
    "Alpha subheading\n"
    "Alpha closing sentence."
)
BETA_TEXT = "Beta placeholder opening sentence.\nBeta closing sentence."
# The <li> wraps <p> blocks: one line per block, the first keeps the bullet marker.
TIP3_TEXT = "- Tip three placeholder about calm breathing.\nRead more placeholder"
NEVER_EMITTED = (
    "SCRIPT-HEAD-MARKER",
    "SCRIPT-INLINE-MARKER",
    "NOSCRIPT-MARKER",
    "NAV-MARKER",
    "ASIDE-MARKER",
    "HIDDEN-MARKER",
    "FIGCAPTION-MARKER",
    "IMG-ALT-MARKER",
    "IFRAME-MARKER",
    "FOOTER-MARKER",
    "GAMMA-EXCLUDED-MARKER",
    "INTRO-TWO-MARKER",
    "TIP-ONE-MARKER",
    "TIP-TWO-MARKER",
    "h2fix",
    "Last Reviewed",
    "alpha pointer page",
)


# ---------------- builders ----------------


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def alpha_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "html_section",
        "rule_id": "alpha",
        "title": "Alpha heading?",
        "basis": "use alpha",
        "root": ROOT,
        "heading": {"level": 2, "id": "part_1", "text": "Alpha heading?"},
        "expect": {
            "starts_with": "Alpha placeholder opening sentence.",
            "ends_with": "Alpha closing sentence.",
            "element_counts": {"p": 2, "ul": 1, "li": 2, "h3": 1, "img": 1},
        },
        "remove_sentences": [
            {
                "exact_text": "See the alpha pointer page for more.",
                "must_contain": "alpha pointer page",
                "basis": "navigation pointer",
            }
        ],
    }
    rule.update(over)
    return rule


def beta_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "html_section",
        "rule_id": "beta",
        "title": "Beta heading",
        "basis": "use beta",
        "root": ROOT,
        "heading": {"level": 2, "id": "part_2", "text": "Beta heading"},
        "expect": {
            "starts_with": "Beta placeholder opening sentence.",
            "ends_with": "Beta closing sentence.",
            "element_counts": {"p": 2, "figure": 1},
        },
    }
    rule.update(over)
    return rule


def tip3_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "html_element",
        "rule_id": "tip-3",
        "title": "Tip three",
        "basis": "use tip three, flag it",
        "human_review": True,
        "root": ROOT,
        "container_selector": "ol.tipsol",
        "element": "li",
        "index": 3,
        "expected_siblings": 3,
        "expect": {"starts_with": "- Tip three placeholder", "ends_with": "Read more placeholder"},
    }
    rule.update(over)
    return rule


def ruleset(
    source_sha: str, rules: list[dict[str, Any]] | None = None, **over: Any
) -> dict[str, Any]:
    rules = rules if rules is not None else [alpha_rule(), beta_rule(), tip3_rule()]
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_sha256": source_sha,
        "format": "html",
        "rules_version": "1.0.0",
        "review_note_sha256": sha(REVIEW_NOTE),
        "published": {"date": "2025-03", "marker": "Last Reviewed: March 2025"},
        "rules": rules,
        "reading_order": [r["rule_id"] for r in rules],
        "excluded": [
            {"description": "gamma", "basis": "not approved", "marker_phrases": ["GAMMA-EXCLUDED"]},
            {"description": "tips 1-2", "basis": "not approved", "marker_phrases": ["TIP-ONE"]},
        ],
    }
    data.update(over)
    return data


def loaded(data: dict[str, Any]) -> LoadedRules:
    rs = ExtractionRuleSet.model_validate(data)
    return LoadedRules(rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint())


def source(**over: Any) -> SourceEntry:
    data: dict[str, Any] = {
        "id": SOURCE_ID,
        "name": "Synthetic Placeholder Page",
        "publisher": "Placeholder Publisher",
        "source_url": "https://site.example/health/placeholder",
        "category": "general",
        "format": "html",
        "licence": {
            "type": "public_domain_us_gov",
            "evidence_url": "https://site.example/policies",
            "redistribution": "allowed",
            "attribution_required": True,
            "attribution_text": "Source: Placeholder Publisher.",
            "commercial_use": "allowed",
        },
        "status": "approved",
        "verification": {"checked_at": "2026-11-25", "method": "read directly"},
    }
    data.update(over)
    return SourceEntry.model_validate(data)


def record(file_sha: str, **over: Any) -> AcquisitionRecord:
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_url": "https://site.example/health/placeholder",
        "final_url": FINAL_URL,
        "format": "html",
        "licence_type": "public_domain_us_gov",
        "registry_version": 1,
        "sha256": file_sha,
        "size_bytes": 1,
        "content_type": "text/html",
        "stored_path": "data/raw/synthetic-source/x.html",
        "retrieved_at": "2026-11-25T10:00:00Z",
        "rights_scan": "scanned",
        "review_status": "cleared",
        "review_note": REVIEW_NOTE,
        "reviewed_at": "2026-11-25T11:00:00Z",
    }
    data.update(over)
    return AcquisitionRecord.model_validate(data)


class Case:
    """One extraction attempt with consistent hashes unless a test overrides them."""

    def __init__(self, tmp_path: Path, html: str | None = None) -> None:
        self.html = FIXTURE.read_text(encoding="utf-8") if html is None else html
        self.path = tmp_path / "page.html"
        self.path.write_text(self.html, encoding="utf-8")
        self.sha = sha(self.path.read_bytes())

    def run(
        self,
        rules: list[dict[str, Any]] | None = None,
        *,
        src: SourceEntry | None = None,
        rec: AcquisitionRecord | None = None,
        rules_data: dict[str, Any] | None = None,
        loaded_rules: LoadedRules | None = None,
        **ruleset_over: Any,
    ) -> tuple[ExtractedSection, ...]:
        lr = loaded_rules or loaded(rules_data or ruleset(self.sha, rules, **ruleset_over))
        return extract_html(
            source=src or source(), record=rec or record(self.sha), file_path=self.path, loaded=lr
        )


def mutated(tmp_path: Path, old: str, new: str, count: int = 1) -> Case:
    html = FIXTURE.read_text(encoding="utf-8")
    assert html.count(old) >= 1, f"fixture does not contain {old!r}"
    return Case(tmp_path, html.replace(old, new, count))


def fails(case: Case, code: str, *args: Any, **kwargs: Any) -> ExtractionError:
    with pytest.raises(ExtractionError) as info:
        case.run(*args, **kwargs)
    assert info.value.code == code, str(info.value)
    return info.value


# ---------------- valid extraction ----------------


class TestValidExtraction:
    def test_sections_text_and_provenance(self, tmp_path: Path) -> None:
        alpha, beta, tip3 = Case(tmp_path).run()
        assert [s.section_id for s in (alpha, beta, tip3)] == [
            f"{SOURCE_ID}#alpha",
            f"{SOURCE_ID}#beta",
            f"{SOURCE_ID}#tip-3",
        ]
        assert alpha.text == ALPHA_TEXT
        assert beta.text == BETA_TEXT
        assert tip3.text == TIP3_TEXT

        assert alpha.title == "Alpha heading?"
        assert alpha.locator.kind == "html"
        assert alpha.locator.heading_id == "part_1"
        assert alpha.locator.css_path == f"{ROOT} h2#part_1"
        assert tip3.locator.css_path == f"{ROOT} ol.tipsol > li:nth-of-type(3)"

        for s in (alpha, beta, tip3):
            assert s.text_sha256 == compute_text_fingerprint(s.text)
            assert s.source_sha256 == sha(FIXTURE.read_bytes())
            assert s.rules.rules_sha256 == RULES_FILE_SHA
            assert s.rules.extractor_version == EXTRACTOR_VERSION
            assert s.citation.published_date == "2025-03"
            assert str(s.citation.final_url) == FINAL_URL
            assert s.citation.attribution == "Source: Placeholder Publisher."
            assert s.licence_type == "public_domain_us_gov"

    def test_states_never_approved(self, tmp_path: Path) -> None:
        alpha, beta, tip3 = Case(tmp_path).run()
        assert alpha.state is SectionState.EXTRACTED
        assert beta.state is SectionState.EXTRACTED
        assert tip3.state is SectionState.QUARANTINED
        assert tip3.flags.review_note is True

    def test_unknown_date_is_none(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run(published=None)
        assert all(s.citation.published_date is None for s in sections)

    def test_deterministic(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        first = [s.model_dump(mode="json") for s in case.run()]
        second = [s.model_dump(mode="json") for s in case.run()]
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


class TestReadingOrder:
    def test_order_follows_reading_order(self, tmp_path: Path) -> None:
        assert [s.order for s in Case(tmp_path).run()] == [1, 2, 3]

    def test_reading_order_against_document_order_fails(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "reading_order", reading_order=["beta", "alpha", "tip-3"])

    def test_list_items_keep_document_order(self, tmp_path: Path) -> None:
        (alpha, *_) = Case(tmp_path).run()
        lines = alpha.text.split("\n")
        assert lines.index("- Alpha item one.") < lines.index("- Alpha item two.")


# ---------------- root and selectors ----------------


class TestRootEnforcement:
    def test_root_matching_several_elements_fails(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "root_count", [alpha_rule(root="section.box_section")])

    def test_missing_root_fails(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "root_count", [alpha_rule(root="article#missing")])

    def test_heading_outside_root_fails(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "outside_root", [alpha_rule(root="div.box")])

    def test_container_outside_root_is_not_found(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "container_count", [tip3_rule(root="div.box")])

    def test_section_stops_at_root_end(self, tmp_path: Path) -> None:
        # The last h2 inside the narrower root has no next h2: the section ends with the root.
        html = FIXTURE.read_text(encoding="utf-8").replace(
            '<section class="box_section">\n<h2 id="part_2">',
            '<section class="box_section only">\n<h2 id="part_2">',
        )
        sections = Case(tmp_path, html).run([beta_rule(root="section.only")])
        assert sections[0].text == BETA_TEXT

    def test_section_does_not_bleed_past_root(self, tmp_path: Path) -> None:
        html = FIXTURE.read_text(encoding="utf-8").replace(
            '<section class="box_section">\n<h2 id="part_3">',
            '<section class="box_section last">\n<h2 id="part_3">',
        )
        rule = beta_rule(
            rule_id="gamma",
            root="section.last",
            heading={"level": 2, "id": "part_3", "text": "Gamma excluded heading"},
            expect={"starts_with": "GAMMA", "ends_with": "placeholder text."},
        )
        (gamma,) = Case(tmp_path, html).run([rule], excluded=[])
        assert "Intro placeholder" not in gamma.text
        assert "Tip three" not in gamma.text


class TestSelectorsAtRuntime:
    """Rules altered with ``model_copy`` skip validation; the engine re-checks selectors."""

    @pytest.mark.parametrize(
        "selector",
        ["ol > li", "ol.tipsol, ul", "ol[class]", "body ol.tipsol", "ol:first-child", "*"],
    )
    def test_unsupported_container_selector(self, tmp_path: Path, selector: str) -> None:
        case = Case(tmp_path)
        good = loaded(ruleset(case.sha, [tip3_rule()]))
        bad_rule = good.rules.rules[0].model_copy(update={"container_selector": selector})
        rs = good.rules.model_copy(update={"rules": (bad_rule,)})
        lr = LoadedRules.model_construct(
            rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint()
        )
        fails(case, "unsupported_selector", loaded_rules=lr)

    @pytest.mark.parametrize("selector", ["body", "html", "main > article", "main:has(p)"])
    def test_unsupported_root_selector(self, tmp_path: Path, selector: str) -> None:
        case = Case(tmp_path)
        good = loaded(ruleset(case.sha, [alpha_rule()]))
        bad_rule = good.rules.rules[0].model_copy(update={"root": selector})
        rs = good.rules.model_copy(update={"rules": (bad_rule,)})
        lr = LoadedRules.model_construct(
            rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint()
        )
        fails(case, "unsupported_selector", loaded_rules=lr)

    def test_descendant_selector_inside_root(self, tmp_path: Path) -> None:
        rule = tip3_rule(root="main", container_selector="article ol.tipsol")
        (tip3,) = Case(tmp_path).run([rule])
        assert tip3.text == TIP3_TEXT


# ---------------- headings and counts ----------------


class TestHeadings:
    def test_missing_heading(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, 'id="part_2"', 'id="part_2x"'), "heading_count")

    def test_duplicate_heading_id(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path, "<p>Beta closing sentence.</p>", '<p id="part_2">Beta closing sentence.</p>'
        )
        fails(case, "heading_count")

    def test_duplicate_heading_text(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path,
            '<h2 id="part_3">Gamma excluded heading</h2>',
            '<h2 id="part_3">Beta heading</h2>',
        )
        fails(case, "duplicate_heading")

    def test_changed_heading_text(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, ">Beta heading<", ">Beta heading renamed<"), "heading_text_changed")

    def test_changed_heading_level(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path, '<h2 id="part_2">Beta heading</h2>', '<h3 id="part_2">Beta heading</h3>'
        )
        fails(case, "heading_level", [beta_rule()])

    def test_inline_style_in_heading_is_ignored(self, tmp_path: Path) -> None:
        (alpha, *_) = Case(tmp_path).run()
        assert alpha.locator.heading_text == "Alpha heading?"


class TestCounts:
    def test_extra_list_item(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path, "<li>Alpha item two.</li>", "<li>Alpha item two.</li><li>Extra.</li>"
        )
        fails(case, "element_count")

    def test_extra_tip(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path, "<li>Tip two TIP-TWO-MARKER.</li>", "<li>Tip two.</li><li>Tip 2b.</li>"
        )
        fails(case, "element_count")

    def test_missing_container(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, '<ol class="tipsol">', '<ol class="tips">'), "container_count")

    def test_duplicate_container(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path, '<div class="box">', '<ol class="tipsol"><li>x</li></ol><div class="box">'
        )
        fails(case, "container_count")

    def test_bullet_count(self, tmp_path: Path) -> None:
        rule = alpha_rule(expect={**alpha_rule()["expect"], "bullet_count": 3})
        fails(Case(tmp_path), "bullet_count", [rule])

    def test_unexpected_media(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path,
            "<p>Beta closing sentence.</p>",
            '<img src="x.png"><p>Beta closing sentence.</p>',
        )
        rule = beta_rule(expect={**beta_rule()["expect"], "element_counts": {"p": 2, "img": 1}})
        fails(case, "element_count", [rule])

    def test_changed_start_and_end(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, "Beta placeholder opening", "Beta new opening"), "starts_with")
        fails(
            mutated(tmp_path, "Beta closing sentence.", "Beta closing sentence changed."),
            "ends_with",
        )

    def test_overlapping_rules_fail(self, tmp_path: Path) -> None:
        gamma = beta_rule(
            rule_id="gamma",
            heading={"level": 2, "id": "part_3", "text": "Gamma excluded heading"},
            expect={"starts_with": "GAMMA"},
        )
        fails(Case(tmp_path), "overlapping_rules", [gamma, tip3_rule()], excluded=[])


# ---------------- stripping, links, removals ----------------


class TestStripping:
    def test_chrome_scripts_styles_media_never_emitted(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run()
        joined = "\n".join(s.text for s in sections)
        for marker in NEVER_EMITTED:
            assert marker not in joined, marker
        assert "{" not in joined
        assert "<" not in joined


class TestLinks:
    def test_link_wording_kept_destination_in_provenance(self, tmp_path: Path) -> None:
        alpha, _, tip3 = Case(tmp_path).run()
        assert "alpha link wording" in alpha.text
        assert "/topics/alpha" not in alpha.text
        assert "http" not in alpha.text
        hrefs = {link.text: (str(link.href), link.removed_sentence) for link in alpha.links}
        assert hrefs["alpha link wording"] == ("https://site.example/topics/alpha", False)
        assert [(link.text, str(link.href)) for link in tip3.links] == [
            ("Read more placeholder", "https://placeholder.example/more")
        ]

    def test_non_http_link_fails(self, tmp_path: Path) -> None:
        case = mutated(tmp_path, 'href="/topics/alpha"', 'href="mailto:someone@site.example"')
        fails(case, "unsupported_link_scheme")


class TestSentenceRemoval:
    def test_exact_sentence_removed_and_link_flagged(self, tmp_path: Path) -> None:
        (alpha, *_) = Case(tmp_path).run()
        assert "pointer" not in alpha.text
        assert alpha.text.endswith("Alpha closing sentence.")
        pointer = next(link for link in alpha.links if link.text == "alpha pointer page")
        assert pointer.removed_sentence is True
        assert str(pointer.href) == "https://site.example/alpha-pointer"

    def test_missing_sentence_fails(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, "for more.</p>", "for details.</p>"), "sentence_removal_count")

    def test_duplicated_sentence_fails(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path,
            "<p>Alpha closing sentence.",
            "<p>See the alpha pointer page for more.</p><p>Alpha closing sentence.",
        )
        rule = alpha_rule(expect={**alpha_rule()["expect"], "element_counts": {}})
        fails(case, "sentence_removal_count", [rule])

    def test_link_dropped_when_not_kept(self, tmp_path: Path) -> None:
        removal = {**alpha_rule()["remove_sentences"][0], "keep_url_in_provenance": False}
        (alpha,) = Case(tmp_path).run([alpha_rule(remove_sentences=[removal])])
        assert [link.text for link in alpha.links] == ["alpha link wording"]


# ---------------- hashes and gates ----------------


class TestHashesAndGates:
    def test_changed_file_byte(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        good_sha = case.sha
        case.path.write_bytes(case.path.read_bytes().replace(b"Beta", b"Bet4", 1))
        fails(case, "source_hash_mismatch", rec=record(good_sha), rules_data=ruleset(good_sha))

    def test_stale_rules_source_hash(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        fails(case, "source_hash_mismatch", rules_data=ruleset("0" * 64))

    def test_registry_hash_mismatch(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_hash_mismatch", src=source(sha256="1" * 64))

    def test_review_note_hash_mismatch(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        rec = record(case.sha, review_note="A different review note for some other rule set.")
        fails(case, "review_note_hash_mismatch", rec=rec)

    def test_review_not_cleared(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        fails(case, "review_not_cleared", rec=record(case.sha, review_status="pending"))

    def test_unapproved_source(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_not_approved", src=source(status="needs_verification"))

    def test_tampered_rules_fingerprint(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        good = loaded(ruleset(case.sha))
        lr = LoadedRules(rules=good.rules, file_sha256=RULES_FILE_SHA, fingerprint="2" * 64)
        fails(case, "rules_tampered", loaded_rules=lr)

    def test_other_source_rules(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        fails(case, "source_mismatch", rules_data=ruleset(case.sha, source_id="other-source"))

    def test_not_utf8(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        case.path.write_bytes(b"\xff\xfe<html></html>")
        case.sha = sha(case.path.read_bytes())
        fails(case, "not_utf8")

    def test_missing_published_marker(self, tmp_path: Path) -> None:
        fails(mutated(tmp_path, "March 2025", "May 2025"), "published_marker")


# ---------------- scanners ----------------


class TestForbiddenContent:
    @pytest.mark.parametrize(
        "injected",
        [
            "If you are in crisis, call or text 988.",
            "Call 1-800-555-0100 any time.",
            "Text HOME to 741741.",
            "Contact the National Helpline.",
            "Visit www.placeholder.gov for help.",
            "Write to help@placeholder.org.",
            "Photo ©Thinkstock.",
        ],
    )
    def test_crisis_contact_or_link_fails_source(self, tmp_path: Path, injected: str) -> None:
        case = mutated(
            tmp_path, "<p>Beta closing sentence.</p>", f"<p>{injected} Beta closing sentence.</p>"
        )
        err = fails(case, "forbidden_content")
        assert injected not in str(err)

    def test_harmless_wording_passes(self, tmp_path: Path) -> None:
        harmless = (
            "Also called talk therapy. In 1988, 6,703 people took part; 8 percent. Call a friend."
        )
        case = mutated(
            tmp_path,
            "<p>Beta closing sentence.</p>",
            f"<p>{harmless}</p><p>Beta closing sentence.</p>",
        )
        rule = beta_rule(expect={**beta_rule()["expect"], "element_counts": {}})
        (beta,) = case.run([rule])
        assert harmless in beta.text


# ---------------- fail closed, no fallback ----------------


class TestNoFallback:
    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ('id="part_1"', 'id="gone_1"'),
            ('id="part_2"', 'id="gone_2"'),
            ('<ol class="tipsol">', '<ol class="gone">'),
            ('<article id="main_content_inner">', '<article id="gone">'),
        ],
    )
    def test_any_broken_anchor_yields_nothing(self, tmp_path: Path, old: str, new: str) -> None:
        case = mutated(tmp_path, old, new)
        with pytest.raises(ExtractionError):
            case.run()

    def test_output_is_only_the_allow_listed_units(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run()
        assert sum(len(s.text) for s in sections) == len(ALPHA_TEXT) + len(BETA_TEXT) + len(
            TIP3_TEXT
        )

    def test_excluded_marker_in_approved_text_fails(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path,
            "Beta placeholder opening sentence.",
            "Beta placeholder opening sentence. TIP-ONE.",
        )
        fails(case, "excluded_content")


# ---------------- quarantine ----------------


class TestQuarantine:
    def test_sensitive_terms_quarantine(self, tmp_path: Path) -> None:
        case = mutated(
            tmp_path,
            "<p>Beta closing sentence.</p>",
            "<p>Plan for thoughts of self-harm.</p><p>Beta closing sentence.</p>",
        )
        rule = beta_rule(expect={**beta_rule()["expect"], "element_counts": {}})
        (beta,) = case.run([rule])
        assert beta.state is SectionState.QUARANTINED
        assert beta.flags.sensitive_terms == ("self-harm",)
        assert beta.flags.review_note is False

    def test_quarantine_survives_round_trip_and_standard_review(self, tmp_path: Path) -> None:
        *_, tip3 = Case(tmp_path).run()
        restored = ExtractedSection.model_validate_json(tip3.model_dump_json())
        assert restored.state is SectionState.QUARANTINED
        assert restored.flags == tip3.flags
        standard = SectionReview(
            section_id=tip3.section_id,
            text_sha256=tip3.text_sha256,
            source_sha256=tip3.source_sha256,
            rules_sha256=tip3.rules.rules_sha256,
            extractor_version=tip3.rules.extractor_version,
            decision=ReviewDecision.APPROVE,
            review_type=ReviewType.STANDARD,
            note="standard review must not approve quarantine",
            reviewed_at="2026-11-25T12:00:00Z",  # type: ignore[arg-type]
        )
        assert derive_state(restored, []) is SectionState.QUARANTINED
        assert derive_state(restored, [standard]) is SectionState.QUARANTINED


# ---------------- logs and errors carry no text ----------------


class TestNoTextInLogs:
    def test_success_and_failure_logs(self, tmp_path: Path) -> None:
        with capture_logs() as logs:
            Case(tmp_path).run()
            with pytest.raises(ExtractionError) as info:
                mutated(tmp_path, "Beta closing sentence.", "Beta closing changed.").run()
        dumped = json.dumps(logs) + str(info.value)
        for fragment in ("placeholder", "Alpha", "Beta closing", "Tip three"):
            assert fragment not in dumped
        assert {e["event"] for e in logs} == {"html_extraction_complete", "html_extraction_failed"}


class TestListItemMarkers:
    def test_li_wrapping_paragraphs_keeps_one_marker(self, tmp_path: Path) -> None:
        *_, tip3 = Case(tmp_path).run()
        lines = tip3.text.split("\n")
        assert lines == ["- Tip three placeholder about calm breathing.", "Read more placeholder"]

    def test_removed_link_line_inside_li(self, tmp_path: Path) -> None:
        removal = {"exact_text": "Read more placeholder", "basis": "link line not approved"}
        rule = tip3_rule(
            expect={"starts_with": "- Tip three placeholder", "ends_with": "calm breathing."},
            remove_sentences=[removal],
        )
        (tip3,) = Case(tmp_path).run([rule])
        assert tip3.text == "- Tip three placeholder about calm breathing."
        assert tip3.state is SectionState.QUARANTINED
        assert [(str(link.href), link.removed_sentence) for link in tip3.links] == [
            ("https://placeholder.example/more", True)
        ]

    def test_plain_li_unchanged(self, tmp_path: Path) -> None:
        (alpha, *_) = Case(tmp_path).run()
        assert "- Alpha item one.\n- Alpha item two." in alpha.text

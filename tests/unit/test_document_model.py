"""Extracted-section contract and review-derived state (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from mitra.ingestion.document_model import (
    BBox,
    DuplicateGroup,
    ExtractedSection,
    SectionState,
    StructuredColumns,
    compute_text_fingerprint,
)
from mitra.ingestion.review import (
    DuplicateGroupError,
    ReviewDecision,
    ReviewError,
    ReviewType,
    SectionReview,
    check_review,
    derive_state,
    is_group_indexable,
    is_indexable,
    required_reasons,
)

SHA = "a" * 64
T0 = datetime(2026, 11, 26, 9, 0, tzinfo=UTC)
TEXT = "Placeholder passage about breathing slowly."


def section(**overrides: Any) -> ExtractedSection:
    text = overrides.pop("text", TEXT)
    structured = overrides.pop("structured", None)
    data: dict[str, Any] = {
        "section_id": "example-source#intro",
        "source_id": "example-source",
        "source_sha256": SHA,
        "licence_type": "public_domain_us_gov",
        "title": "Intro",
        "text": text,
        "structured": structured,
        "order": 1,
        "locator": {
            "kind": "html",
            "heading_id": "part_1",
            "heading_text": "Intro",
            "css_path": "main section h2#part_1",
        },
        "citation": {
            "publisher": "Example Agency",
            "title": "Example Page",
            "published_date": "2024-02",
            "url": "https://www.example.gov/page",
            "final_url": "https://www.example.gov/page",
            "attribution": "Source: Example Agency.",
        },
        "rules": {"rules_version": "1.0.0", "rules_sha256": SHA, "extractor_version": "0.1.0"},
        "text_sha256": compute_text_fingerprint(text, structured),
        "state": "extracted",
    }
    data.update(overrides)
    return ExtractedSection.model_validate(data)


def quarantined(**overrides: Any) -> ExtractedSection:
    return section(state="quarantined", flags={"sensitive_terms": ["self-harm"]}, **overrides)


def review(sec: ExtractedSection, **overrides: Any) -> SectionReview:
    data: dict[str, Any] = {
        "section_id": sec.section_id,
        "text_sha256": sec.text_sha256,
        "source_sha256": sec.source_sha256,
        "rules_sha256": sec.rules.rules_sha256,
        "extractor_version": sec.rules.extractor_version,
        "decision": "approve",
        "review_type": "standard",
        "note": "Read the full passage; suitable for wellness education.",
        "reviewed_at": T0,
    }
    data.update(overrides)
    return SectionReview.model_validate(data)


# ---------------- section contract ----------------


class TestExtractedSection:
    def test_valid_extracted(self) -> None:
        sec = section()
        assert sec.state is SectionState.EXTRACTED
        assert TEXT not in repr(sec)  # text never in repr

    def test_valid_quarantined(self) -> None:
        assert quarantined().state is SectionState.QUARANTINED

    def test_review_note_flag_quarantines(self) -> None:
        sec = section(state="quarantined", flags={"review_note": True})
        assert sec.flags.review_note

    @pytest.mark.parametrize("state", ["index_approved", "rejected"])
    def test_extraction_cannot_set_review_states(self, state: str) -> None:
        with pytest.raises(ValidationError, match="derived from human review"):
            section(state=state)

    def test_flagged_section_must_be_quarantined(self) -> None:
        with pytest.raises(ValidationError, match="must be 'quarantined'"):
            section(flags={"review_note": True})

    def test_quarantine_requires_a_flag(self) -> None:
        with pytest.raises(ValidationError, match="requires a review-note flag"):
            section(state="quarantined")

    def test_fingerprint_must_match_text(self) -> None:
        with pytest.raises(ValidationError, match="text_sha256 does not match"):
            section(text_sha256="b" * 64)

    def test_fingerprint_covers_structured_columns(self) -> None:
        cols = StructuredColumns.model_validate(
            {
                "columns": [
                    {"key": "stress", "label": "Stress", "items": ["S1"]},
                    {"key": "anxiety", "label": "Anxiety", "items": ["A1"]},
                ]
            }
        )
        sec = section(structured=cols)
        assert sec.text_sha256 != compute_text_fingerprint(TEXT)
        with pytest.raises(ValidationError, match="text_sha256"):
            section(structured=cols, text_sha256=compute_text_fingerprint(TEXT))

    @pytest.mark.parametrize(
        "section_id",
        ["other-source#intro", "example-source#", "example-source", "example-source#Bad_Id"],
    )
    def test_section_id_must_be_source_hash_rule(self, section_id: str) -> None:
        with pytest.raises(ValidationError):
            section(section_id=section_id)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"source_id": "Bad_ID"},
            {"source_sha256": "xyz"},
            {"source_sha256": "A" * 64},
            {"text": ""},
            {"order": 0},
            {"unexpected": True},
            {"rules": {"rules_version": "1.0", "rules_sha256": SHA, "extractor_version": "0.1.0"}},
            {"duplicate_group": "group1"},
        ],
    )
    def test_invalid_fields_rejected(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            section(**overrides)

    @pytest.mark.parametrize("date", [None, "2022", "2022-06", "2022-06-30"])
    def test_published_date_partial_or_null(self, date: str | None) -> None:
        citation = section().citation.model_dump(mode="json") | {"published_date": date}
        assert section(citation=citation).citation.published_date == date

    @pytest.mark.parametrize("date", ["June 2022", "2022-13", "22-06", "unknown"])
    def test_bad_published_date_rejected(self, date: str) -> None:
        citation = section().citation.model_dump(mode="json") | {"published_date": date}
        with pytest.raises(ValidationError):
            section(citation=citation)

    def test_links_keep_destinations_out_of_text(self) -> None:
        sec = section(
            links=[
                {
                    "text": "More information",
                    "href": "https://www.example.gov/x",
                    "removed_sentence": True,
                }
            ]
        )
        assert sec.links[0].removed_sentence
        assert "https://" not in sec.text


class TestLocators:
    def test_epub_locator(self) -> None:
        loc = {
            "kind": "epub",
            "file": "ch001.xhtml",
            "heading_text": "Psychotherapy",
            "paragraph_index": 3,
        }
        assert section(locator=loc).locator.kind == "epub"

    def test_pdf_locator(self) -> None:
        loc = {
            "kind": "pdf",
            "page": 1,
            "region_ids": ["a1", "a2"],
            "bboxes": [
                {"x0": 20, "top": 272, "x1": 300, "bottom": 462},
                {"x0": 308, "top": 300, "x1": 592, "bottom": 412},
            ],
        }
        assert section(locator=loc).locator.kind == "pdf"

    @pytest.mark.parametrize(
        "loc",
        [
            {"kind": "html", "css_path": "main"},  # no anchor
            {"kind": "epub", "file": "ch001.xhtml", "heading_text": "X", "paragraph_index": 0},
            {"kind": "epub", "file": "../evil.sh", "heading_text": "X", "paragraph_index": 1},
            {"kind": "pdf", "page": 1, "region_ids": ["a"], "bboxes": []},
            {
                "kind": "pdf",
                "page": 1,
                "region_ids": ["a", "a"],
                "bboxes": [{"x0": 0, "top": 0, "x1": 1, "bottom": 1}] * 2,
            },
            {"kind": "docx", "css_path": "x"},
        ],
    )
    def test_invalid_locators(self, loc: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            section(locator=loc)

    @pytest.mark.parametrize(
        "box",
        [{"x0": 10, "top": 0, "x1": 10, "bottom": 5}, {"x0": 0, "top": 9, "x1": 5, "bottom": 3}],
    )
    def test_bbox_needs_positive_area(self, box: dict[str, float]) -> None:
        with pytest.raises(ValidationError, match="positive"):
            BBox.model_validate(box)


# ---------------- reviews and derived state ----------------


class TestReviewState:
    def test_no_reviews_keeps_extraction_state(self) -> None:
        assert derive_state(section(), []) is SectionState.EXTRACTED
        assert derive_state(quarantined(), []) is SectionState.QUARANTINED
        assert not is_indexable(section(), [])

    def test_standard_approval_of_extracted(self) -> None:
        sec = section()
        assert derive_state(sec, [review(sec)]) is SectionState.INDEX_APPROVED
        assert is_indexable(sec, [review(sec)])

    def test_rejection(self) -> None:
        sec = section()
        assert derive_state(sec, [review(sec, decision="reject")]) is SectionState.REJECTED

    def test_quarantined_needs_sensitive_review(self) -> None:
        sec = quarantined()
        standard = review(sec)
        with pytest.raises(ReviewError, match="sensitive"):
            check_review(sec, standard)
        assert derive_state(sec, [standard]) is SectionState.QUARANTINED  # ignored, not approved
        sensitive = review(sec, review_type="sensitive", reasons=["self-harm"])
        assert derive_state(sec, [sensitive]) is SectionState.INDEX_APPROVED

    def test_changed_fingerprint_voids_approval(self) -> None:
        old = section()
        approval = review(old)
        new = section(text=TEXT + " Edited.")
        with pytest.raises(ReviewError, match="fingerprint changed"):
            check_review(new, approval)
        assert derive_state(new, [approval]) is SectionState.EXTRACTED

    def test_latest_valid_review_wins(self) -> None:
        sec = section()
        first = review(sec, reviewed_at=T0)
        later = review(sec, decision="reject", reviewed_at=T0 + timedelta(hours=1))
        assert derive_state(sec, [later, first]) is SectionState.REJECTED

    def test_review_for_other_section_ignored(self) -> None:
        sec = section()
        other = review(sec, section_id="example-source#other")
        assert derive_state(sec, [other]) is SectionState.EXTRACTED

    def test_decision_is_not_a_state(self) -> None:
        sec = section()
        with pytest.raises(ValidationError):
            review(sec, decision="index_approved")
        assert {d.value for d in ReviewDecision}.isdisjoint({s.value for s in SectionState})

    @pytest.mark.parametrize(
        "overrides",
        [
            {"note": "ok"},
            {"note": "          "},
            {"reviewed_at": datetime(2026, 11, 26, 9, 0)},  # naive timestamp
            {"text_sha256": "short"},
            {"review_type": "auto"},
            {"extra": 1},
        ],
    )
    def test_invalid_review_records(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            review(section(), **overrides)

    def test_review_types(self) -> None:
        assert {t.value for t in ReviewType} == {"standard", "sensitive"}


# ---------------- requirement 4: approvals bound to text, source and rules ----------------


class TestApprovalInvalidation:
    def test_quarantined_still_requires_sensitive_review(self) -> None:
        sec = quarantined()
        assert derive_state(sec, [review(sec)]) is SectionState.QUARANTINED
        sensitive = review(sec, review_type="sensitive", reasons=["self-harm"])
        assert derive_state(sec, [sensitive]) is SectionState.INDEX_APPROVED

    def test_source_hash_change_voids_approval(self) -> None:
        old = section()
        approval = review(old)
        new = section(source_sha256="c" * 64)  # same text, re-downloaded/changed source
        assert new.text_sha256 == old.text_sha256
        with pytest.raises(ReviewError, match="source document changed"):
            check_review(new, approval)
        assert derive_state(new, [approval]) is SectionState.EXTRACTED

    def test_rules_hash_change_voids_approval(self) -> None:
        old = section()
        approval = review(old)
        new = section(
            rules={"rules_version": "1.0.1", "rules_sha256": "d" * 64, "extractor_version": "0.1.0"}
        )
        assert new.text_sha256 == old.text_sha256
        with pytest.raises(ReviewError, match="extraction rules changed"):
            check_review(new, approval)
        assert derive_state(new, [approval]) is SectionState.EXTRACTED

    def test_quarantined_source_change_returns_to_quarantine(self) -> None:
        old = quarantined()
        approval = review(old, review_type="sensitive", reasons=["self-harm"])
        assert derive_state(old, [approval]) is SectionState.INDEX_APPROVED
        new = quarantined(source_sha256="c" * 64)
        assert derive_state(new, [approval]) is SectionState.QUARANTINED

    def test_review_records_require_both_hashes(self) -> None:
        sec = section()
        for field in ("source_sha256", "rules_sha256"):
            data = review(sec).model_dump()
            del data[field]
            with pytest.raises(ValidationError, match=field):
                SectionReview.model_validate(data)


# ---------------- extractor-version binding ----------------


def rebuilt(sec: ExtractedSection, extractor_version: str) -> ExtractedSection:
    """The same section as produced by a different extractor release (same text and hashes)."""
    rules = sec.rules.model_copy(update={"extractor_version": extractor_version})
    return sec.model_copy(update={"rules": rules})


class TestExtractorVersionBinding:
    def test_matching_version_approves(self) -> None:
        sec = section()
        approval = review(sec)
        assert approval.extractor_version == sec.rules.extractor_version == "0.1.0"
        check_review(sec, approval)
        assert is_indexable(sec, [approval])

    def test_missing_version_is_invalid_record(self) -> None:
        data = review(section()).model_dump()
        del data["extractor_version"]
        with pytest.raises(ValidationError, match="extractor_version"):
            SectionReview.model_validate(data)

    @pytest.mark.parametrize("bad", ["", "1.0", "v1.0.0", "1.0.0-beta", "latest"])
    def test_malformed_version_is_invalid_record(self, bad: str) -> None:
        with pytest.raises(ValidationError, match="extractor_version"):
            review(section(), extractor_version=bad)

    @pytest.mark.parametrize("other", ["0.1.1", "0.2.0", "1.0.0", "0.0.9"])
    def test_mismatched_version_invalidates(self, other: str) -> None:
        sec = section()
        stale = review(sec, extractor_version=other)
        with pytest.raises(ReviewError, match="extractor changed"):
            check_review(sec, stale)
        assert derive_state(sec, [stale]) is SectionState.EXTRACTED
        assert not is_indexable(sec, [stale])

    def test_version_change_voids_earlier_approval(self) -> None:
        old = section()
        approval = review(old)
        assert is_indexable(old, [approval])
        new = rebuilt(old, "0.2.0")
        assert new.text_sha256 == old.text_sha256  # identical text, new extractor
        assert derive_state(new, [approval]) is SectionState.EXTRACTED
        assert is_indexable(new, [review(new)])  # a fresh review for the new version clears

    def test_version_change_returns_quarantined_to_quarantine(self) -> None:
        old = quarantined()
        approval = review(old, review_type="sensitive", reasons=["self-harm"])
        assert is_indexable(old, [approval])
        assert derive_state(rebuilt(old, "0.2.0"), [approval]) is SectionState.QUARANTINED

    @pytest.mark.parametrize(
        "stale",
        [
            {"text_sha256": "f" * 64},
            {"source_sha256": "f" * 64},
            {"rules_sha256": "f" * 64},
            {"section_id": "example-source#other"},
        ],
    )
    def test_matching_version_does_not_rescue_other_stale_binding(
        self, stale: dict[str, Any]
    ) -> None:
        sec = section()
        record = review(sec, **stale)
        assert record.extractor_version == sec.rules.extractor_version
        assert derive_state(sec, [record]) is SectionState.EXTRACTED

    def test_matching_version_does_not_rescue_bad_quarantine_review(self) -> None:
        sec = quarantined()
        for record in (
            review(sec, reasons=["self-harm"]),  # standard type
            review(sec, review_type="sensitive"),  # missing reasons
        ):
            assert record.extractor_version == sec.rules.extractor_version
            assert derive_state(sec, [record]) is SectionState.QUARANTINED

    def test_tie_break_unaffected(self) -> None:
        sec = section()
        approve, reject = review(sec), review(sec, decision="reject")
        assert derive_state(sec, [approve, reject]) is SectionState.REJECTED
        assert derive_state(sec, [reject, approve]) is SectionState.REJECTED

    def test_stale_version_rejection_does_not_block_current_approval(self) -> None:
        sec = section()
        old_reject = review(sec, decision="reject", extractor_version="0.0.9")
        current = review(sec, reviewed_at=T0 - timedelta(hours=1))
        assert derive_state(sec, [old_reject, current]) is SectionState.INDEX_APPROVED


# ---------------- review hardening: reasons and tie-break ----------------


def flagged(**overrides: Any) -> ExtractedSection:
    return section(
        state="quarantined",
        flags={"review_note": True, "sensitive_terms": ["self-harm", "overdose"]},
        **overrides,
    )


class TestQuarantineReasons:
    def test_required_reasons(self) -> None:
        assert required_reasons(flagged()) == {"review_note", "self-harm", "overdose"}
        assert required_reasons(section()) == frozenset()

    def test_exact_reasons_approve_in_any_order(self) -> None:
        sec = flagged()
        ok = review(sec, review_type="sensitive", reasons=["overdose", "review_note", "self-harm"])
        assert derive_state(sec, [ok]) is SectionState.INDEX_APPROVED

    @pytest.mark.parametrize(
        "reasons",
        [
            [],  # missing
            ["self-harm", "overdose"],  # incomplete: review-note flag not covered
            ["review_note", "self-harm"],  # incomplete: one term not covered
            ["review_note", "self-harm", "overdose", "suicide"],  # stale / unexpected extra
            ["review_note", "self-harm", "overdoses"],  # mismatched spelling
            ["review_note", "self-harm", "overdose", "overdose"],  # duplicated entry
        ],
    )
    def test_bad_reasons_block_approval(self, reasons: list[str]) -> None:
        sec = flagged()
        bad = review(sec, review_type="sensitive", reasons=reasons)
        with pytest.raises(ReviewError, match="reasons"):
            check_review(sec, bad)
        assert derive_state(sec, [bad]) is SectionState.QUARANTINED
        assert not is_indexable(sec, [bad])

    def test_standard_review_with_correct_reasons_still_rejected(self) -> None:
        sec = flagged()
        std = review(sec, reasons=["review_note", "self-harm", "overdose"])
        with pytest.raises(ReviewError, match="sensitive"):
            check_review(sec, std)
        assert derive_state(sec, [std]) is SectionState.QUARANTINED

    def test_reasons_do_not_override_stale_bindings(self) -> None:
        sec = flagged()
        reasons = ["review_note", "self-harm", "overdose"]
        for field in ("text_sha256", "source_sha256", "rules_sha256"):
            stale = review(sec, review_type="sensitive", reasons=reasons, **{field: "f" * 64})
            assert derive_state(sec, [stale]) is SectionState.QUARANTINED, field

    def test_new_flag_voids_older_sensitive_approval(self) -> None:
        old = quarantined()  # flags: self-harm
        approval = review(old, review_type="sensitive", reasons=["self-harm"])
        assert derive_state(flagged(), [approval]) is SectionState.QUARANTINED


class TestTieBreak:
    @pytest.mark.parametrize("make", [section, flagged])
    def test_reject_wins_on_identical_timestamp(self, make: Any) -> None:
        sec = make()
        kind: dict[str, Any] = (
            {"review_type": "sensitive", "reasons": sorted(required_reasons(sec))}
            if sec.state is SectionState.QUARANTINED
            else {}
        )
        approve = review(sec, reviewed_at=T0, **kind)
        reject = review(sec, decision="reject", reviewed_at=T0, **kind)
        assert derive_state(sec, [approve, reject]) is SectionState.REJECTED
        assert derive_state(sec, [reject, approve]) is SectionState.REJECTED

    def test_later_approval_still_overrides_earlier_rejection(self) -> None:
        sec = section()
        reject = review(sec, decision="reject", reviewed_at=T0)
        approve = review(sec, reviewed_at=T0 + timedelta(seconds=1))
        assert derive_state(sec, [approve, reject]) is SectionState.INDEX_APPROVED


# ---------------- duplicate-group contract ----------------

CANON = "nccih-meditation#safety"
DUPE = "nccih-eight#point-8"


def grouped(
    section_id: str, *, flagged: bool = False, group: str = "dup-safety"
) -> ExtractedSection:
    source = section_id.split("#")[0]
    extra: dict[str, Any] = (
        {"state": "quarantined", "flags": {"review_note": True}} if flagged else {}
    )
    return section(section_id=section_id, source_id=source, duplicate_group=group, **extra)


def group(**overrides: Any) -> DuplicateGroup:
    cit = section().citation.model_dump(mode="json")
    data: dict[str, Any] = {
        "id": "dup-safety",
        "members": [CANON, DUPE],
        "canonical": CANON,
        "citations": {CANON: cit, DUPE: cit},
        "similarity": 0.8,
        "method": "shingle5-containment>=0.6",
        "canonical_rule": "own-rights-notice > dated > longer",
    }
    data.update(overrides)
    return DuplicateGroup.model_validate(data)


def sensitive_ok(sec: ExtractedSection) -> SectionReview:
    return review(sec, review_type="sensitive", reasons=["review_note"])


class TestDuplicateGroupModel:
    def test_valid_group(self) -> None:
        assert group().canonical == CANON

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"members": [CANON]}, "at least 2"),
            ({"members": [CANON, CANON]}, "duplicate member"),
            ({"members": [CANON, "nccih-meditation#other"]}, "two sources"),
            ({"canonical": "x#y"}, "canonical"),
            ({"members": [CANON, "not-a-section-id"]}, "section id"),
            ({"id": "group-1"}, "id"),
            ({"similarity": 1.5}, "similarity"),
        ],
    )
    def test_invalid_groups(self, overrides: dict[str, Any], match: str) -> None:
        if "members" in overrides:
            cit = section().citation.model_dump(mode="json")
            overrides.setdefault("citations", {m: cit for m in overrides["members"]})
        with pytest.raises(ValidationError, match=match):
            group(**overrides)

    def test_citations_preserved_for_every_member(self) -> None:
        cit = section().citation.model_dump(mode="json")
        with pytest.raises(ValidationError, match="citations must be preserved"):
            group(citations={CANON: cit})
        with pytest.raises(ValidationError, match="citations must be preserved"):
            group(citations={CANON: cit, DUPE: cit, "other#x": cit})


class TestGroupIndexability:
    def test_all_members_approved_is_indexable(self) -> None:
        a, b = grouped(CANON), grouped(DUPE)
        reviews = [review(a), review(b)]
        assert is_group_indexable(group(), {CANON: a, DUPE: b}, reviews)

    def test_unreviewed_member_blocks_group(self) -> None:
        a, b = grouped(CANON), grouped(DUPE)
        assert not is_group_indexable(group(), {CANON: a, DUPE: b}, [review(a)])

    def test_quarantined_member_blocks_group_even_if_canonical_approved(self) -> None:
        a, b = grouped(CANON), grouped(DUPE, flagged=True)
        reviews = [review(a), review(b)]  # standard review can't approve the quarantined dupe
        assert not is_group_indexable(group(), {CANON: a, DUPE: b}, reviews)
        assert is_group_indexable(group(), {CANON: a, DUPE: b}, [review(a), sensitive_ok(b)])

    def test_quarantined_canonical_blocks_group(self) -> None:
        a, b = grouped(CANON, flagged=True), grouped(DUPE)
        assert not is_group_indexable(group(), {CANON: a, DUPE: b}, [review(b)])

    def test_rejected_member_blocks_group(self) -> None:
        a, b = grouped(CANON), grouped(DUPE)
        reviews = [review(a), review(b, decision="reject")]
        assert not is_group_indexable(group(), {CANON: a, DUPE: b}, reviews)

    def test_missing_member_blocks_group(self) -> None:
        a = grouped(CANON)
        assert not is_group_indexable(group(), {CANON: a}, [review(a)])

    def test_member_not_marked_in_group_is_an_error(self) -> None:
        a, b = grouped(CANON), grouped(DUPE, group="dup-other")
        with pytest.raises(DuplicateGroupError, match="not marked as a member"):
            is_group_indexable(group(), {CANON: a, DUPE: b}, [review(a), review(b)])

    def test_stale_approval_of_member_blocks_group(self) -> None:
        a, b = grouped(CANON), grouped(DUPE)
        reviews = [review(a), review(b)]
        b_changed = section(
            section_id=DUPE,
            source_id="nccih-eight",
            duplicate_group="dup-safety",
            source_sha256="e" * 64,
        )
        assert not is_group_indexable(group(), {CANON: a, DUPE: b_changed}, reviews)

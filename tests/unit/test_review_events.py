"""Review and reveal event contracts (synthetic sections and reviewers; no real records)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mitra.ingestion.audit_log import append_record, init_log, read_log
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.review_events import (
    Event,
    EventError,
    RevealEvent,
    ReviewEvent,
    derive_review_state,
    events_from_log,
    from_record,
    is_indexable_from_events,
    quotes_section,
    to_payload,
    validate_new_event,
)
from mitra.ingestion.reviewers import ReviewerRegistry, SensitiveCriterion
from mitra.ingestion.rule_authorship import AuthorshipStatus

T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
TEXT = (
    "Placeholder passage one describes a calm breathing exercise in several plain steps "
    "and then a short closing remark about rest."
)
SHA = "a" * 64
ALL = [c.value for c in SensitiveCriterion]


def section(**over: Any) -> ExtractedSection:
    text = over.pop("text", TEXT)
    data: dict[str, Any] = {
        "section_id": "example-source#intro",
        "source_id": "example-source",
        "source_sha256": SHA,
        "licence_type": "public_domain_us_gov",
        "title": "Intro",
        "text": text,
        "order": 1,
        "locator": {
            "kind": "html",
            "heading_id": "p1",
            "heading_text": "Intro",
            "css_path": "main",
        },
        "citation": {
            "publisher": "Example Agency",
            "title": "Example",
            "url": "https://www.example.gov/page",
            "final_url": "https://www.example.gov/page",
            "attribution": "Source: Example Agency.",
        },
        "rules": {"rules_version": "1.0.0", "rules_sha256": "b" * 64, "extractor_version": "1.0.0"},
        "text_sha256": compute_text_fingerprint(text),
        "state": "extracted",
    }
    data.update(over)
    return ExtractedSection.model_validate(data)


def quarantined() -> ExtractedSection:
    return section(
        state="quarantined", flags={"review_note": True, "sensitive_terms": ["self-harm"]}
    )


REASONS = ["review_note", "self-harm"]
QUOTING_NOTE = (
    "Fine. Placeholder passage one describes a calm breathing exercise in several plain steps."
)


def registry() -> ReviewerRegistry:
    std = {"role": "standard", "granted_on": "2026-12-01"}
    sens = {"role": "sensitive", "granted_on": "2026-12-01", "attestations": ALL}
    return ReviewerRegistry.model_validate(
        {
            "schema_version": 1,
            "reviewers": [
                {"reviewer_id": "rev-10", "grants": [std]},
                {"reviewer_id": "rev-20", "grants": [sens]},
                {"reviewer_id": "rev-21", "grants": [sens]},
                {"reviewer_id": "rev-22", "grants": [sens]},
                {
                    "reviewer_id": "rev-30",
                    "grants": [{**sens, "revoked_on": "2026-12-03"}],
                },
            ],
        }
    )


REG = registry()
# Synthetic established authorship for the quarantined test section (authors are not reviewers).
AUTH = AuthorshipStatus(
    source_id="example-source",
    rules_sha256="b" * 64,
    established=True,
    authors=frozenset({"rev-01", "ai-01"}),
    reason="",
)
_n = 0


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def bind(sec: ExtractedSection, reviewer: str) -> dict[str, Any]:
    return {
        "section_id": sec.section_id,
        "text_sha256": sec.text_sha256,
        "source_sha256": sec.source_sha256,
        "rules_sha256": sec.rules.rules_sha256,
        "extractor_version": sec.rules.extractor_version,
        "reviewer_id": reviewer,
    }


def rv(sec: ExtractedSection, reviewer: str, minute: int = 0, **over: Any) -> ReviewEvent:
    global _n
    _n += 1
    data: dict[str, Any] = {
        **bind(sec, reviewer),
        "decision": "approve",
        "review_type": "standard",
        "note": f"Independent assessment number {_n}: suitable for wellness education.",
        "reviewed_at": at(minute),
    }
    data.update(over)
    return ReviewEvent.model_validate(data)


def srv(sec: ExtractedSection, reviewer: str, minute: int = 0, **over: Any) -> ReviewEvent:
    over.setdefault("reasons", REASONS)
    return rv(sec, reviewer, minute, review_type="sensitive", **over)


def reveal(sec: ExtractedSection, reviewer: str, minute: int = 0, **over: Any) -> RevealEvent:
    return RevealEvent.model_validate({**bind(sec, reviewer), "revealed_at": at(minute), **over})


def state(sec: ExtractedSection, events: list[Event]) -> SectionState:
    return derive_review_state(sec, events, REG, authorship=AUTH).state


def refused(sec: ExtractedSection, event: Event, history: list[Event], code: str) -> None:
    with pytest.raises(EventError) as info:
        validate_new_event(sec, event, history, REG, authorship=AUTH)
    assert info.value.code == code, str(info.value)


# ---------------- schemas ----------------


class TestSchemas:
    def test_valid_review_and_reveal(self) -> None:
        sec = quarantined()
        assert srv(sec, "rev-20").reasons == tuple(REASONS)
        assert reveal(sec, "rev-20").event_type == "reveal"

    @pytest.mark.parametrize(
        "over",
        [
            {"reviewer_id": "alice"},
            {"reviewer_id": None},
            {"extractor_version": "1.0"},
            {"text_sha256": "short"},
            {"decision": "index_approved"},
            {"review_type": "auto"},
            {"note": "too short"},
            {"note": "x" * 2001},
            {"reviewed_at": datetime(2026, 12, 2, 9, 0)},
            {"reviewed_at": datetime(2026, 12, 2, 9, 0, tzinfo=timezone(timedelta(hours=2)))},
            {"reasons": ["self-harm"]},  # standard review carrying reasons
            {"decision": "reject", "justification": "Some justification text."},
            {"justification": "short"},
            {"extra": 1},
        ],
    )
    def test_invalid_review_events(self, over: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            rv(section(), "rev-10", **over)

    def test_duplicate_reasons_rejected(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            srv(quarantined(), "rev-20", reasons=["self-harm", "self-harm"])

    @pytest.mark.parametrize(
        "over",
        [{"reviewer_id": "x"}, {"revealed_at": datetime(2026, 12, 2)}, {"note": "no notes here"}],
    )
    def test_invalid_reveal_events(self, over: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            reveal(quarantined(), "rev-20", **over)

    def test_frozen(self) -> None:
        event = rv(section(), "rev-10")
        with pytest.raises(ValidationError):
            event.note = "changed note text here"  # type: ignore[misc]


# ---------------- audit-log round trip ----------------


class TestPayloadRoundTrip:
    def test_round_trip_through_audit_log(self, tmp_path: Path) -> None:
        sec = quarantined()
        events: list[Event] = [
            reveal(sec, "rev-20", 1),
            srv(sec, "rev-20", 2),
            rv(section(), "rev-10", 3, decision="reject"),
        ]
        path = tmp_path / "reviews.jsonl"
        init_log(path)
        for event in events:
            record_type, payload, when = to_payload(event)
            append_record(path, record_type, payload, recorded_at=when)
        assert [from_record(r) for r in read_log(path)] == events

    def test_payload_has_no_section_text(self) -> None:
        sec = section()
        _, payload, _ = to_payload(rv(sec, "rev-10"))
        assert TEXT not in repr(payload)
        _, payload, _ = to_payload(reveal(quarantined(), "rev-20"))
        assert "note" not in payload

    def test_unknown_record_type(self, tmp_path: Path) -> None:
        path = tmp_path / "x.jsonl"
        init_log(path)
        append_record(path, "other_event", {}, recorded_at=T0)
        with pytest.raises(EventError, match="unknown_record_type"):
            from_record(read_log(path)[0])

    def test_invalid_payload(self, tmp_path: Path) -> None:
        path = tmp_path / "x.jsonl"
        init_log(path)
        append_record(path, "section_review", {"reviewer_id": "rev-10"}, recorded_at=T0)
        with pytest.raises(EventError, match="invalid_event"):
            from_record(read_log(path)[0])


# ---------------- leakage safeguard ----------------


class TestQuotation:
    def test_eight_consecutive_words_detected(self) -> None:
        assert quotes_section(
            "I checked: describes a calm breathing exercise in several plain steps.", TEXT
        )

    def test_seven_words_allowed(self) -> None:
        assert not quotes_section("Note: describes a calm breathing exercise in several.", TEXT)

    def test_case_and_punctuation_insensitive(self) -> None:
        assert quotes_section("DESCRIBES, a calm; breathing exercise in SEVERAL plain steps", TEXT)

    def test_short_section_never_matches(self) -> None:
        assert not quotes_section("one two three", "one two three")

    def test_note_quoting_refused(self) -> None:
        sec = section()
        note = QUOTING_NOTE
        refused(sec, rv(sec, "rev-10", note=note), [], "quotes_section")

    def test_justification_quoting_refused(self) -> None:
        sec = section()
        history: list[Event] = [rv(sec, "rev-10", 0, decision="reject")]
        just = "Because describes a calm breathing exercise in several plain steps is fine."
        bad = rv(sec, "rev-20", 1, justification=just)
        # rev-20 is sensitive (inherits standard) and is not the rejector
        refused(sec, bad, history, "quotes_section")


# ---------------- standard sections ----------------


class TestStandard:
    def test_no_events_pending(self) -> None:
        status = derive_review_state(section(), [], REG, authorship=AUTH)
        assert (status.state, status.label, status.indexable) == (
            SectionState.EXTRACTED,
            "pending review",
            False,
        )

    def test_one_standard_approval_approves(self) -> None:
        sec = section()
        event = rv(sec, "rev-10")
        validate_new_event(sec, event, [], REG, authorship=AUTH)
        assert is_indexable_from_events(sec, [event], REG, authorship=AUTH)

    def test_sensitive_reviewer_may_do_standard_review(self) -> None:
        sec = section()
        assert state(sec, [rv(sec, "rev-20")]) is SectionState.INDEX_APPROVED

    def test_sensitive_review_on_extracted_refused(self) -> None:
        sec = section()
        refused(sec, srv(sec, "rev-20", reasons=[]), [], "sensitive_on_extracted")

    def test_reject_then_revoke(self) -> None:
        sec = section()
        events: list[Event] = [rv(sec, "rev-10", 0), rv(sec, "rev-20", 1, decision="reject")]
        assert state(sec, events) is SectionState.REJECTED

    def test_already_approved_refused(self) -> None:
        sec = section()
        history: list[Event] = [rv(sec, "rev-10", 0)]
        refused(sec, rv(sec, "rev-20", 1), history, "already_approved")

    def test_reveal_on_extracted_refused(self) -> None:
        refused(section(), reveal(section(), "rev-20"), [], "reveal_not_needed")


# ---------------- bindings and authorisation ----------------


class TestBindingsAndAuth:
    @pytest.mark.parametrize(
        "over",
        [
            {"text_sha256": "f" * 64},
            {"source_sha256": "f" * 64},
            {"rules_sha256": "f" * 64},
            {"extractor_version": "1.0.1"},
        ],
    )
    def test_stale_binding(self, over: dict[str, Any]) -> None:
        sec = section()
        event = rv(sec, "rev-10", **over)
        refused(sec, event, [], "stale_binding")
        assert state(sec, [event]) is SectionState.EXTRACTED
        assert derive_review_state(sec, [event], REG, authorship=AUTH).ignored == 1

    def test_stale_reveal_does_not_count(self) -> None:
        sec = quarantined()
        events: list[Event] = [
            reveal(sec, "rev-20", 0, text_sha256="f" * 64),
            srv(sec, "rev-20", 1),
            reveal(sec, "rev-21", 2),
            srv(sec, "rev-21", 3),
        ]
        assert derive_review_state(sec, events, REG, authorship=AUTH).approvals == ("rev-21",)

    def test_wrong_section(self) -> None:
        sec = section()
        refused(sec, rv(sec, "rev-10", section_id="example-source#other"), [], "wrong_section")

    def test_unknown_reviewer(self) -> None:
        sec = section()
        refused(sec, rv(sec, "rev-99"), [], "unauthorised")
        assert state(sec, [rv(sec, "rev-99")]) is SectionState.EXTRACTED

    def test_standard_reviewer_cannot_review_quarantined(self) -> None:
        sec = quarantined()
        refused(sec, srv(sec, "rev-10"), [], "unauthorised")
        refused(sec, reveal(sec, "rev-10"), [], "unauthorised")

    def test_role_checked_on_event_date(self) -> None:
        sec = quarantined()
        refused(sec, reveal(sec, "rev-30", 60 * 24), [], "unauthorised")  # 2026-12-03: revoked
        validate_new_event(
            sec, reveal(sec, "rev-30", 0), [], REG, authorship=AUTH
        )  # 2026-12-02: active

    def test_before_grant(self) -> None:
        sec = section()
        early = rv(sec, "rev-10", reviewed_at=datetime(2026, 11, 30, 23, 59, tzinfo=UTC))
        refused(sec, early, [], "unauthorised")

    def test_out_of_order_timestamp(self) -> None:
        sec = section()
        refused(
            sec, rv(sec, "rev-10", 0), [rv(sec, "rev-20", 5, decision="reject")], "out_of_order"
        )


# ---------------- quarantined sections ----------------


class TestQuarantined:
    def two_approvals(self, sec: ExtractedSection) -> list[Event]:
        return [
            reveal(sec, "rev-20", 0),
            srv(sec, "rev-20", 1),
            reveal(sec, "rev-21", 2),
            srv(sec, "rev-21", 3),
        ]

    def test_two_independent_non_author_approvals_approve(self) -> None:
        sec = quarantined()
        history: list[Event] = []
        for event in self.two_approvals(sec):
            validate_new_event(sec, event, history, REG, authorship=AUTH)
            history.append(event)
        status = derive_review_state(sec, history, REG, authorship=AUTH)
        assert status.approvals == ("rev-20", "rev-21")
        assert status.approvals_complete
        assert status.independence_established
        assert status.indexable

    def test_same_approvals_blocked_without_authorship(self) -> None:
        sec = quarantined()
        status = derive_review_state(sec, self.two_approvals(sec), REG)
        assert status.state is SectionState.QUARANTINED
        assert status.approvals == ()  # reveals and approvals ignored without authorship
        assert not status.indexable

    def test_one_approval_awaits_second(self) -> None:
        sec = quarantined()
        status = derive_review_state(sec, self.two_approvals(sec)[:2], REG, authorship=AUTH)
        assert (status.state, status.label, status.indexable) == (
            SectionState.QUARANTINED,
            "awaiting second reviewer",
            False,
        )

    def test_unavailable_second_reviewer_stays_quarantined(self) -> None:
        sec = quarantined()
        events = self.two_approvals(sec)[:2]
        assert not is_indexable_from_events(
            sec, events, REG, authorship=AUTH
        )  # no timeout, no override

    def test_same_reviewer_twice(self) -> None:
        sec = quarantined()
        history: list[Event] = [reveal(sec, "rev-20", 0), srv(sec, "rev-20", 1)]
        second = srv(sec, "rev-20", 2)
        refused(sec, second, history, "same_reviewer")
        assert state(sec, [*history, second]) is SectionState.QUARANTINED

    def test_copied_note(self) -> None:
        sec = quarantined()
        first = srv(sec, "rev-20", 1, note="Safe: general coping guidance, no method detail.")
        history: list[Event] = [reveal(sec, "rev-20", 0), first, reveal(sec, "rev-21", 2)]
        copy = srv(sec, "rev-21", 3, note="safe:  General coping guidance, no method detail")
        refused(sec, copy, history, "copied_note")
        assert state(sec, [*history, copy]) is SectionState.QUARANTINED

    def test_approval_without_reveal(self) -> None:
        sec = quarantined()
        refused(sec, srv(sec, "rev-20"), [], "reveal_required")
        assert state(sec, [srv(sec, "rev-20", 0)]) is SectionState.QUARANTINED

    def test_reveal_after_approval_does_not_count(self) -> None:
        sec = quarantined()
        events: list[Event] = [srv(sec, "rev-20", 0), reveal(sec, "rev-20", 1)]
        assert derive_review_state(sec, events, REG, authorship=AUTH).approvals == ()

    def test_reveal_by_other_reviewer_does_not_count(self) -> None:
        sec = quarantined()
        refused(sec, srv(sec, "rev-21", 1), [reveal(sec, "rev-20", 0)], "reveal_required")

    @pytest.mark.parametrize("decision", ["approve", "reject"])
    def test_standard_review_of_quarantined_refused(self, decision: str) -> None:
        sec = quarantined()
        refused(
            sec,
            rv(sec, "rev-20", decision=decision),
            [reveal(sec, "rev-20")],
            "standard_on_quarantined",
        )

    @pytest.mark.parametrize(
        "reasons", [[], ["self-harm"], [*REASONS, "suicide"], ["review_note", "self harm"]]
    )
    def test_inexact_reasons(self, reasons: list[str]) -> None:
        sec = quarantined()
        with pytest.raises(EventError):
            validate_new_event(
                sec, srv(sec, "rev-20", 1, reasons=reasons), [reveal(sec, "rev-20")], REG
            )

    def test_sensitive_reject_blocks(self) -> None:
        sec = quarantined()
        events = [*self.two_approvals(sec)[:2], srv(sec, "rev-21", 5, decision="reject")]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert (status.state, status.rejected_by) == (SectionState.REJECTED, ("rev-21",))

    def test_reject_after_full_approval_revokes(self) -> None:
        sec = quarantined()
        events = [*self.two_approvals(sec), srv(sec, "rev-22", 9, decision="reject")]
        assert state(sec, events) is SectionState.REJECTED


# ---------------- reversal ----------------


class TestReversal:
    def rejected(self, sec: ExtractedSection) -> list[Event]:
        return [srv(sec, "rev-20", 0, decision="reject")]

    def test_quarantined_reversal_needs_two_fresh_approvals(self) -> None:
        sec = quarantined()
        just = {"justification": "Re-examined after the reviewer guidance update."}
        history = self.rejected(sec)
        for event in [
            reveal(sec, "rev-21", 1),
            srv(sec, "rev-21", 2, **just),
            reveal(sec, "rev-22", 3),
            srv(sec, "rev-22", 4, **just),
        ]:
            validate_new_event(sec, event, history, REG, authorship=AUTH)
            history.append(event)
            if event.reviewer_id == "rev-21" and isinstance(event, ReviewEvent):
                status = derive_review_state(sec, history, REG, authorship=AUTH)
                assert status.state is SectionState.REJECTED  # one is not enough
                assert status.label == "rejected; reversal awaiting second reviewer"
                assert status.reversing
        status = derive_review_state(sec, history, REG, authorship=AUTH)
        assert status.approvals_complete  # reversal completed by the second approval
        assert status.approvals == ("rev-21", "rev-22")
        assert status.indexable  # non-author reversal approvals with established authorship

    def test_reversal_without_justification(self) -> None:
        sec = quarantined()
        history = [*self.rejected(sec), reveal(sec, "rev-21", 1)]
        refused(sec, srv(sec, "rev-21", 2), history, "justification_required")

    def test_rejector_cannot_reverse(self) -> None:
        sec = quarantined()
        history = [*self.rejected(sec), reveal(sec, "rev-20", 1)]
        bad = srv(sec, "rev-20", 2, justification="I changed my mind after re-reading it.")
        refused(sec, bad, history, "rejector_cannot_reverse")

    def test_old_approvals_and_reveals_do_not_revive(self) -> None:
        sec = quarantined()
        just = {"justification": "Re-examined after the reviewer guidance update."}
        events: list[Event] = [
            reveal(sec, "rev-21", 0),
            srv(sec, "rev-21", 1),  # before the rejection
            srv(sec, "rev-20", 2, decision="reject"),
            srv(sec, "rev-22", 4, **just),  # no fresh reveal by rev-22
        ]
        assert state(sec, events) is SectionState.REJECTED

    def test_justification_outside_reversal_refused(self) -> None:
        sec = section()
        refused(
            sec,
            rv(sec, "rev-10", justification="Not reversing anything here."),
            [],
            "invalid_justification",
        )

    def test_standard_reversal(self) -> None:
        sec = section()
        history: list[Event] = [rv(sec, "rev-10", 0, decision="reject")]
        rev = rv(sec, "rev-20", 1, justification="Rule basis re-checked; passage is general.")
        validate_new_event(sec, rev, history, REG, authorship=AUTH)
        assert state(sec, [*history, rev]) is SectionState.INDEX_APPROVED


# ---------------- tie-break ----------------


class TestTieBreak:
    def test_standard_tie(self) -> None:
        sec = section()
        a, r = rv(sec, "rev-10", 0), rv(sec, "rev-20", 0, decision="reject")
        assert state(sec, [a, r]) is SectionState.REJECTED
        assert state(sec, [r, a]) is SectionState.REJECTED

    def test_quarantined_tie(self) -> None:
        sec = quarantined()
        base: list[Event] = [
            reveal(sec, "rev-20", 0),
            srv(sec, "rev-20", 1),
            reveal(sec, "rev-21", 1),
        ]
        a, r = srv(sec, "rev-21", 2), srv(sec, "rev-22", 2, decision="reject")
        assert state(sec, [*base, a, r]) is SectionState.REJECTED
        assert state(sec, [*base, r, a]) is SectionState.REJECTED


def test_event_errors_carry_no_text_or_notes() -> None:
    sec = section()
    note = (
        "Fine. Placeholder passage one describes a calm breathing exercise in several plain steps."
    )
    with pytest.raises(EventError) as info:
        validate_new_event(sec, rv(sec, "rev-10", note=note), [], REG, authorship=AUTH)
    assert "breathing" not in str(info.value)
    assert "Placeholder" not in str(info.value)


def test_date_of_role_check_is_utc_date() -> None:
    sec = section()
    late = rv(sec, "rev-10", reviewed_at=datetime(2026, 12, 1, 0, 0, tzinfo=UTC))
    validate_new_event(sec, late, [], REG, authorship=AUTH)
    assert date(2026, 12, 1) == late.reviewed_at.date()


# ---------------- Step 3 verification: transitions, ordering, gates, agreement ----------------

JUST = "Re-examined after the reviewer guidance update."


def agree(sec: ExtractedSection, attempts: list[Event]) -> list[Event]:
    """Write-time and read-time agree: accepted events count, refused ones change nothing."""
    history: list[Event] = []
    for event in attempts:
        before = derive_review_state(sec, history, REG, authorship=AUTH)
        try:
            validate_new_event(sec, event, history, REG, authorship=AUTH)
        except EventError:
            after = derive_review_state(sec, [*history, event], REG, authorship=AUTH)
            assert (after.state, after.approvals, after.rejected_by) == (
                before.state,
                before.approvals,
                before.rejected_by,
            ), event
            assert after.ignored == before.ignored + 1
            continue
        history.append(event)
        assert derive_review_state(sec, history, REG, authorship=AUTH).ignored == 0
    return history


class TestRejectionTransitions:
    def test_rejection_invalidates_earlier_approvals_and_reveals(self) -> None:
        sec = quarantined()
        events: list[Event] = [
            reveal(sec, "rev-21", 0),
            srv(sec, "rev-21", 1),
            reveal(sec, "rev-22", 2),
            srv(sec, "rev-20", 3, decision="reject"),
            # rev-22 revealed before the rejection only; rev-21 approved before it
            srv(sec, "rev-22", 4, justification=JUST),
        ]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert (status.state, status.approvals) == (SectionState.REJECTED, ())
        assert status.ignored == 1
        refused(sec, events[-1], events[:-1], "reveal_required")

    def test_each_reversal_approval_needs_fresh_reveal(self) -> None:
        sec = quarantined()
        history: list[Event] = [
            srv(sec, "rev-20", 0, decision="reject"),
            reveal(sec, "rev-21", 1),
            srv(sec, "rev-21", 2, justification=JUST),
        ]
        # rev-22 never revealed after the rejection
        refused(sec, srv(sec, "rev-22", 3, justification=JUST), history, "reveal_required")

    def test_rejector_cannot_reveal_and_approve_in_reversal(self) -> None:
        sec = quarantined()
        history: list[Event] = [
            srv(sec, "rev-20", 0, decision="reject"),
            reveal(sec, "rev-20", 1),  # a reveal is allowed; it can't help them reverse
        ]
        validate_new_event(sec, history[1], history[:1], REG, authorship=AUTH)
        bad = srv(sec, "rev-20", 2, justification=JUST)
        refused(sec, bad, history, "rejector_cannot_reverse")
        assert derive_review_state(sec, [*history, bad], REG, authorship=AUTH).approvals == ()

    def test_two_rejectors_both_excluded(self) -> None:
        sec = quarantined()
        history: list[Event] = [
            srv(sec, "rev-20", 0, decision="reject"),
            srv(sec, "rev-21", 1, decision="reject"),
            reveal(sec, "rev-21", 2),
        ]
        assert derive_review_state(sec, history, REG, authorship=AUTH).rejected_by == (
            "rev-20",
            "rev-21",
        )
        refused(sec, srv(sec, "rev-21", 3, justification=JUST), history, "rejector_cannot_reverse")

    def test_same_reviewer_twice_in_reversal(self) -> None:
        sec = quarantined()
        history: list[Event] = [
            srv(sec, "rev-20", 0, decision="reject"),
            reveal(sec, "rev-21", 1),
            srv(sec, "rev-21", 2, justification=JUST),
        ]
        refused(sec, srv(sec, "rev-21", 3, justification=JUST), history, "same_reviewer")

    def test_reject_during_reversal_restarts_it(self) -> None:
        sec = quarantined()
        events: list[Event] = [
            srv(sec, "rev-20", 0, decision="reject"),
            reveal(sec, "rev-21", 1),
            srv(sec, "rev-21", 2, justification=JUST),
            srv(sec, "rev-22", 3, decision="reject"),
        ]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert (status.approvals, status.rejected_by) == ((), ("rev-20", "rev-22"))
        assert not status.reversing

    def test_ineligible_reviewer_cannot_reverse(self) -> None:
        sec = quarantined()
        history: list[Event] = [srv(sec, "rev-20", 0, decision="reject")]
        refused(sec, reveal(sec, "rev-10", 1), history, "unauthorised")


class TestSequenceOrdering:
    def test_equal_timestamp_later_reveal_does_not_authorise_earlier_approval(self) -> None:
        sec = quarantined()
        events: list[Event] = [srv(sec, "rev-20", 5), reveal(sec, "rev-20", 5)]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert status.approvals == ()
        refused(sec, events[0], [], "reveal_required")

    def test_equal_timestamp_reveal_first_by_sequence_counts(self) -> None:
        sec = quarantined()
        events: list[Event] = [reveal(sec, "rev-20", 5), srv(sec, "rev-20", 5)]
        assert derive_review_state(sec, events, REG, authorship=AUTH).approvals == ("rev-20",)

    def test_sequence_order_not_timestamp_order(self) -> None:
        """A reveal stamped earlier but logged after the approval doesn't authorise it."""
        sec = quarantined()
        events: list[Event] = [srv(sec, "rev-20", 5), reveal(sec, "rev-20", 1)]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert status.approvals == ()
        assert status.ignored == 2  # approval lacks a reveal; reveal goes back in time

    def test_backwards_timestamp_ignored_and_refused(self) -> None:
        sec = section()
        history: list[Event] = [rv(sec, "rev-20", 5, decision="reject")]
        late = rv(sec, "rev-21", 4, justification=JUST)
        refused(sec, late, history, "out_of_order")
        assert state(sec, [*history, late]) is SectionState.REJECTED

    def test_reject_wins_tie_whatever_the_sequence(self) -> None:
        sec = section()
        approve, reject = rv(sec, "rev-10", 3), rv(sec, "rev-20", 3, decision="reject")
        assert state(sec, [approve, reject]) is SectionState.REJECTED
        assert state(sec, [reject, approve]) is SectionState.REJECTED
        refused(sec, rv(sec, "rev-21", 3, justification=JUST), [reject], "tie_with_rejection")

    def test_events_from_log_requires_increasing_sequence(self, tmp_path: Path) -> None:
        sec = quarantined()
        path = tmp_path / "log.jsonl"
        init_log(path)
        for event in [reveal(sec, "rev-20", 0), srv(sec, "rev-20", 1)]:
            record_type, payload, when = to_payload(event)
            append_record(path, record_type, payload, recorded_at=when)
        records = read_log(path)
        assert len(events_from_log(records)) == 2
        with pytest.raises(EventError, match="sequence_order"):
            events_from_log(list(reversed(records)))
        with pytest.raises(EventError, match="sequence_order"):
            events_from_log([records[0], records[0]])


class TestIndependenceGate:
    def test_extracted_sections_unaffected(self) -> None:
        sec = section()
        status = derive_review_state(sec, [rv(sec, "rev-10")], REG, authorship=AUTH)
        assert status.independence_established
        assert status.indexable

    def events(self, sec: ExtractedSection) -> list[Event]:
        return [
            reveal(sec, "rev-20", 0),
            srv(sec, "rev-20", 1),
            reveal(sec, "rev-21", 2),
            srv(sec, "rev-21", 3),
        ]

    def test_third_approval_refused(self) -> None:
        sec = quarantined()
        events = [*self.events(sec), reveal(sec, "rev-22", 4)]
        assert is_indexable_from_events(sec, events, REG, authorship=AUTH)
        refused(sec, srv(sec, "rev-22", 5), events, "already_approved")

    @pytest.mark.parametrize(
        "auth",
        [
            None,
            AuthorshipStatus("example-source", "b" * 64, False, frozenset(), "no_record"),
            AuthorshipStatus("example-source", "c" * 64, True, frozenset({"rev-01"}), ""),
            AuthorshipStatus("other-source", "b" * 64, True, frozenset({"rev-01"}), ""),
        ],
    )
    def test_missing_stale_or_foreign_authorship_blocks(
        self, auth: AuthorshipStatus | None
    ) -> None:
        sec = quarantined()
        assert not is_indexable_from_events(sec, self.events(sec), REG, authorship=auth)
        with pytest.raises(EventError, match="authorship_not_established"):
            validate_new_event(sec, reveal(sec, "rev-20"), [], REG, authorship=auth)

    def test_author_reveal_and_approval_refused_and_ignored(self) -> None:
        sec = quarantined()
        auth = AuthorshipStatus("example-source", "b" * 64, True, frozenset({"rev-20"}), "")
        with pytest.raises(EventError, match="author_conflict"):
            validate_new_event(sec, reveal(sec, "rev-20"), [], REG, authorship=auth)
        status = derive_review_state(sec, self.events(sec), REG, authorship=auth)
        assert status.approvals == ("rev-21",)
        assert not status.indexable

    def test_author_rejection_still_counts(self) -> None:
        sec = quarantined()
        auth = AuthorshipStatus("example-source", "b" * 64, True, frozenset({"rev-22"}), "")
        reject = srv(sec, "rev-22", 9, decision="reject")
        validate_new_event(sec, reject, self.events(sec), REG, authorship=auth)
        assert derive_review_state(
            sec, [*self.events(sec), reject], REG, authorship=auth
        ).state is (SectionState.REJECTED)

    def test_author_rejection_counts_even_without_authorship(self) -> None:
        sec = quarantined()
        reject = srv(sec, "rev-22", 0, decision="reject")
        validate_new_event(sec, reject, [], REG)
        assert state(sec, [reject]) is SectionState.REJECTED

    def test_standard_sections_ignore_authorship(self) -> None:
        sec = section()
        auth = AuthorshipStatus("example-source", "b" * 64, True, frozenset({"rev-10"}), "")
        assert is_indexable_from_events(sec, [rv(sec, "rev-10")], REG, authorship=auth)
        assert is_indexable_from_events(sec, [rv(sec, "rev-10")], REG)


class TestIgnoredEventsContributeNothing:
    @pytest.mark.parametrize(
        "bad_reveal",
        [
            {"reviewer_id": "rev-10"},  # not sensitive
            {"reviewer_id": "rev-99"},  # unknown
            {"text_sha256": "f" * 64},  # stale
            {"extractor_version": "9.9.9"},
            {"section_id": "example-source#other"},
        ],
    )
    def test_invalid_reveal_never_authorises(self, bad_reveal: dict[str, Any]) -> None:
        sec = quarantined()
        rid = bad_reveal.get("reviewer_id", "rev-20")
        events: list[Event] = [reveal(sec, "rev-20", 0, **bad_reveal), srv(sec, rid, 1)]
        assert derive_review_state(sec, events, REG, authorship=AUTH).approvals == ()

    def test_refused_approval_does_not_count_toward_two(self) -> None:
        sec = quarantined()
        events: list[Event] = [
            reveal(sec, "rev-20", 0),
            srv(sec, "rev-20", 1),
            srv(sec, "rev-20", 2),  # same reviewer: ignored
            srv(sec, "rev-21", 3),  # no reveal: ignored
        ]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert status.approvals == ("rev-20",)
        assert status.ignored == 2

    def test_invalid_rejection_does_not_block_or_exclude(self) -> None:
        sec = quarantined()
        events: list[Event] = [
            rv(sec, "rev-20", 0, decision="reject"),  # standard on quarantined: ignored
            reveal(sec, "rev-20", 1),
            srv(sec, "rev-20", 2),
        ]
        status = derive_review_state(sec, events, REG, authorship=AUTH)
        assert status.rejected_by == ()
        assert status.approvals == ("rev-20",)

    def test_stale_rejection_does_not_win_ties(self) -> None:
        sec = section()
        events: list[Event] = [
            rv(sec, "rev-20", 3, decision="reject", rules_sha256="f" * 64),
            rv(sec, "rev-10", 3),
        ]
        assert state(sec, events) is SectionState.INDEX_APPROVED


class TestAgreement:
    def test_full_quarantined_scenario(self) -> None:
        sec = quarantined()
        history = agree(
            sec,
            [
                srv(sec, "rev-20", 0),  # refused: no reveal
                reveal(sec, "rev-20", 1),
                srv(sec, "rev-20", 2),
                srv(sec, "rev-20", 3),  # refused: same reviewer
                reveal(sec, "rev-21", 4),
                srv(sec, "rev-22", 5),  # refused: rev-22 never revealed
                srv(sec, "rev-21", 6, decision="reject"),
                reveal(sec, "rev-21", 7),
                srv(sec, "rev-21", 8, justification=JUST),  # refused: rejector
                reveal(sec, "rev-22", 9),
                srv(sec, "rev-22", 10),  # refused: no justification
                srv(sec, "rev-22", 11, justification=JUST),
                srv(
                    sec, "rev-20", 12, justification=JUST
                ),  # refused: rev-20's reveal predates reject
                reveal(sec, "rev-20", 13),
                srv(sec, "rev-20", 14, justification=JUST),
            ],
        )
        status = derive_review_state(sec, history, REG, authorship=AUTH)
        assert status.approvals_complete
        assert status.approvals == ("rev-22", "rev-20")
        assert status.indexable

    def test_standard_scenario_with_ties_and_order(self) -> None:
        sec = section()
        history = agree(
            sec,
            [
                rv(sec, "rev-10", 0),
                rv(sec, "rev-20", 1),  # refused: already approved
                rv(sec, "rev-20", 2, decision="reject"),
                rv(sec, "rev-21", 2, justification=JUST),  # refused: tie with rejection
                rv(sec, "rev-20", 3, justification=JUST),  # refused: rejector
                rv(sec, "rev-21", 1, justification=JUST),  # refused: out of order
                rv(sec, "rev-21", 4, justification=QUOTING_NOTE),  # refused: quotes section
                rv(sec, "rev-21", 5, justification=JUST),
            ],
        )
        assert derive_review_state(sec, history, REG, authorship=AUTH).indexable


class TestLeakageSafeguard:
    def test_note_in_reveal_free_reversal(self) -> None:
        sec = quarantined()
        history: list[Event] = [srv(sec, "rev-20", 0, decision="reject"), reveal(sec, "rev-21", 1)]
        refused(
            sec,
            srv(sec, "rev-21", 2, justification=JUST, note=QUOTING_NOTE),
            history,
            "quotes_section",
        )
        refused(sec, srv(sec, "rev-21", 2, justification=QUOTING_NOTE), history, "quotes_section")

    def test_quoting_rejection_note_refused(self) -> None:
        sec = section()
        refused(sec, rv(sec, "rev-10", decision="reject", note=QUOTING_NOTE), [], "quotes_section")

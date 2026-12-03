"""Review and reveal event contracts (docs/review_workflow.md rev. 2, §1.3, §2.2, §3-§5).

Events are what the future review CLI will append to the hash-chained audit log
(``audit_log``). This module defines them and the rules that use them; it writes
nothing and is not wired to a CLI yet.

* ``ReviewEvent``: approve / reject, ``standard`` or ``sensitive``, with exact
  bindings (section ID, text fingerprint, source hash, rule hash, extractor
  version), pseudonymous ``reviewer_id``, UTC timestamp, note, quarantine
  reasons and an optional reversal ``justification``.
* ``RevealEvent``: a sensitive reviewer was shown a quarantined section's text
  (same bindings, reviewer ID, UTC timestamp). No text is stored.

Two entry points:

* ``validate_new_event`` — **write-time** checks. Refuses anything the CLI must
  not write: stale bindings, unauthorised reviewer, standard review of a
  quarantined section (D9), inexact reasons, sensitive approval without a prior
  reveal, the same reviewer approving twice, a copied note, a reversal without
  justification or by the rejecting reviewer (D14), a note or justification that
  quotes 8+ consecutive words of the section (D4), out-of-order timestamps.
* Order is the **audit-log sequence**, never the timestamp (see "derivation").
* ``derive_review_state`` — **read-time** derivation, defensive against a log
  that contains records the CLI would have refused: invalid events are ignored,
  never trusted. Rules:
  - extracted sections: one valid standard approval;
  - quarantined sections: valid sensitive approvals from **two different
    reviewers**, each with a prior reveal (D2, D15);
  - a valid rejection blocks until a reversal completes (D16); a reversal needs
    justification, reviewers other than the rejecting one(s) (D14) and, for
    quarantined sections, two fresh approvals;
  - a later rejection revokes an approval; on an identical timestamp a
    rejection outranks an approval.

``mitra.ingestion.review.derive_state`` (single sensitive approval, no reviewer
IDs) is unchanged and kept for the existing contract; the Phase 2 corpus builder
must use ``is_indexable_from_events`` instead.

**Rule-author independence (Step 4).** For quarantined sections only, callers pass
an ``AuthorshipStatus`` from ``rule_authorship`` (attested, hash-chained records;
never inferred). Without an established status for the section's exact source and
rules hash, sensitive reveals and approvals are refused at write time and a
quarantined section can't become indexable. Reveals and approvals by an effective
author are refused (write) or ignored (read); sensitive rejections by authors still
count, because blocking is always safe. Neither counted approver may be an author.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Final, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.audit_log import AuditRecord, PayloadValue
from mitra.ingestion.document_model import ExtractedSection, SectionState, SemVer
from mitra.ingestion.registry import Sha256
from mitra.ingestion.review import (
    ReviewDecision,
    ReviewError,
    ReviewType,
    SectionReview,
    check_review,
)
from mitra.ingestion.reviewers import ReviewerId, ReviewerRegistry, Role, roles_on
from mitra.ingestion.rule_authorship import AuthorshipStatus

QUOTE_WINDOW: Final = 8  # consecutive words (D4): a leakage safeguard, not a legal threshold
REVIEW_RECORD_TYPE: Final = "section_review"
REVEAL_RECORD_TYPE: Final = "section_reveal"

Note = Annotated[str, Field(min_length=10, max_length=2000)]
SectionId = Annotated[str, Field(min_length=3, max_length=150)]


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(None):
        raise ValueError("timestamp must be UTC")
    return value


class _Bound(MitraModel):
    """Bindings shared by both event kinds: the exact content the event is about."""

    section_id: SectionId
    text_sha256: Sha256
    source_sha256: Sha256
    rules_sha256: Sha256
    extractor_version: SemVer
    reviewer_id: ReviewerId


class ReviewEvent(_Bound):
    event_type: Literal["review"] = "review"
    decision: ReviewDecision
    review_type: ReviewType
    reasons: tuple[str, ...] = ()
    note: Note
    justification: Note | None = None  # required for (and only for) reversing a rejection
    reviewed_at: datetime

    @field_validator("reviewed_at")
    @classmethod
    def _utc_ts(cls, value: datetime) -> datetime:
        return _utc(value)

    @model_validator(mode="after")
    def _shape(self) -> ReviewEvent:
        if self.review_type is ReviewType.STANDARD and self.reasons:
            raise ValueError("standard reviews carry no quarantine reasons")
        if self.justification is not None and self.decision is not ReviewDecision.APPROVE:
            raise ValueError("only an approval can carry a reversal justification")
        if len(set(self.reasons)) != len(self.reasons):
            raise ValueError("duplicate reason")
        return self

    @property
    def at(self) -> datetime:
        return self.reviewed_at

    def as_section_review(self) -> SectionReview:
        """Bridge to the existing binding checks in ``review.check_review``."""
        return SectionReview(
            section_id=self.section_id,
            text_sha256=self.text_sha256,
            source_sha256=self.source_sha256,
            rules_sha256=self.rules_sha256,
            extractor_version=self.extractor_version,
            decision=self.decision,
            review_type=self.review_type,
            note=self.note,
            reviewed_at=self.reviewed_at,
            reasons=self.reasons,
        )


class RevealEvent(_Bound):
    event_type: Literal["reveal"] = "reveal"
    revealed_at: datetime

    @field_validator("revealed_at")
    @classmethod
    def _utc_ts(cls, value: datetime) -> datetime:
        return _utc(value)

    @property
    def at(self) -> datetime:
        return self.revealed_at


Event = ReviewEvent | RevealEvent


# ---------------- audit-log payload mapping ----------------


class EventError(ValueError):
    """An event can't be written or parsed. Messages never contain section text or notes."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


def to_payload(event: Event) -> tuple[str, dict[str, PayloadValue], datetime]:
    """(record_type, payload, recorded_at) for ``audit_log.append_record``."""
    data = event.model_dump(mode="json", exclude={"event_type", "reviewed_at", "revealed_at"})
    payload: dict[str, PayloadValue] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in data.items()
    }
    record_type = REVIEW_RECORD_TYPE if isinstance(event, ReviewEvent) else REVEAL_RECORD_TYPE
    return record_type, payload, event.at


def from_record(record: AuditRecord) -> Event:
    """Parse one audit record; the event time is the record's ``recorded_at``."""
    try:
        if record.record_type == REVIEW_RECORD_TYPE:
            return ReviewEvent.model_validate({**record.payload, "reviewed_at": record.recorded_at})
        if record.record_type == REVEAL_RECORD_TYPE:
            return RevealEvent.model_validate({**record.payload, "revealed_at": record.recorded_at})
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "event" for e in exc.errors()})
        raise EventError(
            "invalid_event", f"record {record.seq} failed validation {fields}"
        ) from None
    raise EventError("unknown_record_type", f"record {record.seq} has an unknown record type")


# ---------------- leakage safeguard (D4) ----------------

_WORD = re.compile("\\w+(?:['\u2019]\\w+)*")


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())


def quotes_section(text: str, section_text: str, window: int = QUOTE_WINDOW) -> bool:
    """True if ``text`` contains ``window`` consecutive words of ``section_text``.

    A leakage safeguard to keep source text out of committed records. It is not a
    legal or copyright threshold.
    """
    source = _words(section_text)
    if len(source) < window:
        return False
    grams = {tuple(source[i : i + window]) for i in range(len(source) - window + 1)}
    words = _words(text)
    return any(tuple(words[i : i + window]) in grams for i in range(len(words) - window + 1))


# ---------------- validity of one event against the current section ----------------


def _required_role(section: ExtractedSection, event: Event) -> Role:
    if isinstance(event, RevealEvent) or section.state is SectionState.QUARANTINED:
        return Role.SENSITIVE
    return Role.STANDARD


def _event_problem(
    section: ExtractedSection, event: Event, registry: ReviewerRegistry
) -> tuple[str, str] | None:
    """Return (code, detail) if ``event`` is not valid for ``section`` now, else None."""
    if event.section_id != section.section_id:
        return "wrong_section", "event is for a different section"
    bindings = {
        "text_sha256": section.text_sha256,
        "source_sha256": section.source_sha256,
        "rules_sha256": section.rules.rules_sha256,
        "extractor_version": section.rules.extractor_version,
    }
    for name, current in bindings.items():
        if getattr(event, name) != current:
            return "stale_binding", f"{name} no longer matches; re-review required"
    role = _required_role(section, event)
    day = event.at.astimezone(UTC).date()
    held = roles_on(registry, event.reviewer_id, on=day)
    if not held or (role is Role.SENSITIVE and Role.SENSITIVE not in held):
        return "unauthorised", f"reviewer '{event.reviewer_id}' lacks role '{role}' on {day}"
    if isinstance(event, RevealEvent):
        if section.state is not SectionState.QUARANTINED:
            return "reveal_not_needed", "only quarantined sections are revealed"
        return None
    if section.state is SectionState.QUARANTINED and event.review_type is not ReviewType.SENSITIVE:
        return "standard_on_quarantined", "quarantined sections accept sensitive reviews only"
    if section.state is SectionState.EXTRACTED and event.review_type is not ReviewType.STANDARD:
        return "sensitive_on_extracted", "extracted sections take standard reviews"
    try:
        check_review(section, event.as_section_review())  # existing checks, incl. exact reasons
    except ReviewError as exc:
        return "invalid_review", str(exc)
    for name in ("note", "justification"):  # D4, applied at write *and* read time
        value = getattr(event, name)
        if value is not None and quotes_section(value, section.text):
            return (
                "quotes_section",
                f"{name} contains {QUOTE_WINDOW}+ consecutive words of the section text",
            )
    return None


# ---------------- derivation ----------------
#
# Order: the **audit-log sequence** is authoritative. ``events`` are passed in log
# order (``events_from_log`` guarantees it), and an event can only be affected by
# events before it. Timestamps never reorder events. Two timestamp rules remain:
#
# * timestamps must not decrease along the log; an event older than its
#   predecessor is ignored (read) or refused (write);
# * reject wins ties: an approval with the same timestamp as a valid rejection of
#   the same section never counts, whichever comes first in the log.

INDEPENDENCE_BLOCK_LABEL: Final = "blocked: rule-author independence not established"


def _authorship_ok(section: ExtractedSection, authorship: AuthorshipStatus | None) -> bool:
    return (
        authorship is not None
        and authorship.established
        and authorship.source_id == section.source_id
        and authorship.rules_sha256 == section.rules.rules_sha256
    )


def _author_blocked(
    section: ExtractedSection, event: Event, authorship: AuthorshipStatus | None
) -> tuple[str, str] | None:
    """Independence check for quarantined reveals and approvals (rejections are exempt)."""
    if section.state is not SectionState.QUARANTINED:
        return None
    if isinstance(event, ReviewEvent) and event.decision is ReviewDecision.REJECT:
        return None
    if authorship is None or not _authorship_ok(section, authorship):
        return (
            "authorship_not_established",
            "rule authorship for this rule version is not established",
        )
    if event.reviewer_id in authorship.authors:
        return "author_conflict", "an author of these rules cannot reveal or approve this section"
    return None


@dataclass
class ReviewStatus:
    state: SectionState
    approvals: tuple[str, ...] = ()  # reviewer IDs counted toward the current approval round
    approvals_needed: int = 1
    rejected_by: tuple[str, ...] = ()
    reversing: bool = False  # a rejection is being reversed
    approvals_complete: bool = False  # enough valid approvals, before the independence gate
    independence_established: bool = False
    ignored: int = 0  # events present but not valid for the current section
    label: str = ""

    @property
    def indexable(self) -> bool:
        return self.state is SectionState.INDEX_APPROVED


@dataclass
class _Round:
    needed: int
    state: SectionState
    approvals: list[str] = field(default_factory=list)
    notes: set[str] = field(default_factory=set)
    rejected_by: list[str] = field(default_factory=list)
    revealed: set[str] = field(default_factory=set)


def _note_key(note: str) -> str:
    return " ".join(_words(note))


def _apply(rnd: _Round, event: ReviewEvent) -> tuple[str, str] | None:
    """Apply one valid review, or return a refusal (code, detail) without changing anything."""
    if event.decision is ReviewDecision.REJECT:
        rnd.state = SectionState.REJECTED
        rnd.rejected_by = sorted({*rnd.rejected_by, event.reviewer_id})
        rnd.approvals, rnd.notes = [], set()
        rnd.revealed = set()  # every reversal approval needs a fresh reveal (D5)
        return None
    reversing = rnd.state is SectionState.REJECTED
    if reversing:
        if event.justification is None:
            return "justification_required", "reversing a rejection requires a justification"
        if event.reviewer_id in rnd.rejected_by:
            return "rejector_cannot_reverse", "the rejecting reviewer cannot reverse the rejection"
    elif event.justification is not None:
        return "invalid_justification", "a justification is only for reversing a rejection"
    if rnd.state is SectionState.INDEX_APPROVED:
        return "already_approved", "section is already approved for these bindings"
    if rnd.needed == 2:
        if event.reviewer_id not in rnd.revealed:
            return (
                "reveal_required",
                "sensitive approval requires an earlier reveal by this reviewer",
            )
        if event.reviewer_id in rnd.approvals:
            return "same_reviewer", "the second approval must come from a different reviewer"
        if _note_key(event.note) in rnd.notes:
            return "copied_note", "each sensitive approval needs its own assessment note"
    rnd.approvals.append(event.reviewer_id)
    rnd.notes.add(_note_key(event.note))
    if len(rnd.approvals) >= rnd.needed:
        rnd.state = SectionState.INDEX_APPROVED
        rnd.rejected_by = []
    return None


def _start(section: ExtractedSection) -> _Round:
    needed = 2 if section.state is SectionState.QUARANTINED else 1
    return _Round(needed=needed, state=section.state)


def _reject_times(
    section: ExtractedSection, events: Sequence[Event], registry: ReviewerRegistry
) -> set[datetime]:
    return {
        e.at
        for e in events
        if isinstance(e, ReviewEvent)
        and e.decision is ReviewDecision.REJECT
        and e.section_id == section.section_id
        and _event_problem(section, e, registry) is None
    }


def _replay(
    section: ExtractedSection,
    events: Sequence[Event],
    registry: ReviewerRegistry,
    authorship: AuthorshipStatus | None,
) -> tuple[_Round, int]:
    """Replay events in log order; return the round and the number of ignored events."""
    rnd = _start(section)
    ignored = 0
    latest: datetime | None = None
    reject_times = _reject_times(section, events, registry)
    for event in events:
        if event.section_id != section.section_id:
            continue
        if latest is not None and event.at < latest:
            ignored += 1  # timestamps may not go backwards along the log
            continue
        latest = event.at
        if _event_problem(section, event, registry) is not None:
            ignored += 1
            continue
        if _author_blocked(section, event, authorship) is not None:
            ignored += 1
            continue
        if isinstance(event, RevealEvent):
            rnd.revealed.add(event.reviewer_id)
            continue
        if event.decision is ReviewDecision.APPROVE and event.at in reject_times:
            ignored += 1  # reject wins ties
            continue
        if _apply(rnd, event) is not None:
            ignored += 1
    return rnd, ignored


def derive_review_state(
    section: ExtractedSection,
    events: Sequence[Event],
    registry: ReviewerRegistry,
    *,
    authorship: AuthorshipStatus | None = None,
) -> ReviewStatus:
    """Derive the review state from ``events`` **in audit-log order**."""
    rnd, ignored = _replay(section, events, registry, authorship)
    complete = rnd.state is SectionState.INDEX_APPROVED
    state = rnd.state
    label = {
        SectionState.EXTRACTED: "pending review",
        SectionState.QUARANTINED: (
            "awaiting second reviewer" if rnd.approvals else "pending sensitive review"
        ),
        SectionState.INDEX_APPROVED: "approved",
        SectionState.REJECTED: (
            "rejected; reversal awaiting second reviewer" if rnd.approvals else "rejected"
        ),
    }[rnd.state]
    # Independence gate: quarantined sections need established authorship for the
    # exact rule version, and neither counted approver may be an author.
    independence = section.state is not SectionState.QUARANTINED or (
        _authorship_ok(section, authorship)
        and authorship is not None
        and not set(rnd.approvals) & authorship.authors
    )
    if complete and not independence:
        state, label = SectionState.QUARANTINED, INDEPENDENCE_BLOCK_LABEL
    return ReviewStatus(
        state=state,
        approvals=tuple(rnd.approvals),
        approvals_needed=rnd.needed,
        rejected_by=tuple(rnd.rejected_by),
        reversing=rnd.state is SectionState.REJECTED and bool(rnd.approvals),
        approvals_complete=complete,
        independence_established=independence,
        ignored=ignored,
        label=label,
    )


def is_indexable_from_events(
    section: ExtractedSection,
    events: Sequence[Event],
    registry: ReviewerRegistry,
    *,
    authorship: AuthorshipStatus | None = None,
) -> bool:
    return derive_review_state(section, events, registry, authorship=authorship).indexable


def events_from_log(records: Sequence[AuditRecord]) -> list[Event]:
    """Parse audit records into events in strictly increasing sequence order."""
    seqs = [r.seq for r in records]
    if any(b <= a for a, b in itertools.pairwise(seqs)):
        raise EventError("sequence_order", "audit records are not in increasing sequence order")
    return [from_record(r) for r in records]


# ---------------- write-time validation ----------------


def validate_new_event(
    section: ExtractedSection,
    event: Event,
    history: Sequence[Event],
    registry: ReviewerRegistry,
    *,
    authorship: AuthorshipStatus | None = None,
) -> None:
    """Raise ``EventError`` unless the CLI may append ``event`` after ``history`` (log order)."""
    if history and event.at < history[-1].at:
        raise EventError("out_of_order", "event timestamp is earlier than the latest event")
    problem = _event_problem(section, event, registry) or _author_blocked(
        section, event, authorship
    )
    if problem is not None:
        raise EventError(*problem)
    if isinstance(event, RevealEvent):
        return
    if event.decision is ReviewDecision.APPROVE and event.at in _reject_times(
        section, history, registry
    ):
        raise EventError("tie_with_rejection", "an approval can't share a rejection's timestamp")
    rnd, _ = _replay(section, history, registry, authorship)
    refusal = _apply(rnd, event)
    if refusal is not None:
        raise EventError(*refusal)

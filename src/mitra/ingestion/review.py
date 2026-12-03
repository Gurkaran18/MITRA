"""Section review records and derived state (docs/extraction_plan.md rev. 3, §4 and §7).

Human review is a separate, auditable action recorded as a ``SectionReview``
(stored append-only in ``data/processed/section_reviews.jsonl`` in a later step).
A section's effective state is *derived* from its extraction state plus the
review log; it is never a mutable flag that extraction could overwrite.

Rules:

* A review applies only to the exact content it approved. It records the
  section's ``text_sha256``, the ``source_sha256`` of the document the text came
  from, the ``rules_sha256`` of the rule set that extracted it and the exact
  ``extractor_version`` that produced it. If **any** of the four changes, older
  reviews no longer count and the section returns to
  its extraction state.
* A ``quarantined`` section can only be approved by a ``sensitive`` review.
  A ``standard`` review of a quarantined section is invalid.
* A review of a ``quarantined`` section must name exactly the section's current
  quarantine flags in ``reasons`` (``required_reasons``): ``"review_note"`` for a
  review-note flag plus every sensitive term. Missing, incomplete, extra or stale
  reasons make the review invalid, so a reviewer can't approve flags they didn't see.
* The latest valid review for the current hashes decides. On an identical
  ``reviewed_at``, a rejection always wins over an approval, whatever the input order.
* ``ReviewDecision`` (approve/reject) is a different type from ``SectionState``,
  so an extraction state can't be passed off as an approval decision.

Duplicate groups: see ``is_group_indexable``. Enforcing it is **mandatory for
the future corpus builder** (Phase 2); the extraction model only records groups.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.document_model import (
    DuplicateGroup,
    ExtractedSection,
    SectionState,
    SemVer,
)
from mitra.ingestion.registry import Sha256


class ReviewDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class ReviewType(StrEnum):
    STANDARD = "standard"
    SENSITIVE = "sensitive"  # required for quarantined sections


class SectionReview(MitraModel):
    section_id: str = Field(min_length=3, max_length=150)
    text_sha256: Sha256  # the exact text the reviewer read
    source_sha256: Sha256  # the exact source document it was extracted from
    rules_sha256: Sha256  # the exact rule set that extracted it
    extractor_version: SemVer  # the exact extractor release; required, compared exactly
    decision: ReviewDecision
    review_type: ReviewType
    note: str = Field(min_length=10, max_length=2000)
    reviewed_at: datetime
    reasons: tuple[str, ...] = ()  # flags present at review time, e.g. ("review_note", "self-harm")

    @model_validator(mode="after")
    def _aware_timestamp(self) -> SectionReview:
        if self.reviewed_at.tzinfo is None:
            raise ValueError("reviewed_at must be timezone-aware")
        return self


class ReviewError(ValueError):
    """A review record is not valid for the section it targets."""


REVIEW_NOTE_REASON = "review_note"


def required_reasons(section: ExtractedSection) -> frozenset[str]:
    """The quarantine flags a review of ``section`` must explicitly cover."""
    reasons = set(section.flags.sensitive_terms)
    if section.flags.review_note:
        reasons.add(REVIEW_NOTE_REASON)
    return frozenset(reasons)


def check_review(section: ExtractedSection, review: SectionReview) -> None:
    """Raise ``ReviewError`` if ``review`` can't be applied to ``section``."""
    if review.section_id != section.section_id:
        raise ReviewError("review is for a different section")
    if review.text_sha256 != section.text_sha256:
        raise ReviewError("review was for different text (fingerprint changed); re-review required")
    if review.source_sha256 != section.source_sha256:
        raise ReviewError("source document changed since review; re-review required")
    if review.rules_sha256 != section.rules.rules_sha256:
        raise ReviewError("extraction rules changed since review; re-review required")
    if review.extractor_version != section.rules.extractor_version:
        raise ReviewError("extractor changed since review; re-review required")
    if section.state is SectionState.QUARANTINED and review.review_type is not ReviewType.SENSITIVE:
        raise ReviewError("a quarantined section requires a 'sensitive' review")
    if section.state is SectionState.QUARANTINED:
        required = required_reasons(section)
        given = set(review.reasons)
        if not required or given != required or len(review.reasons) != len(given):
            missing, extra = len(required - given), len(given - required)
            raise ReviewError(
                f"review reasons must match the current quarantine flags exactly "
                f"({missing} missing, {extra} unexpected); re-review required"
            )


def derive_state(section: ExtractedSection, reviews: Iterable[SectionReview]) -> SectionState:
    """Effective state = latest valid review for the current hashes, else the extraction state."""
    valid = []
    for review in reviews:
        try:
            check_review(section, review)
        except ReviewError:
            continue
        valid.append(review)
    if not valid:
        return section.state
    # Latest wins; on an identical timestamp a rejection outranks an approval.
    latest = max(valid, key=lambda r: (r.reviewed_at, r.decision is ReviewDecision.REJECT))
    if latest.decision is ReviewDecision.APPROVE:
        return SectionState.INDEX_APPROVED
    return SectionState.REJECTED


def is_indexable(section: ExtractedSection, reviews: Iterable[SectionReview]) -> bool:
    return derive_state(section, reviews) is SectionState.INDEX_APPROVED


class DuplicateGroupError(ValueError):
    """The group and the sections supplied for it are inconsistent."""


def is_group_indexable(
    group: DuplicateGroup,
    sections: Mapping[str, ExtractedSection],
    reviews: Iterable[SectionReview],
) -> bool:
    """Reference check for the duplicate-group contract (``DuplicateGroup`` docstring).

    MANDATORY in the future corpus builder: a section that belongs to a group may
    be indexed only if this returns True for its group. The group is indexable
    only when **every** member is ``index_approved``. Any member that is
    extracted (unreviewed), quarantined or rejected, or that is missing,
    blocks the whole group.
    """
    review_list = list(reviews)
    for member_id in group.members:
        section = sections.get(member_id)
        if section is None:
            return False  # can't prove the member is approved → blocked
        if section.duplicate_group != group.id:
            raise DuplicateGroupError(
                f"section '{member_id}' is not marked as a member of group '{group.id}'"
            )
        if not is_indexable(section, review_list):
            return False
    return True

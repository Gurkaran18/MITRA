"""Rule-file authorship records and the independence check (Step 4, resolutions A-I).

Authorship is **attested**, never inferred: Git authors, file owners and file
timestamps are not read. Records live in their own hash-chained audit log
(``data/processed/rule_authorship.jsonl``, created only on explicit request)
plus a **mandatory committed head checkpoint** (``rule_authorship.head.json``).

Record (``record_type: rule_authorship``)::

    source_id, rules_sha256, rules_version
    authors            contributor IDs for THIS rule version (human rev-NN / AI ai-NN)
    attested_by        a human reviewer-namespace ID (an AI ID can't even be expressed)
    statement          10-2000 chars
    ai_contribution    fixed disclaimer, required iff an AI contributor is listed
    supersedes_seq     audit-log seq of the exact record being corrected, or null
    justification      required iff a correction removes an author
    attested_at        UTC (the audit record's recorded_at)

Rules (processed in log order; any violation invalidates the **whole source**):

* A. First record for a source: self-declared by a human listed in it.
* B. Every later record (new version or correction): attested by a human who is
  already an effective author from earlier valid records.
* Effective authors = union of the authors of all currently valid records for the
  source, across every rule version.
* C/D. A correction replaces exactly one currently valid record with the same
  source and rules hash and restates its full author list. Additions follow B.
  Removals need a justification and an attester who is not being removed.
  An author stops counting only when no valid record lists them.
* E. Two valid records for the same rules hash, a second correction of an
  already-replaced record, an unknown contributor or a kind mismatch: the source's
  authorship is not established. Never resolved by picking the latest record.
* Authorship is established for a section only if the source is valid and exactly
  one valid record covers the section's current rules hash.

Log + head consistency (the two files can't be replaced atomically together):

* The head holds ``count``/``last_sha256`` and an optional ``pending`` intent.
* Append: lock; require head == log exactly and no pending; write head with
  ``pending`` = the exact next count/hash; append the record; write head with the
  new committed values. Every step is an atomic file replacement.
* Reads fail closed on a missing/invalid head, any ``pending`` marker, or any
  mismatch between head and log. A missing head is never reconstructed.
* ``resolve_pending`` is an explicit, human-invoked step: it finalises only if the
  log matches the pending intent exactly, or clears the intent only if the log
  still matches the committed head exactly. Anything else stays blocked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion import checkpointed_log as cl
from mitra.ingestion.audit_log import AuditRecord, PayloadValue
from mitra.ingestion.document_model import ExtractedSection, SemVer
from mitra.ingestion.registry import Sha256, SourceId
from mitra.ingestion.reviewers import ContributorId, ContributorKind, ReviewerId, ReviewerRegistry

RECORD_TYPE: Final = "rule_authorship"
AI_CONTRIBUTION_TEXT: Final = (
    "AI-assisted drafting recorded for transparency; not a claim of legal authorship."
)
Note = Annotated[str, Field(min_length=10, max_length=2000)]


# ---------------- record ----------------


class AuthorshipEvent(MitraModel):
    source_id: SourceId
    rules_sha256: Sha256
    rules_version: SemVer
    authors: tuple[ContributorId, ...] = Field(min_length=1, max_length=20)
    attested_by: ReviewerId  # rev-NN only: AI IDs can't attest
    statement: Note
    ai_contribution: (
        Literal["AI-assisted drafting recorded for transparency; not a claim of legal authorship."]
        | None
    ) = None
    supersedes_seq: int | None = Field(default=None, ge=1)
    justification: Note | None = None
    attested_at: datetime

    @field_validator("attested_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(None):
            raise ValueError("attested_at must be UTC")
        return value

    @model_validator(mode="after")
    def _shape(self) -> AuthorshipEvent:
        if len(set(self.authors)) != len(self.authors):
            raise ValueError("duplicate author")
        has_ai = any(a.startswith("ai-") for a in self.authors)
        if has_ai != (self.ai_contribution is not None):
            raise ValueError("ai_contribution is required exactly when an AI contributor is listed")
        if self.justification is not None and self.supersedes_seq is None:
            raise ValueError("a justification belongs to a correction that removes an author")
        return self


def to_payload(event: AuthorshipEvent) -> tuple[str, dict[str, PayloadValue], datetime]:
    data = event.model_dump(mode="json", exclude={"attested_at"})
    payload: dict[str, PayloadValue] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in data.items()
    }
    return RECORD_TYPE, payload, event.attested_at


AuthorshipError = cl.CheckpointError  # one error type for log/head and record problems


def from_record(record: AuditRecord) -> AuthorshipEvent:
    if record.record_type != RECORD_TYPE:
        raise AuthorshipError("unknown_record_type", f"record {record.seq} is not rule_authorship")
    try:
        return AuthorshipEvent.model_validate({**record.payload, "attested_at": record.recorded_at})
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "event" for e in exc.errors()})
        raise AuthorshipError(
            "invalid_event", f"record {record.seq} failed validation {fields}"
        ) from None


# ---------------- evaluation (pure) ----------------


@dataclass(frozen=True)
class SourceAuthorship:
    source_id: str
    valid: bool
    reason: str  # "" when valid
    records: dict[int, AuthorshipEvent]  # seq -> currently valid record
    authors: frozenset[str]  # effective authors (empty when not valid)


@dataclass(frozen=True)
class AuthorshipStatus:
    """Authorship for one section's current rule version, as used by the review gate."""

    source_id: str
    rules_sha256: str
    established: bool
    authors: frozenset[str]
    reason: str


def _problem(
    seq: int, event: AuthorshipEvent, valid: dict[int, AuthorshipEvent], registry: ReviewerRegistry
) -> str | None:
    """Return a reason if appending ``event`` (log seq ``seq``) after ``valid`` is not allowed."""
    for author in event.authors:
        contributor = registry.contributor(author)
        if contributor is None:
            return "unknown_contributor"
    attester = registry.contributor(event.attested_by)
    if attester is None or attester.kind is not ContributorKind.HUMAN:
        return "attester_not_human_contributor"
    existing = frozenset(a for r in valid.values() for a in r.authors)
    existing_humans = frozenset(
        a for a in existing if (c := registry.contributor(a)) and c.kind is ContributorKind.HUMAN
    )
    if event.supersedes_seq is None:
        if any(r.rules_sha256 == event.rules_sha256 for r in valid.values()):
            return "competing_record"
        if not valid:
            if event.attested_by not in event.authors:
                return "first_record_not_self_declared"  # A
        elif event.attested_by not in existing_humans:
            return "attester_not_existing_author"  # B
        return None
    if event.supersedes_seq >= seq:
        return "correction_target_not_earlier"
    target = valid.get(event.supersedes_seq)
    if target is None:
        return "correction_target_not_valid"  # missing, other source, or already replaced
    if target.rules_sha256 != event.rules_sha256:
        return "correction_hash_mismatch"
    if event.attested_by not in existing_humans:
        return "attester_not_existing_author"
    removed = set(target.authors) - set(event.authors)
    if removed:
        if event.justification is None:
            return "removal_needs_justification"
        if event.attested_by in removed:
            return "attester_removes_self"
    elif event.justification is not None:
        return "justification_without_removal"
    return None


def evaluate_source(
    source_id: str, events: Sequence[tuple[int, AuthorshipEvent]], registry: ReviewerRegistry
) -> SourceAuthorship:
    """Replay a source's records in log order; any violation invalidates the source."""
    valid: dict[int, AuthorshipEvent] = {}
    last = 0
    for seq, event in events:
        if seq <= last:
            return SourceAuthorship(source_id, False, "sequence_order", {}, frozenset())
        last = seq
        if event.source_id != source_id:
            continue
        reason = _problem(seq, event, valid, registry)
        if reason is not None:
            return SourceAuthorship(source_id, False, reason, {}, frozenset())
        if event.supersedes_seq is not None:
            del valid[event.supersedes_seq]
        valid[seq] = event
    authors = frozenset(a for r in valid.values() for a in r.authors)
    return SourceAuthorship(source_id, True, "", dict(valid), authors)


def status_for(
    section: ExtractedSection,
    events: Sequence[tuple[int, AuthorshipEvent]],
    registry: ReviewerRegistry,
) -> AuthorshipStatus:
    rules_sha = section.rules.rules_sha256
    src = evaluate_source(section.source_id, events, registry)
    if not src.valid:
        return AuthorshipStatus(section.source_id, rules_sha, False, frozenset(), src.reason)
    covering = [r for r in src.records.values() if r.rules_sha256 == rules_sha]
    if len(covering) != 1:
        reason = "no_record_for_rules_version" if not covering else "competing_record"
        return AuthorshipStatus(section.source_id, rules_sha, False, frozenset(), reason)
    return AuthorshipStatus(section.source_id, rules_sha, True, src.authors, "")


def not_established(section: ExtractedSection, reason: str) -> AuthorshipStatus:
    return AuthorshipStatus(
        section.source_id, section.rules.rules_sha256, False, frozenset(), reason
    )


# ---------------- log + head (shared mechanism: checkpointed_log) ----------------

read_head = cl.read_head
resolve_pending = cl.resolve_pending
HeadCheckpoint = cl.HeadCheckpoint


def init_authorship(log_path: Path, head_path: Path) -> None:
    """Create an empty log and head. Refuses if either exists. Not run for real yet."""
    cl.init_pair(log_path, head_path)


def load_authorship(log_path: Path, head_path: Path) -> list[tuple[int, AuthorshipEvent]]:
    """Verified (seq, event) pairs. Log and head fail closed together."""
    return [(r.seq, from_record(r)) for r in cl.load_pair(log_path, head_path)]


def authorship_status(
    section: ExtractedSection, log_path: Path, head_path: Path, registry: ReviewerRegistry
) -> AuthorshipStatus:
    """Fail-closed wrapper: any log/head problem means authorship is not established."""
    try:
        events = load_authorship(log_path, head_path)
    except AuthorshipError as exc:
        return not_established(section, exc.code)
    return status_for(section, events, registry)


def append_authorship(
    log_path: Path, head_path: Path, event: AuthorshipEvent, registry: ReviewerRegistry
) -> AuditRecord:
    """Validate and append one record with a write-ahead intent in the head checkpoint."""

    def check(records: tuple[AuditRecord, ...], seq: int) -> None:
        events = [(r.seq, from_record(r)) for r in records]
        source_events = [(s, e) for s, e in events if e.source_id == event.source_id]
        current = evaluate_source(event.source_id, source_events, registry)
        if not current.valid:
            raise AuthorshipError(
                "source_invalid", f"existing history is invalid ({current.reason})"
            )
        reason = _problem(seq, event, current.records, registry)
        if reason is not None:
            raise AuthorshipError(reason, "record refused")

    record_type, payload, when = to_payload(event)
    return cl.append_pair(log_path, head_path, record_type, payload, when, check)

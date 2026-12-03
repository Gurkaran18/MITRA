"""A hash-chained audit log paired with a mandatory committed head checkpoint.

Shared by the rule-authorship log and the section-review log, so both use the
same integrity rules (Step 4 resolution F, review CLI Phase 1.3.4):

* The head (``<name>.head.json``) holds ``count``/``last_sha256`` and an optional
  ``pending`` write-ahead intent. Canonical JSON only.
* Reads fail closed on a missing/invalid head, any ``pending`` marker, or any
  mismatch between head and log. A missing log or head is **never** recreated.
* Appends, under one lock covering both files: require head == log and no
  pending; write the intent (exact next count/hash); append via ``audit_log``;
  commit the head. Each step is an atomic file replacement.
* ``resolve_pending`` is explicit recovery: finalise only if the log equals the
  intent, clear only if the log still equals the committed head; else blocked.

Error messages carry codes and counts only, never record content.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from mitra.core.models.base import MitraModel
from mitra.ingestion.audit_log import (
    GENESIS,
    AuditLogError,
    AuditRecord,
    LogHead,
    PayloadValue,
    append_record,
    init_log,
    read_log,
    verify_log,
)
from mitra.ingestion.audit_log import _atomic_write as atomic_write
from mitra.ingestion.registry import Sha256


class CheckpointError(Exception):
    """Log/head problem. Messages never contain record content."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


class _Intent(MitraModel):
    count: int = Field(ge=1)
    last_sha256: Sha256


class HeadCheckpoint(MitraModel):
    schema_version: Literal[1] = 1
    count: int = Field(ge=0)
    last_sha256: Sha256
    pending: _Intent | None = None

    def committed(self) -> LogHead:
        return LogHead(count=self.count, last_sha256=self.last_sha256)


def encode_head(head: HeadCheckpoint) -> bytes:
    return (json.dumps(head.model_dump(mode="json"), sort_keys=True, indent=2) + "\n").encode()


def read_head(head_path: Path) -> HeadCheckpoint:
    try:
        raw = head_path.read_bytes()
    except FileNotFoundError:
        raise CheckpointError(
            "missing_head", "head checkpoint is missing; it is never rebuilt"
        ) from None
    except OSError:
        raise CheckpointError("unreadable_head", "head checkpoint cannot be read") from None
    try:
        head = HeadCheckpoint.model_validate(json.loads(raw))
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError):
        raise CheckpointError("invalid_head", "head checkpoint is not valid") from None
    if raw != encode_head(head):
        raise CheckpointError("invalid_head", "head checkpoint is not in canonical form")
    return head


@contextlib.contextmanager
def pair_lock(log_path: Path) -> Iterator[None]:
    """One lock covering the log and its head (separate from the audit log's own lock).

    Refuses when the log doesn't exist, so a missing log never causes any file
    (not even a lock file) to be created.
    """
    if not log_path.is_file():
        raise CheckpointError("missing_log", "log does not exist; it is never recreated")
    try:
        fd = os.open(
            log_path.with_name(f".{log_path.name}.pair.lock"), os.O_RDWR | os.O_CREAT, 0o644
        )
    except OSError:
        raise CheckpointError("unreadable_log", "log lock cannot be opened") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _load_locked(log_path: Path, head_path: Path) -> tuple[HeadCheckpoint, tuple[AuditRecord, ...]]:
    head = read_head(head_path)
    if head.pending is not None:
        raise CheckpointError("pending_write", "an interrupted write must be resolved explicitly")
    try:
        records = read_log(log_path, expected_head=head.committed())
    except AuditLogError as exc:
        raise CheckpointError("log_invalid", f"log failed verification ({exc.code})") from None
    if len(records) != head.count:
        raise CheckpointError("head_mismatch", "log and head checkpoint disagree")
    return head, records


def init_pair(log_path: Path, head_path: Path) -> None:
    """Create an empty log and head. Refuses if either exists."""
    if head_path.exists():
        raise CheckpointError("head_exists", "head checkpoint already exists")
    try:
        init_log(log_path)
    except AuditLogError as exc:
        raise CheckpointError("log_exists", f"log cannot be created ({exc.code})") from None
    with pair_lock(log_path):
        atomic_write(head_path, encode_head(HeadCheckpoint(count=0, last_sha256=GENESIS)))


def load_pair(log_path: Path, head_path: Path) -> tuple[AuditRecord, ...]:
    """Verified records. Log and head fail closed together."""
    with pair_lock(log_path):
        _, records = _load_locked(log_path, head_path)
    return records


def verify_pair(log_path: Path, head_path: Path) -> HeadCheckpoint:
    with pair_lock(log_path):
        head, _ = _load_locked(log_path, head_path)
    return head


Check = Callable[[tuple[AuditRecord, ...], int], None]


def append_pair(
    log_path: Path,
    head_path: Path,
    record_type: str,
    payload: dict[str, PayloadValue],
    recorded_at: datetime,
    check: Check,
) -> AuditRecord:
    """Verify, run ``check(records, next_seq)`` under the lock, then append with an intent."""
    with pair_lock(log_path):
        head, records = _load_locked(log_path, head_path)
        if records and recorded_at < records[-1].recorded_at:
            raise CheckpointError("out_of_order", "timestamp is earlier than the latest record")
        seq = head.count + 1
        check(records, seq)
        try:
            planned = AuditRecord(
                seq=seq,
                prev_record_sha256=head.last_sha256,
                record_type=record_type,
                recorded_at=recorded_at,
                payload=payload,
            )
        except ValidationError:
            raise CheckpointError("invalid_event", "record failed validation") from None
        planned_sha = hashlib.sha256(planned.canonical()).hexdigest()
        atomic_write(
            head_path,
            encode_head(
                head.model_copy(update={"pending": _Intent(count=seq, last_sha256=planned_sha)})
            ),
        )
        written = append_record(
            log_path, record_type, payload, recorded_at=recorded_at, expected_head=head.committed()
        )
        if written != planned:  # can't happen unless the log changed under the lock
            raise CheckpointError("append_mismatch", "written record differs from the intent")
        atomic_write(head_path, encode_head(HeadCheckpoint(count=seq, last_sha256=planned_sha)))
        return written


def resolve_pending(log_path: Path, head_path: Path) -> Literal["finalised", "cleared"]:
    """Explicit recovery after an interrupted append. Never rebuilds a missing head."""
    with pair_lock(log_path):
        head = read_head(head_path)
        if head.pending is None:
            raise CheckpointError("nothing_pending", "no interrupted write to resolve")
        try:
            log_head = verify_log(log_path)
        except AuditLogError as exc:
            raise CheckpointError("log_invalid", f"log failed verification ({exc.code})") from None
        intent = LogHead(count=head.pending.count, last_sha256=head.pending.last_sha256)
        if log_head == intent:
            atomic_write(
                head_path,
                encode_head(HeadCheckpoint(count=intent.count, last_sha256=intent.last_sha256)),
            )
            return "finalised"
        if log_head == head.committed():
            atomic_write(head_path, encode_head(head.model_copy(update={"pending": None})))
            return "cleared"
        raise CheckpointError(
            "head_mismatch", "log matches neither the committed head nor the intent"
        )

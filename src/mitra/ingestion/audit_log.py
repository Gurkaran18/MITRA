"""Append-only, SHA-256 hash-chained JSONL audit log (docs/review_workflow.md §4.1-4.2).

This is the storage foundation for review records and reveal events. It knows
nothing about reviews: each record is a small typed envelope with a flat
``payload`` of scalar values. Higher layers decide what goes in the payload and
must never put source text there.

Format: one canonical JSON object per line (sorted keys, compact separators,
UTF-8), each line ending in ``\\n``. Every record carries:

* ``seq``: 1, 2, 3, … with no gaps;
* ``prev_record_sha256``: SHA-256 of the previous line's exact bytes (without
  the newline); 64 zeros for the first record;
* ``record_type``, ``recorded_at`` (UTC) and ``payload``.

Guarantees:

* **Verify before every read and write.** ``read_log`` and ``append_record``
  re-check the whole file: canonical encoding, schema, sequence and chain.
  Any problem raises ``AuditLogError`` and nothing is returned or written.
* **Tamper evidence.** Editing, deleting, reordering, duplicating or inserting a
  line breaks the chain or the sequence. A partial final line (no trailing
  newline) is reported as ``truncated_tail``; nothing is repaired automatically.
* **Atomic appends.** Under an exclusive lock (a stable sidecar ``.<name>.lock``
  file, so the lock survives the file replacement) the verified content plus the new
  line is written to a temporary file in the same directory, flushed, fsynced
  and moved into place with ``os.replace``. A crash leaves either the old or the
  new file, never a half-written record.
* **Explicit creation.** ``init_log`` creates an empty log and refuses to
  overwrite. Reads and appends refuse a missing file, so a deleted log can't
  silently restart.

Limitation: a chain can't detect removal of whole records **from the end**, or
replacement of the entire file. Callers that need that pin the head
(``LogHead``: record count + last hash) externally, e.g. in Git history, and pass
it as ``expected_head``. Errors never contain record content.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final

from pydantic import Field, ValidationError, field_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.registry import Sha256

GENESIS: Final = "0" * 64
MAX_LINE_BYTES: Final = 16_384
MAX_RECORDS: Final = 1_000_000

RecordType = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
PayloadKey = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
PayloadValue = str | int | bool | None | tuple[str, ...]


class AuditRecord(MitraModel):
    seq: int = Field(ge=1)
    prev_record_sha256: Sha256
    record_type: RecordType
    recorded_at: datetime
    payload: dict[PayloadKey, PayloadValue] = Field(default_factory=dict, max_length=64)

    @field_validator("recorded_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(None):
            raise ValueError("recorded_at must be UTC")
        return value

    def canonical(self) -> bytes:
        data = self.model_dump(mode="json")
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )


class LogHead(MitraModel):
    count: int = Field(ge=0)
    last_sha256: Sha256  # GENESIS for an empty log


class AuditLogError(Exception):
    """The log is missing, corrupt or tampered with. Messages never contain record content."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


def _sha(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


# ---------------- verification ----------------


def _verify_bytes(raw: bytes) -> tuple[list[AuditRecord], LogHead]:
    if raw and not raw.endswith(b"\n"):
        raise AuditLogError("truncated_tail", "final record is incomplete (no trailing newline)")
    lines = raw.split(b"\n")[:-1] if raw else []
    if len(lines) > MAX_RECORDS:
        raise AuditLogError("too_many_records", f"{len(lines)} records")
    records: list[AuditRecord] = []
    prev = GENESIS
    for number, line in enumerate(lines, start=1):
        if not line:
            raise AuditLogError("blank_line", f"line {number} is empty")
        if len(line) > MAX_LINE_BYTES:
            raise AuditLogError("line_too_long", f"line {number} exceeds {MAX_LINE_BYTES} bytes")
        try:
            data = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AuditLogError("invalid_json", f"line {number} is not valid JSON") from None
        if not isinstance(data, dict):
            raise AuditLogError("invalid_record", f"line {number} is not an object")
        try:
            record = AuditRecord.model_validate(data)
        except ValidationError as exc:
            fields = sorted({".".join(map(str, e["loc"])) or "record" for e in exc.errors()})
            raise AuditLogError(
                "invalid_record", f"line {number} failed validation {fields}"
            ) from None
        if record.canonical() != line:
            raise AuditLogError("non_canonical", f"line {number} is not in canonical form")
        if record.seq != number:
            raise AuditLogError("sequence_break", f"line {number} has seq {record.seq}")
        if record.prev_record_sha256 != prev:
            raise AuditLogError("chain_break", f"line {number} does not chain to line {number - 1}")
        records.append(record)
        prev = _sha(line)
    return records, LogHead(count=len(records), last_sha256=prev)


def _lock_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.lock")


@contextlib.contextmanager
def _locked(path: Path, *, exclusive: bool) -> Iterator[bytes]:
    """Hold a lock on a stable sidecar file (survives os.replace), then read the log."""
    try:
        lock_fd = os.open(_lock_path(path), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        raise AuditLogError("unreadable_log", "audit log lock cannot be opened") from None
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise AuditLogError(
                "missing_log", "audit log does not exist; create it with init_log"
            ) from None
        except OSError:
            raise AuditLogError("unreadable_log", "audit log cannot be read") from None
        yield raw
    finally:
        os.close(lock_fd)  # closing releases the lock


def _verified(raw: bytes, expected_head: LogHead | None) -> tuple[list[AuditRecord], LogHead]:
    records, head = _verify_bytes(raw)
    if expected_head is not None:
        if head.count < expected_head.count:
            raise AuditLogError(
                "head_mismatch",
                f"log has {head.count} records, pinned head has {expected_head.count}",
            )
        pinned = (
            GENESIS if expected_head.count == 0 else _sha(raw.split(b"\n")[expected_head.count - 1])
        )
        if pinned != expected_head.last_sha256:
            raise AuditLogError("head_mismatch", "pinned head is no longer part of the chain")
    return records, head


# ---------------- public API ----------------


def init_log(path: Path) -> LogHead:
    """Create an empty log. Refuses to overwrite an existing file."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise AuditLogError("log_exists", "audit log already exists") from None
    except OSError:
        raise AuditLogError("unwritable_log", "audit log cannot be created") from None
    os.close(fd)
    _fsync_dir(path.parent)
    return LogHead(count=0, last_sha256=GENESIS)


def read_log(path: Path, *, expected_head: LogHead | None = None) -> tuple[AuditRecord, ...]:
    """Return all records after verifying the whole log (and the pinned head, if given)."""
    with _locked(path, exclusive=False) as raw:
        records, _ = _verified(raw, expected_head)
    return tuple(records)


def verify_log(path: Path, *, expected_head: LogHead | None = None) -> LogHead:
    """Verify the whole log and return its current head."""
    with _locked(path, exclusive=False) as raw:
        _, head = _verified(raw, expected_head)
    return head


def append_record(
    path: Path,
    record_type: str,
    payload: dict[str, PayloadValue],
    *,
    recorded_at: datetime,
    expected_head: LogHead | None = None,
) -> AuditRecord:
    """Verify the log, then atomically append one chained record."""
    with _locked(path, exclusive=True) as raw:
        _, head = _verified(raw, expected_head)
        try:
            record = AuditRecord(
                seq=head.count + 1,
                prev_record_sha256=head.last_sha256,
                record_type=record_type,
                recorded_at=recorded_at,
                payload=payload,
            )
        except ValidationError as exc:
            fields = sorted({".".join(map(str, e["loc"])) or "record" for e in exc.errors()})
            raise AuditLogError(
                "invalid_record", f"new record failed validation {fields}"
            ) from None
        line = record.canonical()
        if len(line) > MAX_LINE_BYTES:
            raise AuditLogError("line_too_long", f"new record exceeds {MAX_LINE_BYTES} bytes")
        _atomic_write(path, raw + line + b"\n")
    return record


def _atomic_write(path: Path, content: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _fsync_dir(path.parent)


def _fsync_dir(directory: Path) -> None:
    with contextlib.suppress(OSError):
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

"""Append-only hash-chained audit log: integrity, tamper detection, atomicity (synthetic data)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from mitra.ingestion import audit_log
from mitra.ingestion.audit_log import (
    GENESIS,
    AuditLogError,
    LogHead,
    append_record,
    init_log,
    read_log,
    verify_log,
)

T0 = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


def fresh(tmp_path: Path, n: int = 3) -> Path:
    path = tmp_path / "audit.jsonl"
    init_log(path)
    for i in range(n):
        append_record(
            path,
            "test_event",
            {"index": i, "label": f"placeholder-{i}"},
            recorded_at=T0 + timedelta(seconds=i),
        )
    return path


def lines(path: Path) -> list[bytes]:
    return path.read_bytes().split(b"\n")[:-1]


def put(path: Path, rows: list[bytes], *, trailing: bool = True) -> None:
    path.write_bytes(b"\n".join(rows) + (b"\n" if trailing and rows else b""))


def code(path: Path, **kw: Any) -> str:
    with pytest.raises(AuditLogError) as info:
        read_log(path, **kw)
    return info.value.code


# ---------------- creation and chaining ----------------


class TestChain:
    def test_init_creates_empty_log(self, tmp_path: Path) -> None:
        path = tmp_path / "audit.jsonl"
        assert init_log(path) == LogHead(count=0, last_sha256=GENESIS)
        assert path.read_bytes() == b""
        assert read_log(path) == ()

    def test_init_refuses_overwrite(self, tmp_path: Path) -> None:
        path = fresh(tmp_path, 1)
        before = path.read_bytes()
        with pytest.raises(AuditLogError, match="log_exists"):
            init_log(path)
        assert path.read_bytes() == before

    def test_records_are_chained_and_sequenced(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        records = read_log(path)
        assert [r.seq for r in records] == [1, 2, 3]
        assert records[0].prev_record_sha256 == GENESIS
        raw = lines(path)
        for prev_line, record in zip(raw, records[1:], strict=False):
            assert record.prev_record_sha256 == hashlib.sha256(prev_line).hexdigest()

    def test_canonical_lines(self, tmp_path: Path) -> None:
        for line in lines(fresh(tmp_path)):
            data = json.loads(line)
            assert (
                line
                == json.dumps(
                    data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode()
            )

    def test_head(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        head = verify_log(path)
        assert head.count == 3
        assert head.last_sha256 == hashlib.sha256(lines(path)[-1]).hexdigest()

    def test_append_returns_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path, 0)
        rec = append_record(path, "test_event", {"tags": ("a", "b")}, recorded_at=T0)
        assert rec.seq == 1
        assert read_log(path) == (rec,)


# ---------------- tamper detection ----------------


class TestTamper:
    def test_modified_middle_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        rows[1] = rows[1].replace(b"placeholder-1", b"placeholder-X")
        put(path, rows)
        assert code(path) == "chain_break"

    def test_modified_whitespace_is_non_canonical(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        rows[2] = rows[2].replace(b'":', b'": ', 1)
        put(path, rows)
        assert code(path) == "non_canonical"

    def test_deleted_middle_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        del rows[1]
        put(path, rows)
        assert code(path) == "sequence_break"

    def test_deleted_first_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        put(path, lines(path)[1:])
        assert code(path) == "sequence_break"

    def test_reordered_records(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        rows[1], rows[2] = rows[2], rows[1]
        put(path, rows)
        assert code(path) == "sequence_break"

    def test_duplicated_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        put(path, [*rows, rows[-1]])
        assert code(path) == "sequence_break"

    def test_resequenced_forgery_breaks_chain(self, tmp_path: Path) -> None:
        """Deleting a record and renumbering the rest still breaks the hash chain."""
        path = fresh(tmp_path)
        rows = [json.loads(r) for r in lines(path)]
        del rows[1]
        rows[1]["seq"] = 2
        put(path, [json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in rows])
        assert code(path) == "chain_break"

    def test_inserted_record(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        fake = json.loads(rows[0])
        fake["payload"] = {"label": "inserted"}
        rows.insert(1, json.dumps(fake, sort_keys=True, separators=(",", ":")).encode())
        put(path, rows)
        assert code(path) in {"sequence_break", "chain_break"}

    def test_truncated_tail(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        raw = path.read_bytes()
        path.write_bytes(raw[:-10])
        assert code(path) == "truncated_tail"

    def test_missing_trailing_newline(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        path.write_bytes(path.read_bytes()[:-1])
        assert code(path) == "truncated_tail"

    def test_blank_line(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        put(path, [rows[0], b"", *rows[1:]])
        assert code(path) == "blank_line"

    @pytest.mark.parametrize(
        ("garbage", "expected"),
        [
            (b"not json", "invalid_json"),
            (b"[1,2]", "invalid_record"),
            (b"\xff\xfe", "invalid_json"),
        ],
    )
    def test_garbage_line(self, tmp_path: Path, garbage: bytes, expected: str) -> None:
        path = fresh(tmp_path)
        put(path, [*lines(path), garbage])
        assert code(path) == expected

    def test_schema_violation(self, tmp_path: Path) -> None:
        path = fresh(tmp_path, 1)
        row = json.loads(lines(path)[0])
        row["extra"] = 1
        put(path, [json.dumps(row, sort_keys=True, separators=(",", ":")).encode()])
        assert code(path) == "invalid_record"

    def test_oversized_line(self, tmp_path: Path) -> None:
        path = fresh(tmp_path, 0)
        path.write_bytes(b"x" * (audit_log.MAX_LINE_BYTES + 1) + b"\n")
        assert code(path) == "line_too_long"

    def test_missing_log_is_not_an_empty_log(self, tmp_path: Path) -> None:
        assert code(tmp_path / "absent.jsonl") == "missing_log"
        with pytest.raises(AuditLogError, match="missing_log"):
            append_record(tmp_path / "absent.jsonl", "test_event", {}, recorded_at=T0)
        assert not (tmp_path / "absent.jsonl").exists()


# ---------------- pinned head (tail truncation / whole-file replacement) ----------------


class TestPinnedHead:
    def test_tail_record_removal_detected_only_with_pinned_head(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        head = verify_log(path)
        put(path, lines(path)[:-1])  # whole final record removed: chain alone can't see it
        assert len(read_log(path)) == 2
        assert code(path, expected_head=head) == "head_mismatch"

    def test_replaced_file_detected_with_pinned_head(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        head = verify_log(path)
        path.unlink()
        init_log(path)
        for i in range(4):
            append_record(path, "test_event", {"index": i}, recorded_at=T0)
        assert code(path, expected_head=head) == "head_mismatch"

    def test_pinned_head_allows_later_appends(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        head = verify_log(path)
        append_record(path, "test_event", {"index": 9}, recorded_at=T0, expected_head=head)
        assert len(read_log(path, expected_head=head)) == 4

    def test_empty_pinned_head(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        assert len(read_log(path, expected_head=LogHead(count=0, last_sha256=GENESIS))) == 3
        bad = LogHead(count=0, last_sha256="f" * 64)
        assert code(path, expected_head=bad) == "head_mismatch"


# ---------------- writes fail closed ----------------


class TestWritesFailClosed:
    def test_append_refuses_tampered_log_and_writes_nothing(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        rows[0] = rows[0].replace(b"placeholder-0", b"placeholder-Z")
        put(path, rows)
        before = path.read_bytes()
        with pytest.raises(AuditLogError, match="chain_break"):
            append_record(path, "test_event", {}, recorded_at=T0)
        assert path.read_bytes() == before

    def test_append_refuses_truncated_tail(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        path.write_bytes(path.read_bytes()[:-5])
        before = path.read_bytes()
        with pytest.raises(AuditLogError, match="truncated_tail"):
            append_record(path, "test_event", {}, recorded_at=T0)
        assert path.read_bytes() == before  # never auto-repaired

    @pytest.mark.parametrize(
        ("record_type", "payload", "when"),
        [
            ("Bad Type", {}, T0),
            ("test_event", {"Bad-Key": 1}, T0),
            ("test_event", {"nested": {"a": 1}}, T0),
            ("test_event", {"f": 1.5}, T0),
            ("test_event", {}, datetime(2026, 11, 26, 12, 0)),  # naive
            ("test_event", {}, datetime(2026, 11, 26, 12, 0, tzinfo=timezone(timedelta(hours=1)))),
        ],
    )
    def test_invalid_new_record_rejected(
        self, tmp_path: Path, record_type: str, payload: dict[str, Any], when: datetime
    ) -> None:
        path = fresh(tmp_path, 1)
        before = path.read_bytes()
        with pytest.raises(AuditLogError, match="invalid_record"):
            append_record(path, record_type, payload, recorded_at=when)
        assert path.read_bytes() == before

    def test_oversized_new_record_rejected(self, tmp_path: Path) -> None:
        path = fresh(tmp_path, 1)
        before = path.read_bytes()
        with pytest.raises(AuditLogError, match="line_too_long"):
            append_record(
                path, "test_event", {"big": "x" * audit_log.MAX_LINE_BYTES}, recorded_at=T0
            )
        assert path.read_bytes() == before

    def test_crash_during_write_leaves_old_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = fresh(tmp_path)
        before = path.read_bytes()

        def boom(src: Any, dst: Any) -> None:
            raise OSError("simulated crash before rename")

        monkeypatch.setattr(audit_log.os, "replace", boom)
        with pytest.raises(OSError, match="simulated"):
            append_record(path, "test_event", {}, recorded_at=T0)
        assert path.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []
        monkeypatch.undo()
        assert len(read_log(path)) == 3

    def test_errors_never_contain_record_content(self, tmp_path: Path) -> None:
        path = fresh(tmp_path)
        rows = lines(path)
        rows[1] = rows[1].replace(b"placeholder-1", b"SECRET-CONTENT")
        put(path, rows)
        with pytest.raises(AuditLogError) as info:
            read_log(path)
        assert "SECRET" not in str(info.value)
        assert "placeholder" not in str(info.value)


# ---------------- concurrency ----------------


def _worker(path_str: str, worker: int, n: int) -> None:
    for i in range(n):
        append_record(Path(path_str), "test_event", {"worker": worker, "index": i}, recorded_at=T0)


def test_concurrent_appends_keep_a_valid_chain(tmp_path: Path) -> None:
    path = fresh(tmp_path, 0)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(str(path), w, 10)) for w in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    records = read_log(path)
    assert len(records) == 40
    assert sorted((r.payload["worker"], r.payload["index"]) for r in records) == [
        (w, i) for w in range(4) for i in range(10)
    ]
    assert os.stat(path).st_mode & 0o777 == 0o644

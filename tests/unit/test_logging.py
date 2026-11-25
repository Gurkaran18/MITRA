"""Logs must never contain raw user text or personal details (ARCHITECTURE.md §13.1)."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from typing import Any

import pytest

from mitra.observability.logging import (
    bind_request_context,
    clear_request_context,
    configure_logging,
    get_logger,
    scrub_text,
)

SECRET_MESSAGE = "I have been feeling hopeless since my breakup with Priya"


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    stream = io.StringIO()
    configure_logging("DEBUG", json=True, stream=stream)
    yield stream
    clear_request_context()


def records(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


def test_output_is_json_with_standard_fields(log_stream: io.StringIO) -> None:
    get_logger().info("turn_started", node="emotion")
    (rec,) = records(log_stream)
    assert rec["event"] == "turn_started"
    assert rec["level"] == "info"
    assert rec["node"] == "emotion"
    assert "timestamp" in rec


@pytest.mark.parametrize("key", ["message", "text", "prompt", "response", "query", "history"])
def test_sensitive_keys_are_redacted(log_stream: io.StringIO, key: str) -> None:
    get_logger().info("node_finished", **{key: SECRET_MESSAGE})
    raw = log_stream.getvalue()
    assert "hopeless" not in raw
    assert "Priya" not in raw
    assert records(log_stream)[0][key] == f"[REDACTED len={len(SECRET_MESSAGE)}]"


def test_nested_sensitive_values_are_redacted(log_stream: io.StringIO) -> None:
    get_logger().info(
        "state_snapshot",
        state={"user_input": {"message": SECRET_MESSAGE}},
        items=[{"text": SECRET_MESSAGE}],
    )
    assert "hopeless" not in log_stream.getvalue()


def test_bound_context_is_redacted(log_stream: io.StringIO) -> None:
    get_logger(message=SECRET_MESSAGE).info("bound")
    assert "hopeless" not in log_stream.getvalue()


def test_pii_patterns_scrubbed_everywhere(log_stream: io.StringIO) -> None:
    get_logger().warning(
        "contact a.user@example.com or +91 98765 43210",
        note="see https://example.com/private?id=1",
    )
    raw = log_stream.getvalue()
    for leaked in ("a.user@example.com", "98765", "example.com/private"):
        assert leaked not in raw
    rec = records(log_stream)[0]
    assert "[EMAIL]" in rec["event"]
    assert "[PHONE]" in rec["event"]
    assert rec["note"] == "see [URL]"


def test_exception_message_is_not_logged(log_stream: io.StringIO) -> None:
    try:
        raise ValueError(SECRET_MESSAGE)
    except ValueError:
        get_logger().exception("node_failed", node="emotion")
    raw = log_stream.getvalue()
    assert "hopeless" not in raw
    rec = records(log_stream)[0]
    assert rec["exc_type"] == "ValueError"
    assert "test_exception_message_is_not_logged" in rec["stack"]


def test_request_context_ids_are_attached(log_stream: io.StringIO) -> None:
    bind_request_context(request_id="r-1", session_id="s-1")
    get_logger().info("turn_started")
    rec = records(log_stream)[0]
    assert rec["request_id"] == "r-1"
    assert rec["session_id"] == "s-1"


def test_level_filtering() -> None:
    stream = io.StringIO()
    configure_logging("WARNING", stream=stream)
    get_logger().info("hidden")
    get_logger().warning("shown")
    assert [r["event"] for r in records(stream)] == ["shown"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("mail me at x.y+z@mail.co.in", "mail me at [EMAIL]"),
        ("call 9876543210", "call [PHONE]"),
        ("no pii here, score 0.93 in 12 ms", "no pii here, score 0.93 in 12 ms"),
    ],
)
def test_scrub_text(raw: str, expected: str) -> None:
    assert scrub_text(raw) == expected


# ---------------- regression: timestamps were masked as [PHONE] (Phase 1.2) ----------------


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-25T10:20:30Z",
        "2026-11-25T10:20:30.947200Z",
        "2026-11-25T10:20:30+05:30",
        "2026-11-25",
        "25/11/2026",
        "2026-11-25 10:20:30",
        "on 2026-11-25 at 10:20",
        "version 2.14.4",
        "pydantic==2.14.4",
        "build 10.0.19045.2",
        "latency 1234.56 ms",
        "epoch_ms 1795600597537",
        "id 12345678901234567890",
        "sha 017b39f139fa18529047fccd2695b30baa29f29c97720b5b214ea4468db172c1",
        "uuid 123e4567-e89b-12d3-a456-426614174000",
        "size_bytes=614622 records=6",
        "score 0.93 in 12 ms",
    ],
)
def test_non_phone_numbers_are_not_masked(value: str) -> None:
    assert scrub_text(value) == value


@pytest.mark.parametrize(
    "phone",
    [
        "9876543210",
        "+91 98765 43210",
        "+919876543210",
        "098765 43210",
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
        "+1 (555) 123-4567",
        "+44 20 7946 0958",
        "01.23.45.67.89",
        "919876543210",
    ],
)
def test_real_phone_numbers_are_masked(phone: str) -> None:
    scrubbed = scrub_text(f"call me on {phone} please")
    assert scrubbed == "call me on [PHONE] please"


def test_phone_at_end_of_sentence_is_masked() -> None:
    assert scrub_text("My number is 9876543210.") == "My number is [PHONE]."


def test_phone_next_to_date_is_still_masked() -> None:
    assert scrub_text("2026-11-25 9876543210") == "2026-11-25 [PHONE]"


def test_timestamp_field_is_preserved(log_stream: io.StringIO) -> None:
    get_logger().info("acquired", size_bytes=614622)
    rec = records(log_stream)[0]
    assert "PHONE" not in rec["timestamp"]
    assert rec["timestamp"].startswith("20")
    assert rec["timestamp"].endswith("Z")
    assert rec["size_bytes"] == 614622


def test_timestamp_key_cannot_smuggle_pii() -> None:
    from mitra.observability.logging import redact_sensitive

    out = redact_sensitive(None, "info", {"timestamp": "call 9876543210", "event": "x"})
    assert out["timestamp"] == "call [PHONE]"
    kept = redact_sensitive(None, "info", {"timestamp": "2026-11-25T10:20:30Z", "event": "x"})
    assert kept["timestamp"] == "2026-11-25T10:20:30Z"


def test_dates_in_fields_are_kept(log_stream: io.StringIO) -> None:
    get_logger().info("review", checked_at="2026-11-25", retrieved_at="2026-11-25T10:20:25Z")
    rec = records(log_stream)[0]
    assert rec["checked_at"] == "2026-11-25"
    assert rec["retrieved_at"] == "2026-11-25T10:20:25Z"


def test_emails_and_urls_still_masked(log_stream: io.StringIO) -> None:
    get_logger().info(
        "contact", who="jane.doe+x@mail.example.org", link="https://example.com/a?b=1"
    )
    rec = records(log_stream)[0]
    assert rec["who"] == "[EMAIL]"
    assert rec["link"] == "[URL]"


def test_nested_structures_scrubbed_but_dates_kept(log_stream: io.StringIO) -> None:
    get_logger().info(
        "nested",
        meta={
            "when": "2026-11-25",
            "contact": {"phone": "+91 98765 43210", "note": SECRET_MESSAGE},
        },
        items=[{"ts": "2026-11-25T10:20:30Z"}, "reach me at 555-123-4567"],
    )
    raw = log_stream.getvalue()
    rec = records(log_stream)[0]
    assert rec["meta"]["when"] == "2026-11-25"
    assert rec["meta"]["contact"]["phone"] == "[PHONE]"
    assert rec["items"][0]["ts"] == "2026-11-25T10:20:30Z"
    assert rec["items"][1] == "reach me at [PHONE]"
    assert "98765" not in raw


def test_exception_logging_keeps_timestamp_and_hides_message(log_stream: io.StringIO) -> None:
    try:
        raise RuntimeError(f"user said {SECRET_MESSAGE}, phone 9876543210")
    except RuntimeError:
        get_logger().exception("node_failed", node="emotion")
    raw = log_stream.getvalue()
    rec = records(log_stream)[0]
    assert "hopeless" not in raw
    assert "9876543210" not in raw
    assert rec["exc_type"] == "RuntimeError"
    assert "PHONE" not in rec["timestamp"]


def test_raw_user_message_still_redacted_with_dates_present(log_stream: io.StringIO) -> None:
    get_logger().info("turn", message=SECRET_MESSAGE, at="2026-11-25T10:20:30Z")
    rec = records(log_stream)[0]
    assert rec["message"] == f"[REDACTED len={len(SECRET_MESSAGE)}]"
    assert rec["at"] == "2026-11-25T10:20:30Z"

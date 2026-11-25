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

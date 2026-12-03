"""Structured JSON logging that never records user text (ARCHITECTURE.md §13.1).

Three layers of protection:

1. **Key denylist:** values under keys such as ``message``, ``text``, ``prompt``
   or ``response`` are replaced with ``[REDACTED len=N]``. Logs refer to text by
   length only.
2. **Pattern scrubbing:** emails, phone numbers and URLs inside any remaining
   string value (including the event name) are masked.
3. **Exceptions:** only the exception type and stack frames are logged, never
   ``str(exc)``, because exception messages often contain the input that caused
   them.

Convention: never interpolate user text into the event name. Log IDs and
lengths instead. The key denylist is a safety net, not a licence.
"""

from __future__ import annotations

import logging
import re
import sys
import traceback
from collections.abc import Mapping
from typing import Any, Final, TextIO, cast

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "message",
        "messages",
        "text",
        "content",
        "user_message",
        "user_input",
        "prompt",
        "system_prompt",
        "completion",
        "response",
        "reply",
        "draft",
        "history",
        "query",
        "retrieval_query",
        "chunk_text",
        "reflection",
        "password",
        "api_key",
        "authorization",
        "token",
    }
)

_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"https?://\S+"), "[URL]"),
)

# Phone numbers: find digit runs that *could* be phone numbers, then validate each
# candidate (see _is_phone). A single regex can't tell "2026-11-25 10" from
# "98765 43210", which is what caused timestamps to be masked as [PHONE].
_PHONE_CANDIDATE: Final = re.compile(
    r"(?<![\w:/])(?<!\d[.-])"  # not glued to a word, time, path, or a preceding number
    r"\+?\(?\d[\d\s().-]*\d"
    r"(?![\w:/])(?![.-]\d)"  # not glued to a word, time, path, or a following number
)
# yyyy-mm-dd / yyyy/mm/dd / yyyy.mm.dd and dd-mm-yyyy / dd/mm/yyyy / dd.mm.yyyy
_DATE: Final = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}")
_ISO_TIMESTAMP: Final = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$"
)
_MIN_PHONE_DIGITS: Final = 10
_MAX_PHONE_DIGITS: Final = 15  # E.164 maximum
_MAX_UNSEPARATED_DIGITS: Final = 12  # longer bare digit runs are IDs (e.g. epoch ms)

_LEVELS: Final[Mapping[str, int]] = logging.getLevelNamesMapping()


def _is_phone(candidate: str) -> bool:
    digits = sum(ch.isdigit() for ch in candidate)
    if not _MIN_PHONE_DIGITS <= digits <= _MAX_PHONE_DIGITS:
        return False
    # Version-like: digits and dots only, with a single-digit group (2.14.4, 10.0.19045.2)
    if re.fullmatch(r"[\d.]+", candidate) and any(len(g) == 1 for g in candidate.split(".")):
        return False
    separated = bool(re.search(r"[\s().-]", candidate))
    return separated or candidate.startswith("+") or digits <= _MAX_UNSEPARATED_DIGITS


def _scrub_phones(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        candidate = match.group(0)
        date = _DATE.search(candidate)
        if date:
            # Keep the date; still check the text on either side of it.
            before, after = candidate[: date.start()], candidate[date.end() :]
            return _scrub_phones(before) + date.group(0) + _scrub_phones(after)
        return "[PHONE]" if _is_phone(candidate.strip()) else candidate

    return _PHONE_CANDIDATE.sub(replace, value)


def contains_phone_number(value: str) -> bool:
    """True if ``value`` contains a validated phone-number candidate (same rules as redaction)."""
    marker = "[PHONE]"
    return _scrub_phones(value).count(marker) > value.count(marker)


def scrub_text(value: str) -> str:
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    return _scrub_phones(value)


def _redact_value(key: str, value: Any) -> Any:
    if key.lower() in SENSITIVE_KEYS:
        size = len(value) if isinstance(value, str | list | tuple | dict) else None
        return "[REDACTED]" if size is None else f"[REDACTED len={size}]"
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, Mapping):
        return {k: _redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redact_value("", v) for v in value]
    return value


def redact_sensitive(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """structlog processor: apply the denylist and pattern scrubbing to every field.

    The top-level ``timestamp`` added by structlog's TimeStamper is kept as-is,
    but only when it really is an ISO 8601 timestamp, so the key can't be used
    to smuggle other text past the scrubber.
    """
    redacted: EventDict = {}
    for key, value in event_dict.items():
        if key == "timestamp" and isinstance(value, str) and _ISO_TIMESTAMP.match(value):
            redacted[key] = value
        else:
            redacted[key] = _redact_value(key, value)
    return redacted


def safe_exception_info(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """structlog processor: log exception type + frames, never the exception message."""
    exc_info = event_dict.pop("exc_info", None)
    if not exc_info:
        return event_dict
    if exc_info is True:
        exc_info = sys.exc_info()
    elif isinstance(exc_info, BaseException):
        exc_info = (type(exc_info), exc_info, exc_info.__traceback__)
    exc_type, _exc, tb = cast("tuple[type[BaseException] | None, Any, Any]", exc_info)
    if exc_type is not None:
        event_dict["exc_type"] = exc_type.__name__
        event_dict["stack"] = "".join(traceback.format_tb(tb)) if tb is not None else ""
    return event_dict


def configure_logging(
    level: str = "INFO",
    *,
    json: bool = True,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog. Call once at process start (and in tests with a stream)."""
    processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        safe_exception_info,
        redact_sensitive,  # runs last before rendering, so it sees every field
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(colors=False),
    ]
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(_LEVELS[level.upper()]),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stdout),
        cache_logger_on_first_use=False,
    )


def get_logger(**initial: Any) -> structlog.typing.FilteringBoundLogger:
    logger = structlog.get_logger()
    bound = logger.bind(**initial) if initial else logger
    return cast("structlog.typing.FilteringBoundLogger", bound)


def bind_request_context(**ids: str) -> None:
    """Attach request-scoped IDs (request_id, session_id, node) to every log line."""
    structlog.contextvars.bind_contextvars(**ids)


def clear_request_context() -> None:
    structlog.contextvars.clear_contextvars()


__all__ = [
    "SENSITIVE_KEYS",
    "bind_request_context",
    "clear_request_context",
    "configure_logging",
    "get_logger",
    "redact_sensitive",
    "safe_exception_info",
    "scrub_text",
]

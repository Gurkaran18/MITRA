"""Provider-agnostic structured generation with timeouts, retries and usage tracking.

Uses the existing ``core.protocols.LLMClient`` interface, so any provider adapter plugs in
without touching agents. Guarantees:

* the call runs under a hard deadline (``timeout_s``). The adapter should also pass the same
  timeout to its HTTP client so an abandoned call actually stops; a timed-out call is **never
  retried**, because the abandoned request may still complete and bill (no duplicate calls);
* only *transient* provider errors (rate limit, overload, 5xx, connection) are retried, at most
  ``max_retries`` times, with exponential backoff and jitter. Refusals, truncation, invalid
  JSON and schema failures are not retried: the same prompt tends to fail the same way, and
  each attempt costs money;
* *configuration* errors (authentication, permission, unknown model, bad request) open a
  process-wide circuit on the ledger: later calls return ``None`` at once without contacting
  the provider until the process restarts;
* the result must validate against the requested Pydantic schema (``extra="forbid"`` via
  ``MitraModel``) locally, whatever the provider claims to enforce;
* on failure the function returns ``None`` so the caller falls back to its deterministic
  implementation; provider errors never reach the graph;
* ``UsageLedger`` records calls, tokens, cost, latency and failure *types* only, including the
  billed usage of failed calls when the adapter reports it. Prompts, messages and outputs are
  never logged or stored.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final, TypeVar

from pydantic import BaseModel, Field, ValidationError

from mitra.core.models.base import MitraModel
from mitra.core.protocols import LLMClient, LLMUsage
from mitra.observability.logging import get_logger

ModelT = TypeVar("ModelT", bound=BaseModel)
log = get_logger(component="llm")


class LLMSettings(MitraModel):
    timeout_s: float = Field(default=8.0, gt=0, le=60)
    max_retries: int = Field(default=1, ge=0, le=3)
    backoff_s: float = Field(default=0.5, ge=0, le=10)  # first retry delay; doubles, +jitter


# Matched by exception class name so this module stays provider-agnostic.
RETRYABLE: Final = frozenset(
    {
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
        "ServiceUnavailableError",
        "APIConnectionError",
        "ConnectionError",
    }
)
FATAL: Final = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BadRequestError",
        "CredentialsError",
        "UnprocessableEntityError",
    }
)
MAX_BACKOFF_S: Final = 4.0


@dataclass
class UsageLedger:
    """Thread-safe running totals. Numbers and type names only."""

    calls: int = 0
    successes: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    failures: Counter[str] = field(default_factory=Counter)
    rejections: Counter[str] = field(default_factory=Counter)  # guardrail reason codes
    circuit_open: bool = False  # set after a configuration error; calls are skipped
    skipped: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, usage: LLMUsage | None, *, failure: str | None = None) -> None:
        with self._lock:
            self.calls += 1
            if usage is not None:
                self.tokens_in += usage.tokens_in
                self.tokens_out += usage.tokens_out
                self.cost_usd += usage.cost_usd
                self.latency_ms += usage.latency_ms
            if failure is None:
                self.successes += 1
            else:
                self.failures[failure] += 1

    def open_circuit(self) -> None:
        with self._lock:
            self.circuit_open = True

    def reject(self, reason: str) -> None:
        with self._lock:
            self.rejections[reason] += 1

    def skip(self) -> None:
        with self._lock:
            self.skipped += 1

    def snapshot(self) -> dict[str, Any]:
        """Consistent copy of the counters (taken under the lock)."""
        with self._lock:
            return {
                "calls": self.calls,
                "successes": self.successes,
                "skipped": self.skipped,
                "failures": dict(self.failures),
                "rejections": dict(self.rejections),
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "cost_usd": round(self.cost_usd, 6),
                "circuit_open": self.circuit_open,
            }


_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="llm")


# Absolute (time.monotonic) deadline for every LLM call in the current turn. The API sets it
# inside the worker thread that runs the graph, so a turn the API has already abandoned (504)
# stops making paid calls instead of finishing in the background.
_TURN_DEADLINE: ContextVar[float | None] = ContextVar("llm_turn_deadline", default=None)
MIN_CALL_S: Final = 0.25


@contextlib.contextmanager
def turn_deadline(seconds: float) -> Iterator[None]:
    token = _TURN_DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _TURN_DEADLINE.reset(token)


def _remaining() -> float | None:
    deadline = _TURN_DEADLINE.get()
    return None if deadline is None else deadline - time.monotonic()


def _usage_of(exc: BaseException) -> LLMUsage | None:
    """Billed usage an adapter attached to a failure (e.g. a refusal), if any."""
    usage = getattr(exc, "usage", None)
    return usage if isinstance(usage, LLMUsage) else None


def _code_of(exc: BaseException) -> str:
    code = getattr(exc, "code", None)  # LLMProviderError codes: refusal, truncated, ...
    return code if isinstance(code, str) and code.isidentifier() else type(exc).__name__


def generate_structured(
    client: LLMClient,
    *,
    schema: type[ModelT],
    system_prompt: str,
    messages: Sequence[Mapping[str, str]],
    prompt_id: str,
    prompt_version: str,
    settings: LLMSettings,
    ledger: UsageLedger,
    sleep: Callable[[float], None] = time.sleep,
) -> ModelT | None:
    """Return a validated ``schema`` instance, or ``None`` (see the module docstring)."""
    if ledger.circuit_open:
        ledger.skip()
        return None
    for attempt in range(settings.max_retries + 1):
        remaining = _remaining()
        if remaining is not None and remaining < MIN_CALL_S:
            ledger.skip()
            log.warning("llm_call_skipped", prompt_id=prompt_id, reason="turn_deadline")
            return None
        timeout = settings.timeout_s if remaining is None else min(settings.timeout_s, remaining)
        start = time.perf_counter()
        future = _POOL.submit(
            client.generate_structured,
            system_prompt=system_prompt,
            messages=messages,
            schema=schema,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
        )
        failure: str
        usage: LLMUsage | None = None
        retryable = False
        try:
            result, call_usage = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()  # no-op once running; the adapter's own timeout ends the request
            failure = "Timeout"
        except ValidationError:
            failure = "SchemaValidation"
        except Exception as exc:  # provider SDK errors; type name / code only
            failure = _code_of(exc)
            usage = _usage_of(exc)
            retryable = type(exc).__name__ in RETRYABLE
            if type(exc).__name__ in FATAL:
                ledger.open_circuit()
        else:
            usage = call_usage
            try:
                validated = schema.model_validate(
                    result.model_dump() if isinstance(result, BaseModel) else result
                )
            except ValidationError:
                failure = "SchemaValidation"
            else:
                ledger.record(call_usage)
                log.info(
                    "llm_call",
                    prompt_id=prompt_id,
                    prompt_version=prompt_version,
                    attempt=attempt,
                    tokens_in=call_usage.tokens_in,
                    tokens_out=call_usage.tokens_out,
                    cost_usd=call_usage.cost_usd,
                    ms=round((time.perf_counter() - start) * 1000, 1),
                )
                return validated
        ledger.record(usage, failure=failure)
        log.warning("llm_call_failed", prompt_id=prompt_id, attempt=attempt, error=failure)
        if not retryable or attempt == settings.max_retries or ledger.circuit_open:
            return None
        delay = min(MAX_BACKOFF_S, settings.backoff_s * 2**attempt)
        sleep(delay * (0.5 + random.random() / 2))  # noqa: S311 - jitter, not security
    return None

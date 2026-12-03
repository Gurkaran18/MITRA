"""Anthropic (Claude) adapter for ``core.protocols.LLMClient`` (optional extra ``llm``).

Uses the official ``anthropic`` SDK and structured outputs (``output_config.format`` with a
JSON schema derived from the agent's Pydantic schema). The SDK's own retries are disabled; the
bounded retry/timeout policy lives in ``llm.structured.generate_structured`` so there is one
place that decides. Credentials come from the environment the SDK reads
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile) — never from code or logs.

Not sent: ``temperature`` / ``top_p`` (current Claude models reject sampling parameters; use
``effort`` to trade depth against cost and latency) and assistant prefill (unsupported).
A ``refusal`` stop reason, a truncated reply or invalid JSON raises, which the wrapper treats as
a failed call -> deterministic fallback. No server-side model fallback is configured: in this
application a declined generation falls back to the reviewed deterministic agent instead.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from mitra.core.models.base import MitraModel
from mitra.core.protocols import LLMUsage

ModelT = TypeVar("ModelT", bound=BaseModel)
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# JSON-schema keywords the local Pydantic validation enforces; stripped from the schema sent to
# the API so an unsupported keyword can never turn a request into a 400.
_STRIP: frozenset[str] = frozenset(
    {
        "title",
        "default",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "pattern",
        "format",
        "description",
        "examples",
    }
)


class AnthropicLLMSettings(MitraModel):
    model: str = Field(default="claude-opus-5-5", min_length=1)
    max_tokens: int = Field(default=2048, ge=64, le=16_000)
    effort: Effort | None = None  # None = the model's default
    input_usd_per_mtok: float = Field(default=4.0, ge=0)  # claude-opus-5-5 list price
    output_usd_per_mtok: float = Field(default=20.0, ge=0)
    timeout_s: float = Field(default=20.0, gt=0, le=60)  # HTTP timeout: abandoned calls stop
    cache_write_multiplier: float = Field(default=1.25, ge=0)  # if prompt caching is ever used
    cache_read_multiplier: float = Field(default=0.1, ge=0)


class LLMProviderError(RuntimeError):
    """The provider returned something unusable. Carries a code, never content.

    ``usage`` holds the billed usage when the provider still charged for the call (refusal,
    truncation, invalid JSON), so the ledger's cost stays accurate.
    """

    def __init__(self, code: str, usage: LLMUsage | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.usage = usage


def strict_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> strict object schema (all properties required, no extras)."""

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            out = {k: fix(v) for k, v in node.items() if k not in _STRIP}
            if out.get("type") == "object" and "properties" in out:
                out["required"] = sorted(out["properties"])
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    result: dict[str, Any] = fix(schema.model_json_schema())
    return result


class AnthropicStructuredClient:
    """Implements ``LLMClient.generate_structured`` with Claude structured outputs."""

    def __init__(self, settings: AnthropicLLMSettings, client: Any | None = None) -> None:
        self.settings = settings
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise LLMProviderError("anthropic SDK not installed (extra 'llm')") from None
            # retries live in our wrapper; the HTTP timeout makes an abandoned call stop
            client = anthropic.Anthropic(max_retries=0, timeout=settings.timeout_s)
        self._client: Any = client  # anthropic.Anthropic, or a test double

    @property
    def model_id(self) -> str:
        return self.settings.model

    def generate_structured(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        schema: type[ModelT],
        prompt_id: str,
        prompt_version: str,
    ) -> tuple[ModelT, LLMUsage]:
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": strict_schema(schema)}
        }
        if self.settings.effort is not None:
            output_config["effort"] = self.settings.effort
        start = time.perf_counter()
        response = self._client.messages.create(
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            system=system_prompt,
            messages=[dict(m) for m in messages],
            output_config=output_config,
        )
        latency = (time.perf_counter() - start) * 1000
        usage = self._usage(response, latency)
        if response.stop_reason == "refusal":
            raise LLMProviderError("refusal", usage)
        if response.stop_reason == "max_tokens":
            raise LLMProviderError("truncated", usage)
        if response.stop_reason not in ("end_turn", "stop_sequence"):
            raise LLMProviderError("unexpected_stop", usage)  # e.g. tool_use, pause_turn
        texts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        if len(texts) != 1:
            raise LLMProviderError("no_text_block" if not texts else "multiple_text_blocks", usage)
        try:
            data = json.loads(texts[0])
        except (json.JSONDecodeError, RecursionError):
            raise LLMProviderError("invalid_json", usage) from None
        # Local validation is authoritative: provider-side schema enforcement is not assumed
        # (length/count limits are not even sent). ValidationError -> wrapper -> fallback.
        return schema.model_validate(data), usage

    def _usage(self, response: Any, latency_ms: float) -> LLMUsage:
        u = response.usage
        tokens_in = int(getattr(u, "input_tokens", 0) or 0)
        tokens_out = int(getattr(u, "output_tokens", 0) or 0)
        cache_write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        s = self.settings
        cost = (
            tokens_in * s.input_usd_per_mtok
            + cache_write * s.input_usd_per_mtok * s.cache_write_multiplier
            + cache_read * s.input_usd_per_mtok * s.cache_read_multiplier
            + tokens_out * s.output_usd_per_mtok
        ) / 1e6
        return LLMUsage(
            model_id=str(getattr(response, "model", None) or s.model),
            tokens_in=tokens_in + cache_write + cache_read,
            tokens_out=tokens_out,
            latency_ms=round(latency_ms, 1),
            cost_usd=round(cost, 6),
        )

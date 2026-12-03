"""OpenAI adapter for ``core.protocols.LLMClient`` (optional; disabled by default).

Uses the official ``openai`` SDK's Chat Completions API with Structured Outputs
(``response_format={"type": "json_schema", "strict": true}``), with the same strict JSON
schema the Anthropic adapter sends (``anthropic_provider.strict_schema``). Local Pydantic
validation stays authoritative. SDK retries are off; the bounded retry and timeout policy lives
in ``llm.structured.generate_structured``.

* Credentials: ``MITRA_OPENAI_API_KEY`` (``SecretStr`` in settings), passed at construction.
* The model must be configured explicitly (``MITRA_OPENAI_MODEL``); there is no default.
* A refusal, a content-filter stop, truncation or invalid JSON raises ``LLMProviderError``
  carrying billed usage, so the agent falls back to its deterministic output.
* Never called in tests: they inject a fake client.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from mitra.core.models.base import MitraModel
from mitra.core.protocols import LLMUsage
from mitra.llm.anthropic_provider import LLMProviderError, strict_schema

ModelT = TypeVar("ModelT", bound=BaseModel)


class OpenAILLMSettings(MitraModel):
    model: str = Field(min_length=1)
    max_tokens: int = Field(default=2048, ge=64, le=16_000)
    timeout_s: float = Field(default=20.0, gt=0, le=60)
    # Prices are deployment-specific; set them to get cost tracking (0 = not tracked).
    input_usd_per_mtok: float = Field(default=0.0, ge=0)
    output_usd_per_mtok: float = Field(default=0.0, ge=0)


class OpenAIStructuredClient:
    """Implements ``LLMClient.generate_structured`` with OpenAI Structured Outputs."""

    def __init__(
        self, settings: OpenAILLMSettings, client: Any | None = None, api_key: str | None = None
    ) -> None:
        self.settings = settings
        if client is None:
            try:
                import openai
            except ImportError:
                raise LLMProviderError("openai SDK not installed (extra 'llm')") from None
            if not api_key:
                raise LLMProviderError("MITRA_OPENAI_API_KEY is not set")
            client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=settings.timeout_s)
        self._client: Any = client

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
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.settings.model,
            max_completion_tokens=self.settings.max_tokens,
            messages=[{"role": "system", "content": system_prompt}, *[dict(m) for m in messages]],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": strict_schema(schema),
                    "strict": True,
                },
            },
        )
        usage = self._usage(response, (time.perf_counter() - start) * 1000)
        choice = response.choices[0]
        message = choice.message
        if getattr(message, "refusal", None):
            raise LLMProviderError("refusal", usage)
        if choice.finish_reason == "content_filter":
            raise LLMProviderError("refusal", usage)
        if choice.finish_reason == "length":
            raise LLMProviderError("truncated", usage)
        if choice.finish_reason not in ("stop", None):
            raise LLMProviderError("unexpected_stop", usage)
        if not message.content:
            raise LLMProviderError("no_text_block", usage)
        try:
            data = json.loads(message.content)
        except (json.JSONDecodeError, RecursionError):
            raise LLMProviderError("invalid_json", usage) from None
        return schema.model_validate(data), usage

    def _usage(self, response: Any, latency_ms: float) -> LLMUsage:
        u = getattr(response, "usage", None)
        tokens_in = int(getattr(u, "prompt_tokens", 0) or 0)
        tokens_out = int(getattr(u, "completion_tokens", 0) or 0)
        s = self.settings
        return LLMUsage(
            model_id=str(getattr(response, "model", None) or s.model),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=round(latency_ms, 1),
            cost_usd=round(
                (tokens_in * s.input_usd_per_mtok + tokens_out * s.output_usd_per_mtok) / 1e6, 6
            ),
        )

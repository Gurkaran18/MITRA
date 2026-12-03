"""Build optional LLM agents from settings (once per process). ``none`` = deterministic only."""

from __future__ import annotations

from dataclasses import dataclass, field

from mitra.agents.llm_agents import LLMAgents, build_llm_agents
from mitra.core.protocols import LLMClient
from mitra.core.settings import Settings
from mitra.llm.anthropic_provider import AnthropicLLMSettings, AnthropicStructuredClient
from mitra.llm.structured import LLMSettings, UsageLedger
from mitra.observability.logging import get_logger

log = get_logger(component="llm_factory")


@dataclass
class LLMRuntime:
    agents: LLMAgents | None
    status: str  # disabled | configured | unavailable
    provider: str
    model: str | None
    ledger: UsageLedger = field(default_factory=UsageLedger)

    @property
    def effective_status(self) -> str:
        """``unavailable`` once a configuration error (e.g. bad key, unknown model) occurred."""
        return "unavailable" if self.ledger.circuit_open else self.status


def build_llm_runtime(settings: Settings) -> LLMRuntime:
    if settings.llm_provider == "none":
        return LLMRuntime(None, "disabled", "none", None)
    ledger = UsageLedger()
    model = settings.openai_model if settings.llm_provider == "openai" else settings.llm_model
    try:
        client: LLMClient = _make_client(settings)
    except Exception as exc:  # missing SDK, key or model, or bad client config
        log.error(
            "llm_provider_unavailable", provider=settings.llm_provider, error=type(exc).__name__
        )
        return LLMRuntime(None, "unavailable", settings.llm_provider, model, ledger)
    policy = LLMSettings(timeout_s=settings.llm_timeout_s, max_retries=settings.llm_max_retries)
    return LLMRuntime(
        build_llm_agents(client, policy, ledger),
        "configured",
        settings.llm_provider,
        model,
        ledger,
    )


def _make_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        from mitra.llm.openai_provider import OpenAILLMSettings, OpenAIStructuredClient

        if not settings.openai_model:
            raise ValueError("MITRA_OPENAI_MODEL is not set")
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAIStructuredClient(
            OpenAILLMSettings(
                model=settings.openai_model,
                max_tokens=settings.llm_max_output_tokens,
                timeout_s=settings.llm_timeout_s,
                input_usd_per_mtok=0.0,
                output_usd_per_mtok=0.0,
            ),
            api_key=key,
        )
    return AnthropicStructuredClient(
        AnthropicLLMSettings(
            model=settings.llm_model,
            max_tokens=settings.llm_max_output_tokens,
            effort=settings.llm_effort,
            input_usd_per_mtok=settings.llm_input_usd_per_mtok,
            output_usd_per_mtok=settings.llm_output_usd_per_mtok,
            timeout_s=settings.llm_timeout_s,
        )
    )

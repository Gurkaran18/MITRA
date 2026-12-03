"""Zero-cost / offline guarantees (enforced by tests/conftest.py; verified here)."""

from __future__ import annotations

import os
import socket

import pytest
from fastapi.testclient import TestClient

from conftest import CREDENTIAL_VARS, HostedProviderBlockedError, NetworkBlockedError
from mitra.core.settings import Settings
from mitra.llm.anthropic_provider import AnthropicLLMSettings, AnthropicStructuredClient
from mitra.llm.factory import build_llm_runtime


def test_default_configuration_is_provider_disabled() -> None:
    settings = Settings()
    assert settings.llm_provider == "none"
    runtime = build_llm_runtime(settings)
    assert (runtime.status, runtime.agents) == ("disabled", None)


def test_no_credentials_present_or_required() -> None:
    assert not [v for v in CREDENTIAL_VARS if os.environ.get(v)]
    assert Settings().openai_api_key is None
    assert build_llm_runtime(Settings()).status == "disabled"  # nothing to authenticate


def test_outbound_network_is_blocked() -> None:
    with pytest.raises(NetworkBlockedError), socket.create_connection(("api.anthropic.com", 443)):
        pass
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError):
            sock.connect(("93.184.216.34", 443))
    finally:
        sock.close()


def test_hosted_client_cannot_be_built_silently() -> None:
    with pytest.raises(HostedProviderBlockedError):
        AnthropicStructuredClient(AnthropicLLMSettings())
    # A misconfigured test that enables the provider without a fake ends up "unavailable",
    # never calling out.
    runtime = build_llm_runtime(Settings(llm_provider="anthropic"))
    assert (runtime.status, runtime.agents) == ("unavailable", None)


def test_model_hubs_are_offline() -> None:
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    import huggingface_hub.constants as hf

    assert hf.HF_HUB_OFFLINE


def test_api_respond_works_without_credentials_or_network() -> None:
    from test_llm_hardening import synthetic_service

    from mitra.api.app import create_app

    settings = Settings(safety_mode="development")
    with TestClient(create_app(synthetic_service, settings, allow_synthetic_index=True)) as c:
        body = c.post("/mitra/respond", json={"message": "What is box breathing?"}).json()
        assert set(body["agent_sources"].values()) == {"deterministic"}
        assert c.get("/health").json()["llm"] == {"status": "disabled"}

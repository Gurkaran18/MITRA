"""OpenAI adapter with a fake SDK client (no network, no key)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import ValidationError

from mitra.agents.llm_agents import EmotionDraft
from mitra.core.settings import Settings
from mitra.llm.anthropic_provider import LLMProviderError
from mitra.llm.factory import build_llm_runtime
from mitra.llm.openai_provider import OpenAILLMSettings, OpenAIStructuredClient


@dataclass
class _Msg:
    content: str | None
    refusal: str | None = None


@dataclass
class _Choice:
    message: _Msg
    finish_reason: str = "stop"


@dataclass
class _Usage:
    prompt_tokens: int = 120
    completion_tokens: int = 30


@dataclass
class _Resp:
    choices: list[_Choice]
    usage: _Usage = field(default_factory=_Usage)
    model: str = "fake-model"


class FakeOpenAI:
    def __init__(self, response: _Resp) -> None:
        self.response, self.kwargs = response, {}
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> _Resp:
        self.kwargs = kwargs
        return self.response


GOOD = json.dumps({"labels": ["sad"], "summary": "It may be a heavy day."})


def call(resp: _Resp, **settings: Any) -> tuple[Any, FakeOpenAI]:
    fake = FakeOpenAI(resp)
    client = OpenAIStructuredClient(OpenAILLMSettings(model="fake-model", **settings), client=fake)
    out = client.generate_structured(
        system_prompt="s",
        messages=[{"role": "user", "content": "hi"}],
        schema=EmotionDraft,
        prompt_id="p",
        prompt_version="1",
    )
    return out, fake


def test_structured_output_request_and_usage() -> None:
    (draft, usage), fake = call(
        _Resp([_Choice(_Msg(GOOD))]), input_usd_per_mtok=1.0, output_usd_per_mtok=2.0
    )
    assert draft.labels[0].value == "sad"
    fmt = fake.kwargs["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert fake.kwargs["messages"][0] == {"role": "system", "content": "s"}
    assert "temperature" not in fake.kwargs
    assert (usage.tokens_in, usage.tokens_out) == (120, 30)
    assert usage.cost_usd == pytest.approx((120 * 1 + 30 * 2) / 1e6)


@pytest.mark.parametrize(
    ("choice", "code"),
    [
        (_Choice(_Msg(None, refusal="no")), "refusal"),
        (_Choice(_Msg(GOOD), finish_reason="content_filter"), "refusal"),
        (_Choice(_Msg("{"), finish_reason="length"), "truncated"),
        (_Choice(_Msg(GOOD), finish_reason="tool_calls"), "unexpected_stop"),
        (_Choice(_Msg(None)), "no_text_block"),
        (_Choice(_Msg("not json")), "invalid_json"),
    ],
)
def test_unusable_responses_raise_with_usage(choice: _Choice, code: str) -> None:
    with pytest.raises(LLMProviderError) as err:
        call(_Resp([choice]))
    assert err.value.code == code
    assert err.value.usage is not None


def test_local_validation_rejects_extra_fields() -> None:
    bad = json.dumps({"labels": ["sad"], "summary": "It may be.", "extra": 1})
    with pytest.raises(ValidationError):
        call(_Resp([_Choice(_Msg(bad))]))


def test_no_key_no_client() -> None:
    with pytest.raises(LLMProviderError, match="OPENAI_API_KEY"):
        OpenAIStructuredClient(OpenAILLMSettings(model="m"))


def test_factory_requires_model_and_key_and_never_calls_out() -> None:
    assert build_llm_runtime(Settings(llm_provider="openai")).status == "unavailable"
    runtime = build_llm_runtime(Settings(llm_provider="openai", openai_model="m"))
    assert (runtime.status, runtime.agents) == ("unavailable", None)  # no key / blocked client


def test_factory_configured_with_injected_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeOpenAI(_Resp([_Choice(_Msg(GOOD))])))
    runtime = build_llm_runtime(
        Settings(llm_provider="openai", openai_model="m", openai_api_key="test-not-a-key")
    )
    assert (runtime.status, runtime.provider, runtime.model) == ("configured", "openai", "m")
    assert runtime.agents is not None
    _reading, source = runtime.agents.emotion.assess("I feel low")  # type: ignore[union-attr]
    assert source == "llm"


def test_default_is_disabled() -> None:
    assert Settings().llm_provider == "none"

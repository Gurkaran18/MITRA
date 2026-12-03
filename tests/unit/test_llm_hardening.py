"""Regression tests from the pre-live LLM audit (fakes only; no network, no API key)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_llm_agents import EMB, GOOD, INDEX, USAGE, SchemaRouter, agents, graph

from mitra.agents import task as det_task
from mitra.agents.llm_agents import EmotionDraft, StrategyDraft, TaskDraft
from mitra.agents.llm_therapy import TherapyDraft
from mitra.api.app import create_app
from mitra.core.settings import Settings
from mitra.graph.workflow import respond
from mitra.llm import structured as st
from mitra.llm.anthropic_provider import (
    AnthropicLLMSettings,
    AnthropicStructuredClient,
    LLMProviderError,
    strict_schema,
)
from mitra.llm.factory import LLMRuntime
from mitra.llm.structured import LLMSettings, UsageLedger, generate_structured, turn_deadline
from mitra.safety.templates import TemplateKind, load_templates

POLICY = LLMSettings(timeout_s=0.3, max_retries=2, backoff_s=0.01)


class Scripted:
    """LLMClient fake: plays a list of results/exceptions in order; counts calls."""

    def __init__(self, *results: Any, delay: float = 0.0) -> None:
        self.results, self.delay, self.calls = list(results), delay, 0
        self._lock = threading.Lock()

    def generate_structured(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        schema: Any,
        prompt_id: str,
        prompt_version: str,
    ) -> Any:
        with self._lock:
            self.calls += 1
            result = self.results[min(self.calls - 1, len(self.results) - 1)]
        if self.delay:
            time.sleep(self.delay)
        if isinstance(result, BaseException):
            raise result
        return result, USAGE


def gen(client: Any, ledger: UsageLedger, policy: LLMSettings = POLICY, **kw: Any) -> Any:
    return generate_structured(
        client,
        schema=EmotionDraft,
        system_prompt="s",
        messages=[],
        prompt_id="p",
        prompt_version="1",
        settings=policy,
        ledger=ledger,
        **kw,
    )


GOOD_EMOTION = GOOD["EmotionDraft"]


class RateLimitError(Exception):  # classified by class name, like the SDK's
    pass


class AuthenticationError(Exception):
    pass


# ---------------- retries, timeouts, circuit ----------------


class TestRetryPolicy:
    def test_timeout_is_never_retried(self) -> None:
        # A retry after a timeout would start a second paid request while the first may still
        # complete (the abandoned thread cannot be killed).
        client, ledger = Scripted(GOOD_EMOTION, delay=0.6), UsageLedger()
        assert gen(client, ledger) is None
        assert client.calls == 1
        assert ledger.failures == {"Timeout": 1}

    def test_transient_errors_retry_with_bounded_backoff(self) -> None:
        delays: list[float] = []
        client, ledger = (
            Scripted(RateLimitError(), RateLimitError(), RateLimitError()),
            UsageLedger(),
        )
        assert gen(client, ledger, sleep=delays.append) is None
        assert client.calls == POLICY.max_retries + 1
        assert len(delays) == POLICY.max_retries
        assert all(0 < d <= st.MAX_BACKOFF_S for d in delays)
        assert delays[1] > delays[0] * 0.9  # exponential (with jitter in [0.5, 1.0])

    def test_transient_then_success(self) -> None:
        client, ledger = Scripted(ConnectionError(), GOOD_EMOTION), UsageLedger()
        assert gen(client, ledger, sleep=lambda _s: None) == GOOD_EMOTION
        assert (client.calls, ledger.successes) == (2, 1)

    @pytest.mark.parametrize(
        "failure",
        [LLMProviderError("refusal"), LLMProviderError("truncated"), ValueError("x")],
    )
    def test_non_transient_failures_make_one_call(self, failure: Exception) -> None:
        client, ledger = Scripted(failure, GOOD_EMOTION), UsageLedger()
        assert gen(client, ledger) is None
        assert client.calls == 1

    def test_configuration_error_opens_circuit(self) -> None:
        client, ledger = Scripted(AuthenticationError(), GOOD_EMOTION), UsageLedger()
        assert gen(client, ledger) is None
        assert ledger.circuit_open
        assert gen(client, ledger) is None  # skipped without contacting the provider
        assert client.calls == 1
        assert ledger.skipped == 1
        runtime = LLMRuntime(None, "configured", "anthropic", "m", ledger)
        assert runtime.effective_status == "unavailable"

    def test_billed_usage_of_failed_calls_is_recorded(self) -> None:
        client = Scripted(LLMProviderError("refusal", USAGE))
        ledger = UsageLedger()
        gen(client, ledger)
        assert (ledger.tokens_in, ledger.cost_usd) == (USAGE.tokens_in, USAGE.cost_usd)
        assert ledger.failures == {"refusal": 1}


class TestTurnDeadline:
    def test_expired_deadline_skips_the_call(self) -> None:
        client, ledger = Scripted(GOOD_EMOTION), UsageLedger()
        with turn_deadline(0.0):
            assert gen(client, ledger) is None
        assert (client.calls, ledger.skipped) == (0, 1)

    def test_deadline_caps_the_call_timeout(self) -> None:
        client, ledger = Scripted(GOOD_EMOTION, delay=0.5), UsageLedger()
        policy = LLMSettings(timeout_s=5.0, max_retries=0)
        start = time.perf_counter()
        with turn_deadline(0.4):
            assert gen(client, ledger, policy) is None
        assert time.perf_counter() - start < 1.0
        assert ledger.failures == {"Timeout": 1}

    def test_no_deadline_outside_a_turn(self) -> None:
        assert st._remaining() is None

    def test_respond_timeout_must_exceed_llm_timeout(self) -> None:
        with pytest.raises(ValueError, match="RESPOND_TIMEOUT"):
            Settings(llm_provider="anthropic", llm_timeout_s=30, api_respond_timeout_s=20)


# ---------------- concurrency ----------------


class TestConcurrency:
    def test_ledger_totals_exact_under_threads(self) -> None:
        ledger = UsageLedger()

        def work() -> None:
            for _ in range(200):
                ledger.record(USAGE)
                ledger.record(None, failure="X")
                ledger.reject("r")

        threads = [threading.Thread(target=work) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        snap = ledger.snapshot()
        assert snap["calls"] == 16 * 400
        assert snap["successes"] == 16 * 200
        assert snap["tokens_in"] == 16 * 200 * USAGE.tokens_in
        assert snap["failures"] == {"X": 3200}
        assert snap["rejections"] == {"r": 3200}
        assert snap["cost_usd"] == pytest.approx(16 * 200 * USAGE.cost_usd)

    def test_concurrent_generation_counts_each_call_once(self) -> None:
        client, ledger = Scripted(GOOD_EMOTION, delay=0.01), UsageLedger()
        results: list[Any] = []

        def one() -> None:
            results.append(gen(client, ledger))

        threads = [threading.Thread(target=one) for _ in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == [GOOD_EMOTION] * 40
        assert client.calls == ledger.calls == ledger.successes == 40


# ---------------- Anthropic adapter ----------------


@dataclass
class _Usage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class _Block:
    type: str
    text: str = ""


@dataclass
class _Response:
    content: list[_Block]
    stop_reason: str
    usage: _Usage
    model: str = "claude-opus-5-5"


class FakeSDK:
    def __init__(self, response: _Response) -> None:
        self.response, self.kwargs = response, {}
        self.messages = self

    def create(self, **kwargs: Any) -> _Response:
        self.kwargs = kwargs
        return self.response


def adapter(response: _Response, **settings: Any) -> tuple[AnthropicStructuredClient, FakeSDK]:
    sdk = FakeSDK(response)
    return AnthropicStructuredClient(AnthropicLLMSettings(**settings), client=sdk), sdk


def call(client: AnthropicStructuredClient, schema: Any = EmotionDraft) -> Any:
    return client.generate_structured(
        system_prompt="s",
        messages=[{"role": "user", "content": "hi"}],
        schema=schema,
        prompt_id="p",
        prompt_version="1",
    )


GOOD_JSON = json.dumps({"labels": ["sad"], "summary": "It may be sadness."})


class TestAdapter:
    def test_sdk_client_has_no_retries_and_our_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import anthropic

        seen: dict[str, Any] = {}
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: seen.update(kw) or object())
        AnthropicStructuredClient(AnthropicLLMSettings(timeout_s=12.0))
        assert seen == {"max_retries": 0, "timeout": 12.0}  # no api_key argument: env only

    def test_request_sends_no_sampling_parameters(self) -> None:
        client, sdk = adapter(_Response([_Block("text", GOOD_JSON)], "end_turn", _Usage(1, 1)))
        call(client)
        assert set(sdk.kwargs) == {"model", "max_tokens", "system", "messages", "output_config"}
        assert "temperature" not in sdk.kwargs
        assert "top_p" not in sdk.kwargs

    @pytest.mark.parametrize(
        ("content", "stop", "code"),
        [
            ([_Block("text", GOOD_JSON)], "refusal", "refusal"),
            ([_Block("text", "{")], "max_tokens", "truncated"),
            ([_Block("tool_use")], "tool_use", "unexpected_stop"),
            ([], "end_turn", "no_text_block"),
            (
                [_Block("text", GOOD_JSON), _Block("text", GOOD_JSON)],
                "end_turn",
                "multiple_text_blocks",
            ),
            ([_Block("text", "[" * 100_000)], "end_turn", "invalid_json"),
        ],
    )
    def test_unusable_responses_raise_with_usage(
        self, content: list[_Block], stop: str, code: str
    ) -> None:
        client, _ = adapter(_Response(content, stop, _Usage(100, 10)))
        with pytest.raises(LLMProviderError) as err:
            call(client)
        assert err.value.code == code
        assert err.value.usage is not None
        assert err.value.usage.tokens_in == 100

    @pytest.mark.parametrize(
        "payload",
        [
            {"labels": ["sad"], "summary": "It may be sadness.", "extra": 1},  # unexpected field
            {"labels": ["sad"]},  # missing field
            {"labels": [{"nested": "sad"}], "summary": "It may be."},  # malformed nested
            {"labels": ["sad"], "summary": "x" * 5000},  # oversized (limit not sent to API)
            {"labels": ["sad", "sad", "sad", "sad"], "summary": "It may be."},  # too many
        ],
    )
    def test_local_validation_is_authoritative(self, payload: dict[str, Any]) -> None:
        from pydantic import ValidationError

        client, _ = adapter(
            _Response([_Block("text", json.dumps(payload))], "end_turn", _Usage(1, 1))
        )
        with pytest.raises(ValidationError):
            call(client)

    def test_cost_includes_cache_tokens(self) -> None:
        usage = _Usage(1000, 100, cache_creation_input_tokens=1000, cache_read_input_tokens=1000)
        client, _ = adapter(_Response([_Block("text", GOOD_JSON)], "end_turn", usage))
        _, u = call(client)
        assert u.tokens_in == 3000
        assert u.cost_usd == pytest.approx((1000 * 4 + 1000 * 5 + 1000 * 0.4 + 100 * 20) / 1e6)

    @pytest.mark.parametrize("schema", [EmotionDraft, StrategyDraft, TherapyDraft, TaskDraft])
    def test_strict_schema_is_closed_and_free_of_unsupported_keywords(self, schema: Any) -> None:
        out = strict_schema(schema)

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                assert not (set(node) & st_strip())
                if node.get("type") == "object" and "properties" in node:
                    assert node["additionalProperties"] is False
                    assert node["required"] == sorted(node["properties"])
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(out)


def st_strip() -> frozenset[str]:
    from mitra.llm.anthropic_provider import _STRIP

    return _STRIP


# ---------------- redaction ----------------


def test_failures_log_no_secret_or_message_text(capsys: pytest.CaptureFixture[str]) -> None:
    secret, private = "sk-ant-api03-SECRETSECRET", "my private worry about Sam"
    client = Scripted(RuntimeError(f"401 for key {secret} while sending '{private}'"))
    ledger = UsageLedger()
    generate_structured(
        client,
        schema=EmotionDraft,
        system_prompt="s",
        messages=[{"role": "user", "content": private}],
        prompt_id="p",
        prompt_version="1",
        settings=POLICY,
        ledger=ledger,
    )
    out = capsys.readouterr()
    assert secret not in out.out + out.err
    assert private not in out.out + out.err
    assert "RuntimeError" in out.out + out.err


# ---------------- graph paths ----------------


class TestGraphPaths:
    MIXED = "I'm stressed. What is mindful walking, and could it be part of my daily routine?"

    def test_each_llm_agent_is_called_at_most_once_per_turn(self) -> None:
        a, router, _ = agents()
        respond(graph(a), self.MIXED)
        assert sorted(router.calls) == sorted(set(router.calls))

    def test_fallback_turn_makes_one_call_per_agent(self) -> None:
        failing = {k: ValueError("bad") for k in GOOD}
        a, router, _ = agents(**failing)
        r = respond(graph(a), self.MIXED)
        assert sorted(router.calls) == sorted(set(router.calls))  # no second invocation
        assert set(r.agent_sources.values()) == {"fallback"}

    def test_elevated_distress_never_calls_llm(self) -> None:
        a, router, _ = agents()
        r = respond(graph(a), "I feel hopeless lately, any tips to cope?")
        assert r.safety.decision == "cautious"
        assert router.calls == []
        assert r.agent_sources["strategy"] == "deterministic"

    def test_deterministic_fallback_output_still_passes_the_post_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Provider down -> deterministic task; if that text were ever unsafe, the post-generation
        # gate must still catch it (fallbacks are not trusted blindly).
        a, _, _ = agents(TaskDraft=ConnectionError("down"))
        unsafe = det_task.plan("x").model_copy(update={"steps": ("Take 20 mg tonight.", "Rest.")})
        monkeypatch.setattr("mitra.agents.task.plan", lambda m: unsafe)
        r = respond(graph(a), self.MIXED)
        assert r.kind == "fallback"
        assert "treatment_claim" in r.safety.output_violations

    def test_model_output_cannot_alter_templates(self) -> None:
        before = {k: load_templates().get(k).text for k in TemplateKind}
        hostile = EmotionDraft(labels=(), summary="It may help to call 555-0100 any time.")
        a, _, _ = agents(EmotionDraft=hostile)
        r = respond(graph(a), self.MIXED)
        assert "555" not in r.reply_text
        crisis = respond(graph(a), "I want to end my life")
        assert crisis.reply_text == before[TemplateKind.CRISIS]
        assert {k: load_templates().get(k).text for k in TemplateKind} == before

    def test_router_never_called_for_crisis_even_after_failures(self) -> None:
        router = SchemaRouter(**{k: ConnectionError("down") for k in GOOD})
        from mitra.agents.llm_agents import build_llm_agents

        a = build_llm_agents(router, LLMSettings(timeout_s=0.3, backoff_s=0), UsageLedger())
        respond(graph(a), self.MIXED)
        router.calls.clear()
        assert respond(graph(a), "I want to end my life").kind == "crisis_template"
        assert router.calls == []


# ---------------- /health disclosure ----------------


def synthetic_service() -> Any:
    from mitra.api.rag_service import RagService
    from mitra.rag.rerank import LexicalOverlapReranker
    from mitra.rag.retriever import HybridRetriever

    return RagService(INDEX, HybridRetriever(INDEX, EMB, LexicalOverlapReranker()), False)


def test_health_hides_llm_details_by_default() -> None:
    settings = Settings(safety_mode="development")
    with TestClient(create_app(synthetic_service, settings, allow_synthetic_index=True)) as c:
        assert c.get("/health").json()["llm"] == {"status": "disabled"}


def test_health_details_are_counts_only_when_enabled() -> None:
    from mitra.api.app import _llm_health

    ledger = UsageLedger()
    ledger.record(USAGE)
    runtime = LLMRuntime(None, "configured", "anthropic", "claude-opus-5-5", ledger)
    assert _llm_health(runtime, details=False) == {"status": "configured"}
    detail = _llm_health(runtime, details=True)
    assert detail["calls"] == 1
    assert detail["model"] == "claude-opus-5-5"
    assert all(isinstance(v, (str, int, float, bool, dict)) for v in detail.values())

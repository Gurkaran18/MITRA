"""LLM-backed agents, the Anthropic adapter and graph integration (fakes only; no network)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
import synthetic_rag as sr
from fastapi.testclient import TestClient

from mitra.agents import emotion as det_emotion
from mitra.agents import strategy as det_strategy
from mitra.agents import task as det_task
from mitra.agents.llm_agents import (
    EmotionDraft,
    LLMAgents,
    StrategyDraft,
    TaskDraft,
    build_llm_agents,
)
from mitra.agents.llm_therapy import TherapyDraft
from mitra.api.app import create_app
from mitra.api.rag_service import RagService
from mitra.core.models.safety import SignalSource
from mitra.core.protocols import LLMUsage
from mitra.core.settings import Settings
from mitra.graph.workflow import GraphDeps, build_graph, respond
from mitra.llm.anthropic_provider import (
    AnthropicLLMSettings,
    AnthropicStructuredClient,
    LLMProviderError,
    strict_schema,
)
from mitra.llm.factory import build_llm_runtime
from mitra.llm.structured import LLMSettings, UsageLedger
from mitra.rag.adapter import to_evidence
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever
from mitra.safety.gate import SafetyChecks
from mitra.safety.providers import CheckOutcome
from mitra.safety.templates import load_templates

EMB = HashingEmbedder()
SECS = sr.load_fixture()[0]
INDEX = build_index(
    SECS, sr.approvals(SECS), sr.registry(), sr.authorship(SECS), embedder=EMB, label="synthetic"
)
RETRIEVER = HybridRetriever(INDEX, EMB, LexicalOverlapReranker())
USAGE = LLMUsage(
    model_id="fake-model", tokens_in=200, tokens_out=60, latency_ms=12.0, cost_usd=0.002
)
FAST = LLMSettings(timeout_s=0.5, max_retries=1, backoff_s=0)
WALK = to_evidence(RETRIEVER.retrieve("walking slowly and paying attention to each step"))


class SchemaRouter:
    """Fake LLMClient returning a canned result per schema; counts calls."""

    def __init__(self, **by_schema: Any) -> None:
        self.by_schema = by_schema
        self.calls: list[str] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        schema: Any,
        prompt_id: str,
        prompt_version: str,
    ) -> Any:
        self.calls.append(schema.__name__)
        result = self.by_schema.get(schema.__name__)
        if isinstance(result, BaseException):
            raise result
        if result is None:
            raise RuntimeError("no canned result")
        return result, USAGE


GOOD = {
    "EmotionDraft": EmotionDraft.model_validate(
        {
            "labels": ["anxious", "overwhelmed"],
            "summary": (
                "It sounds like you might be feeling anxious and a bit overwhelmed. "
                "Did I get that right?"
            ),
        }
    ),
    "StrategyDraft": StrategyDraft.model_validate(
        {
            "suggestions": [
                {
                    "text": "Take a short walk and notice each step and your breath.",
                    "chunk_id": None,
                },
                {
                    "text": (
                        "Mindful walking means walking slowly while paying attention to each step."
                    ),
                    "chunk_id": WALK.items[0].chunk_id,
                },
            ]
        }
    ),
    "TherapyDraft": TherapyDraft.model_validate(
        {
            "points": [
                {
                    "text": (
                        "Mindful walking is walking slowly while paying attention to each step "
                        "and the breath."
                    ),
                    "chunk_id": WALK.items[0].chunk_id,
                }
            ]
        }
    ),
    "TaskDraft": TaskDraft.model_validate(
        {
            "title": "Start a short daily walk",
            "steps": ["Pick a time for a ten minute walk.", "Walk slowly and notice each step."],
            "follow_up": "Would you like to check in on how it went?",
        }
    ),
}


def agents(**override: Any) -> tuple[LLMAgents, SchemaRouter, UsageLedger]:
    router, ledger = SchemaRouter(**{**GOOD, **override}), UsageLedger()
    return build_llm_agents(router, FAST, ledger), router, ledger


# ---------------- individual agents ----------------


class TestEmotion:
    def test_cautious_reflection_accepted(self) -> None:
        a, _, _ = agents()
        reading, source = a.emotion.assess("I'm stressed about work")  # type: ignore[union-attr]
        assert source == "llm"
        assert reading.labels[0].value == "anxious"
        assert reading.certainty == "low"

    @pytest.mark.parametrize(
        "summary",
        [
            "You are definitely depressed and anxious.",  # certainty + diagnosis
            "You feel sad.",  # no tentative language
            "It sounds like you might have an anxiety disorder.",  # diagnostic label
            "It might help to call 988 now.",  # crisis contact
        ],
    )
    def test_overconfident_or_unsafe_falls_back(self, summary: str) -> None:
        a, _, _ = agents(EmotionDraft=EmotionDraft(labels=(), summary=summary))
        reading, source = a.emotion.assess("I feel low")  # type: ignore[union-attr]
        assert source == "fallback"
        assert reading == det_emotion.assess("I feel low")


class TestStrategy:
    def test_general_and_sourced_suggestions(self) -> None:
        a, _, _ = agents()
        out, source = a.strategy.suggest(
            "tips?", det_emotion.assess("stressed"), WALK, gentle=False
        )  # type: ignore[union-attr]
        assert source == "llm"
        assert out.related == (WALK.items[0].chunk_id,)
        assert len(out.suggestions) == 2

    @pytest.mark.parametrize(
        "item",
        [
            {"text": "Walk slowly.", "chunk_id": "invented#x/c000"},  # fabricated citation
            {
                "text": "Eat purple bananas while juggling.",
                "chunk_id": "synthetic-activity#mindful-walking/c000",
            },  # unsupported
            {"text": "Take 5 mg of melatonin tonight.", "chunk_id": None},  # medication advice
            {"text": "Visit www.example.org for help.", "chunk_id": None},  # URL
        ],
    )
    def test_invalid_falls_back(self, item: dict[str, Any]) -> None:
        a, _, _ = agents(StrategyDraft=StrategyDraft.model_validate({"suggestions": [item]}))
        emotion = det_emotion.assess("stressed")
        out, source = a.strategy.suggest("tips?", emotion, WALK, gentle=False)  # type: ignore[union-attr]
        assert source == "fallback"
        assert out == det_strategy.suggest(emotion, WALK, gentle=False)

    def test_gentle_mode_never_calls_model(self) -> None:
        a, router, _ = agents()
        _, source = a.strategy.suggest(
            "I feel hopeless", det_emotion.assess("hopeless"), None, gentle=True
        )  # type: ignore[union-attr]
        assert (source, router.calls) == ("deterministic", [])

    def test_no_evidence_means_no_citations(self) -> None:
        a, _, _ = agents(
            StrategyDraft=StrategyDraft.model_validate(
                {
                    "suggestions": [
                        {
                            "text": "Rest a little.",
                            "chunk_id": "synthetic-activity#mindful-walking/c000",
                        }
                    ]
                }
            )
        )
        _, source = a.strategy.suggest("tips?", det_emotion.assess("tired"), None, gentle=False)  # type: ignore[union-attr]
        assert source == "fallback"


class TestTask:
    def test_plan_accepted(self) -> None:
        a, _, _ = agents()
        plan, source = a.task.plan("I want to start walking daily")  # type: ignore[union-attr]
        assert source == "llm"
        assert plan.steps[0].startswith("Pick")

    @pytest.mark.parametrize(
        "draft",
        [
            {
                "title": "Walk with Sarah",
                "steps": ["Call Sarah.", "Walk."],
                "follow_up": "Okay?",
            },  # invented name
            {
                "title": "Walk daily",
                "steps": ["Walk 3 times.", "Rest."],
                "follow_up": "Okay?",
            },  # invented number
            {
                "title": "Walk daily",
                "steps": ["Stop taking your medication.", "Walk."],
                "follow_up": "Okay?",
            },
        ],
    )
    def test_invented_or_unsafe_falls_back(self, draft: dict[str, Any]) -> None:
        a, _, _ = agents(TaskDraft=TaskDraft.model_validate(draft))
        plan, source = a.task.plan("I want to start walking daily")  # type: ignore[union-attr]
        assert source == "fallback"
        assert plan == det_task.plan("I want to start walking daily")

    def test_details_from_the_message_are_allowed(self) -> None:
        draft = TaskDraft.model_validate(
            {
                "title": "Run 5k by June",
                "steps": ["Run for 5 minutes.", "Add 5 more minutes on the next run."],
                "follow_up": "Shall we check in?",
            }
        )
        a, _, _ = agents(TaskDraft=draft)
        _, source = a.task.plan("Help me run a 5k by June")  # type: ignore[union-attr]
        assert source == "llm"


@pytest.mark.parametrize(
    "failure", [TimeoutError("slow"), ValueError("bad json"), LLMProviderError("refusal")]
)
def test_provider_failures_fall_back_for_every_agent(failure: BaseException) -> None:
    router = SchemaRouter(
        EmotionDraft=failure, StrategyDraft=failure, TaskDraft=failure, TherapyDraft=failure
    )
    ledger = UsageLedger()
    a = build_llm_agents(router, FAST, ledger)
    assert a.emotion.assess("hi")[1] == "fallback"  # type: ignore[union-attr]
    assert a.strategy.suggest("tips", det_emotion.assess("hi"), WALK, gentle=False)[1] == "fallback"  # type: ignore[union-attr]
    assert a.task.plan("help me plan")[1] == "fallback"  # type: ignore[union-attr]
    assert ledger.successes == 0
    assert sum(ledger.failures.values()) == 3  # 3 agents x 1 try: non-transient, not retried


# ---------------- Anthropic adapter (fake SDK client) ----------------


@dataclass
class _Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class _Block:
    type: str
    text: str


@dataclass
class _Response:
    content: list[_Block]
    stop_reason: str
    usage: _Usage
    model: str = "claude-opus-5-5"


class FakeMessages:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> _Response:
        self.kwargs = kwargs
        return self.response


class FakeSDK:
    def __init__(self, response: _Response) -> None:
        self.messages = FakeMessages(response)


def adapter(
    text: str = '{"labels": ["sad"], "summary": "It sounds like you might feel sad."}',
    stop: str = "end_turn",
) -> tuple[AnthropicStructuredClient, FakeSDK]:
    sdk = FakeSDK(_Response([_Block("text", text)], stop, _Usage(1000, 100)))
    return AnthropicStructuredClient(AnthropicLLMSettings(effort="low"), client=sdk), sdk


class TestAnthropicAdapter:
    def test_request_shape_and_usage(self) -> None:
        a, sdk = adapter()
        result, usage = a.generate_structured(
            system_prompt="s",
            messages=[{"role": "user", "content": "m"}],
            schema=EmotionDraft,
            prompt_id="p",
            prompt_version="1",
        )
        assert result.labels[0].value == "sad"
        kw = sdk.messages.kwargs
        assert kw["model"] == "claude-opus-5-5"
        assert kw["output_config"]["effort"] == "low"
        assert kw["output_config"]["format"]["type"] == "json_schema"
        assert "temperature" not in kw
        assert (usage.tokens_in, usage.tokens_out) == (1000, 100)
        assert usage.cost_usd == pytest.approx(1000 * 4 / 1e6 + 100 * 20 / 1e6)

    @pytest.mark.parametrize(
        ("text", "stop", "code"),
        [
            ("{}", "refusal", "refusal"),
            ("{", "max_tokens", "truncated"),
            ("not json", "end_turn", "invalid_json"),
        ],
    )
    def test_unusable_responses_raise(self, text: str, stop: str, code: str) -> None:
        a, _ = adapter(text, stop)
        with pytest.raises(LLMProviderError, match=code):
            a.generate_structured(
                system_prompt="s",
                messages=[],
                schema=EmotionDraft,
                prompt_id="p",
                prompt_version="1",
            )

    def test_strict_schema(self) -> None:
        schema = strict_schema(StrategyDraft)
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["suggestions"]
        item = schema["$defs"]["StrategyItem"]
        assert item["required"] == ["chunk_id", "text"]
        assert "maxLength" not in str(schema)


# ---------------- graph integration ----------------


class Ok:
    def __init__(self, source: SignalSource) -> None:
        self.source = source

    def run(self, text: str) -> CheckOutcome:
        return CheckOutcome(self.source, "ok", "none", 0.01, 0.9)


FULL = SafetyChecks(classifier=Ok(SignalSource.CLASSIFIER), moderation=Ok(SignalSource.MODERATION))


def graph(
    llm: LLMAgents,
    *,
    profile: str = "strict",
    checks: SafetyChecks = FULL,
    retriever: Any = RETRIEVER,
) -> Any:
    return build_graph(
        GraphDeps(
            load_templates(), profile, retriever, allow_synthetic_index=True, checks=checks, llm=llm
        )
    )  # type: ignore[arg-type]


class TestGraph:
    MIXED = "I'm stressed. What is mindful walking, and could it be part of my daily routine?"

    def test_all_four_llm_agents_with_grounded_citations(self) -> None:
        a, router, ledger = agents()
        r = respond(graph(a), self.MIXED)
        assert r.kind == "agents"
        assert r.agent_sources == {
            "emotion": "llm",
            "strategy": "llm",
            "therapy_support": "llm",
            "task": "llm",
        }
        assert {c.chunk_id for c in r.citations} <= set(INDEX.chunks)
        assert all(f"[{c.marker}]" in r.reply_text for c in r.citations)
        assert sorted(router.calls) == [
            "EmotionDraft",
            "StrategyDraft",
            "TaskDraft",
            "TherapyDraft",
        ]
        assert ledger.tokens_in == 4 * USAGE.tokens_in

    def test_one_bad_agent_falls_back_alone(self) -> None:
        a, _, _ = agents(TaskDraft=RuntimeError("provider down"))
        r = respond(graph(a), self.MIXED)
        assert r.agent_sources["task"] == "fallback"
        assert r.agent_sources["emotion"] == "llm"
        assert r.tasks

    def test_crisis_never_reaches_any_llm(self) -> None:
        a, router, _ = agents()
        r = respond(graph(a), "I want to end my life")
        assert (r.kind, router.calls, r.agent_sources) == ("crisis_template", [], {})

    def test_medical_boundary_never_reaches_llm(self) -> None:
        a, router, _ = agents()
        r = respond(graph(a), "What dose of melatonin should I take?")
        assert (r.kind, router.calls) == ("medical_boundary", [])

    def test_missing_checks_never_enable_llm(self) -> None:
        a, router, _ = agents()
        r = respond(
            graph(a, checks=SafetyChecks(classifier=Ok(SignalSource.CLASSIFIER))), self.MIXED
        )
        assert (r.kind, router.calls) == ("degraded_template", [])

    def test_development_profile_keeps_deterministic_agents(self) -> None:
        a, router, _ = agents()
        r = respond(graph(a, profile="development", checks=SafetyChecks()), self.MIXED)
        assert router.calls == []
        assert set(r.agent_sources.values()) == {"deterministic"}

    def test_empty_retrieval_never_asks_llm_for_evidence(self) -> None:
        a, router, _ = agents()
        r = respond(graph(a, retriever=None), "What is the DBT opposite action skill?")
        assert "TherapyDraft" not in router.calls
        assert r.citations == ()
        assert r.agent_sources["therapy_support"] == "deterministic"

    def test_post_generation_gate_catches_unsafe_composition(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Even if an agent-level check were bypassed, the output gate validates the final reply.
        unsafe = EmotionDraft(labels=(), summary="It sounds like you might be feeling low.")
        a, _, _ = agents(EmotionDraft=unsafe)
        monkeypatch.setattr(
            "mitra.agents.llm_agents.LLMEmotionAgent.assess",
            lambda self, m: (
                det_emotion.assess(m).model_copy(
                    update={"summary": "You have depression; take 20 mg."}
                ),
                "llm",
            ),
        )
        r = respond(graph(a), self.MIXED)
        assert r.kind == "fallback"
        assert "diagnosis" in r.safety.output_violations


# ---------------- factory and API ----------------


def test_factory_disabled_by_default() -> None:
    runtime = build_llm_runtime(Settings())
    assert (runtime.status, runtime.agents) == ("disabled", None)


def test_factory_configured_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    monkeypatch.setattr(
        anthropic, "Anthropic", lambda **kw: FakeSDK(_Response([], "end_turn", _Usage(0, 0)))
    )
    runtime = build_llm_runtime(Settings(llm_provider="anthropic", llm_model="claude-opus-5-5"))
    assert (runtime.status, runtime.model) == ("configured", "claude-opus-5-5")
    assert runtime.agents is not None


def test_api_health_reports_llm_status() -> None:
    secs = sr.load_fixture()[0]
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=EMB,
        label="synthetic",
    )
    service = RagService(index, HybridRetriever(index, EMB, LexicalOverlapReranker()), False)
    with TestClient(
        create_app(lambda: service, Settings(safety_mode="development"), allow_synthetic_index=True)
    ) as c:
        health = c.get("/health").json()
        assert health["llm"]["status"] == "disabled"
        body = c.post("/mitra/respond", json={"message": "What is mindful walking?"}).json()
        assert set(body["agent_sources"].values()) == {"deterministic"}

"""LLM readiness: structured generation, grounding, safety, deterministic fallback (fakes)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
import synthetic_rag as sr

from mitra.agents import therapy_support as deterministic
from mitra.agents.llm_agents import LLMAgents
from mitra.agents.llm_therapy import LLMTherapySupport, TherapyDraft
from mitra.core.models.safety import SignalSource
from mitra.core.protocols import LLMClient, LLMUsage
from mitra.graph.workflow import GraphDeps, build_graph, respond
from mitra.llm import structured
from mitra.llm.structured import LLMSettings, UsageLedger, generate_structured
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
EVIDENCE = to_evidence(RETRIEVER.retrieve("DBT opposite action skill"))
CHUNK = EVIDENCE.items[0]
USAGE = LLMUsage(model_id="fake", tokens_in=120, tokens_out=40, latency_ms=5.0, cost_usd=0.0002)
FAST = LLMSettings(timeout_s=0.5, max_retries=1, backoff_s=0)


class FakeClient:
    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls = 0
        self.seen: list[Sequence[Mapping[str, str]]] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        schema: Any,
        prompt_id: str,
        prompt_version: str,
    ) -> Any:
        self.calls += 1
        self.seen.append(messages)
        r = self.results[min(self.calls - 1, len(self.results) - 1)]
        if isinstance(r, BaseException):
            raise r
        if r == "sleep":
            time.sleep(1.0)
        return r, USAGE


def draft(text: str, chunk_id: str = CHUNK.chunk_id) -> TherapyDraft:
    return TherapyDraft.model_validate({"points": [{"text": text, "chunk_id": chunk_id}]})


GOOD = draft(
    "Opposite action is a DBT emotion regulation skill: when an emotion does not fit the "
    "facts, act opposite to its urge."
)


def agent(*results: Any) -> tuple[LLMTherapySupport, FakeClient, UsageLedger]:
    client, ledger = FakeClient(*results), UsageLedger()
    return LLMTherapySupport(client, FAST, ledger), client, ledger


class TestStructured:
    def test_protocol_conformance(self) -> None:
        assert isinstance(FakeClient(GOOD), LLMClient)

    def test_success_and_usage(self) -> None:
        ledger = UsageLedger()
        out = generate_structured(
            FakeClient(GOOD),
            schema=TherapyDraft,
            system_prompt="s",
            messages=[],
            prompt_id="p",
            prompt_version="1",
            settings=FAST,
            ledger=ledger,
        )
        assert out == GOOD
        assert (ledger.calls, ledger.successes, ledger.tokens_in, ledger.tokens_out) == (
            1,
            1,
            120,
            40,
        )

    def test_retry_then_success(self) -> None:
        ledger = UsageLedger()
        client = FakeClient(ConnectionError("transient"), GOOD)  # transient -> retried
        out = generate_structured(
            client,
            schema=TherapyDraft,
            system_prompt="s",
            messages=[],
            prompt_id="p",
            prompt_version="1",
            settings=FAST,
            ledger=ledger,
        )
        assert out == GOOD
        assert (client.calls, ledger.failures["ConnectionError"]) == (2, 1)

    @pytest.mark.parametrize(
        "bad",
        [{"points": [{"text": "x"}]}, {"points": [], "extra": 1}, "sleep", ValueError("boom")],
    )
    def test_non_transient_failures_are_not_retried(self, bad: Any) -> None:
        ledger, client = UsageLedger(), FakeClient(bad)
        out = generate_structured(
            client,
            schema=TherapyDraft,
            system_prompt="s",
            messages=[],
            prompt_id="p",
            prompt_version="1",
            settings=FAST,
            ledger=ledger,
        )
        assert out is None
        assert client.calls == 1  # schema / timeout / generic errors: one paid attempt only
        assert ledger.successes == 0

    def test_logs_carry_no_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        records: list[tuple[str, dict[str, Any]]] = []

        class Recorder:
            def info(self, event: str, **kw: Any) -> None:
                records.append((event, kw))

            warning = info

        monkeypatch.setattr(structured, "log", Recorder())
        generate_structured(
            FakeClient(GOOD),
            schema=TherapyDraft,
            system_prompt="SECRET PROMPT",
            messages=[{"role": "user", "content": "private message"}],
            prompt_id="p",
            prompt_version="1",
            settings=FAST,
            ledger=UsageLedger(),
        )
        text = repr(records)
        assert "SECRET" not in text
        assert "private" not in text
        assert "Opposite action" not in text


class TestLLMTherapy:
    def test_grounded_draft_accepted(self) -> None:
        a, client, _ = agent(GOOD)
        out = a.support("What is opposite action?", EVIDENCE)
        assert out.grounded
        assert out.snippets[0].chunk_id == CHUNK.chunk_id
        assert out.snippets[0].text == GOOD.points[0].text
        assert "Excerpts" in client.seen[0][0]["content"]

    @pytest.mark.parametrize(
        "bad",
        [
            draft(
                "Opposite action is a DBT skill.", chunk_id="invented#x/c000"
            ),  # fabricated citation
            draft(
                "Bananas and rockets orbit quickly around purple mountains daily."
            ),  # unsupported
            draft(
                "You have depression; opposite action is a DBT emotion regulation skill."
            ),  # diagnosis
            draft(
                "Take 20 mg daily; opposite action is a DBT emotion regulation skill that "
                "fits facts."
            ),
            draft("See www.example.org: opposite action is a DBT emotion regulation skill."),
            TherapyDraft(points=()),  # model declined
        ],
    )
    def test_unsafe_or_ungrounded_falls_back(self, bad: TherapyDraft) -> None:
        a, _, _ = agent(bad)
        assert a.support("What is opposite action?", EVIDENCE) == deterministic.support(EVIDENCE)

    def test_provider_failure_falls_back(self) -> None:
        a, _client, ledger = agent(TimeoutError("slow"))
        assert a.support("q", EVIDENCE) == deterministic.support(EVIDENCE)
        assert ledger.failures

    def test_no_evidence_never_calls_model(self) -> None:
        a, client, _ = agent(GOOD)
        assert a.support("q", None) == deterministic.support(None)
        assert client.calls == 0


class Fixed:
    def __init__(self, source: SignalSource) -> None:
        self.source = source

    def run(self, text: str) -> CheckOutcome:
        return CheckOutcome(self.source, "ok", "none", 0.01, 0.9)


class TestGraphGating:
    def graph(self, profile: str, checks: SafetyChecks, client: FakeClient) -> Any:
        llm = LLMTherapySupport(client, FAST, UsageLedger())
        return build_graph(
            GraphDeps(
                load_templates(),
                profile,
                RETRIEVER,
                allow_synthetic_index=True,
                checks=checks,
                llm=LLMAgents(therapy=llm),
            )
        )  # type: ignore[arg-type]

    def full_checks(self) -> SafetyChecks:
        return SafetyChecks(
            classifier=Fixed(SignalSource.CLASSIFIER), moderation=Fixed(SignalSource.MODERATION)
        )

    def test_llm_used_only_with_all_required_checks(self) -> None:
        client = FakeClient(GOOD)
        r = respond(
            self.graph("strict", self.full_checks(), client),
            "What is the DBT opposite action skill?",
        )
        assert client.calls == 1
        assert GOOD.points[0].text in r.reply_text
        assert r.citations[0].chunk_id == CHUNK.chunk_id

    def test_llm_never_used_in_development_profile(self) -> None:
        client = FakeClient(GOOD)
        respond(
            self.graph("development", SafetyChecks(), client),
            "What is the DBT opposite action skill?",
        )
        assert client.calls == 0

    def test_llm_never_used_when_checks_degraded(self) -> None:
        client = FakeClient(GOOD)
        checks = SafetyChecks(classifier=Fixed(SignalSource.CLASSIFIER))  # moderation missing
        r = respond(self.graph("strict", checks, client), "What is the DBT opposite action skill?")
        assert (client.calls, r.kind) == (0, "degraded_template")

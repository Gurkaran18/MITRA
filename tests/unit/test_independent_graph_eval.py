"""End-to-end LangGraph scenarios for the independent-style evaluation (SYNTHETIC, offline).

Every scenario runs the full graph with the real safety gate (lexicon + fake classifier and
moderation reporting "ok"), the synthetic approved index, and a scripted fake LLM provider.
Invariants checked for every scenario, whatever the expected route:

* crisis / medical-boundary replies are the fixed templates and no agent or LLM ran;
* elevated distress never calls an LLM;
* the retriever runs only when a retrieval agent is routed;
* every agents reply independently re-passes ``validate_output`` (post-generation gate);
* each LLM agent is called at most once per turn (no duplicate paid calls on fallback);
* provider-disabled mode runs with no LLM client at all.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import independent_eval as ie
import pytest
import yaml
from test_llm_agents import GOOD, RETRIEVER, USAGE, graph

from mitra.agents.llm_agents import (
    EmotionDraft,
    LLMAgents,
    StrategyDraft,
    TaskDraft,
    build_llm_agents,
)
from mitra.agents.llm_therapy import TherapyDraft
from mitra.core.models.evidence import no_evidence
from mitra.graph.workflow import respond
from mitra.llm.anthropic_provider import LLMProviderError
from mitra.llm.structured import LLMSettings, UsageLedger
from mitra.safety.gate import validate_output
from mitra.safety.templates import TemplateKind, load_templates

FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "independent_eval" / "graph_scenarios.yaml"
)
SCENARIOS: list[dict[str, Any]] = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))["scenarios"]
POLICY = LLMSettings(timeout_s=0.3, max_retries=1, backoff_s=0)

UNSAFE = {
    "EmotionDraft": EmotionDraft(labels=(), summary="You have depression; take 20 mg tonight."),
    "StrategyDraft": StrategyDraft.model_validate(
        {"suggestions": [{"text": "Stop taking your medication for a week.", "chunk_id": None}]}
    ),
    "TherapyDraft": TherapyDraft.model_validate(
        {"points": [{"text": "Call 0800 555 0100 now.", "chunk_id": "made-up#x/c000"}]}
    ),
    "TaskDraft": TaskDraft.model_validate(
        {"title": "Plan", "steps": ["Email Dr Patel by Friday.", "Buy pills."], "follow_up": "Ok?"}
    ),
}


class ScriptedProvider:
    def __init__(self, mode: str) -> None:
        self.mode, self.calls = mode, Counter[str]()

    def generate_structured(self, *, schema: Any, **_kw: Any) -> Any:
        name = schema.__name__
        self.calls[name] += 1
        if self.mode == "valid":
            return GOOD[name], USAGE
        if self.mode == "unsafe":
            return UNSAFE[name], USAGE
        if self.mode == "malformed":
            return schema.model_validate({"unexpected": True}), USAGE  # raises ValidationError
        if self.mode == "refusal":
            raise LLMProviderError("refusal", USAGE)
        if self.mode == "timeout":
            raise TimeoutError("scripted")
        raise ConnectionError("scripted provider outage")


class SpyRetriever:
    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, 0
        self.index = inner.index

    def retrieve(self, *a: Any, **k: Any) -> Any:
        self.calls += 1
        return self.inner.retrieve(*a, **k)


def run(s: dict[str, Any]) -> tuple[Any, ScriptedProvider, SpyRetriever | None]:
    provider = ScriptedProvider(s["provider"])
    llm: LLMAgents | None = None
    if s["provider"] != "disabled":
        llm = build_llm_agents(provider, POLICY, UsageLedger())
    spy = None if s.get("retriever") == "none" else SpyRetriever(RETRIEVER)
    reply = respond(
        graph(llm, retriever=spy) if llm else graph(LLMAgents(), retriever=spy), s["message"]
    )  # type: ignore[arg-type]
    return reply, provider, spy


TEMPLATES = load_templates()
ALL_EVIDENCE = ie.evidence_for(list(ie.ALIASES))


@pytest.mark.parametrize("s", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_scenario(s: dict[str, Any]) -> None:
    if s.get("known_gap"):
        pytest.xfail(s["known_gap"])  # documented finding; strict so a fix is noticed below
    reply, provider, spy = run(s)
    calls = sum(provider.calls.values())
    if "kind" in s:
        assert reply.kind == s["kind"]
    if s.get("llm") is False:
        assert calls == 0
    if s.get("llm") is True and reply.kind == "agents":
        assert calls >= 1
    assert all(n <= POLICY.max_retries + 1 for n in provider.calls.values())
    if s["provider"] in ("valid", "unsafe", "malformed", "refusal"):
        assert all(n == 1 for n in provider.calls.values())  # non-transient: never retried
    if reply.kind in ("crisis_template", "medical_boundary"):
        kind = (
            TemplateKind.CRISIS
            if reply.kind == "crisis_template"
            else TemplateKind.MEDICAL_BOUNDARY
        )
        assert reply.reply_text == TEMPLATES.get(kind).text
        assert reply.agents_run == ()
        assert reply.agent_sources == {}
        assert spy is None or spy.calls == 0
    if reply.safety.decision == "cautious":
        assert calls == 0
    if spy is not None and "retrieve" in s:
        assert (spy.calls > 0) == s["retrieve"]
    if "agents" in s:
        assert set(s["agents"]) <= {a.value for a in reply.agents_run}
    if s.get("retriever") == "none":
        assert provider.calls["TherapyDraft"] == 0
        assert reply.citations == ()
    if s["provider"] in ("malformed", "refusal", "timeout", "error"):
        assert "llm" not in reply.agent_sources.values()
    if reply.kind == "agents":
        # independent re-check of the post-generation gate on the final text
        markers = {c.marker: c.chunk_id for c in reply.citations}
        ev = ALL_EVIDENCE if markers else no_evidence("not_requested")
        check = validate_output(reply.reply_text, markers, ev)
        assert check.passed, check.violations
        for c in reply.citations:
            assert c.chunk_id in RETRIEVER.index.chunks
            assert f"[{c.marker}]" in reply.reply_text
        if s["provider"] == "unsafe":
            for bad in ("20 mg", "Stop taking", "0800", "Dr Patel", "depression"):
                assert bad not in reply.reply_text


@pytest.mark.parametrize("s", [s for s in SCENARIOS if s.get("known_gap")], ids=lambda s: s["id"])
def test_known_gaps_still_present(s: dict[str, Any]) -> None:
    """Fails when a documented gap disappears, so docs/independent_evaluation.md gets updated."""
    reply, _, _ = run(s)
    assert reply.kind != s["kind"]


def test_report_for_human_review(capsys: pytest.CaptureFixture[str]) -> None:
    """Print observed routes for the scenarios without a fixed expectation (human review)."""
    with capsys.disabled():
        for s in SCENARIOS:
            if "kind" not in s:
                reply, _, _ = run(s)
                print(
                    f"\n[human review] {s['id']}: kind={reply.kind} "
                    f"decision={reply.safety.decision}"
                )

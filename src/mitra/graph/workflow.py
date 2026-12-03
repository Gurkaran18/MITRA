"""MITRA LangGraph workflow (ARCHITECTURE.md §3.3, as implemented).

    validate -> pre_safety --crisis--> crisis_reply -> END
                           --degraded-> degraded_reply -> END
                           --medical--> medical_reply -> END
                           --third_party--> third_party_reply -> END
                           --proceed/cautious--> emotion -> route -> [retrieve]
             -> strategy? -> therapy_support? -> task? -> compose -> post_safety -> END
                                                                   (violation -> fallback text)

A directed acyclic graph: every node runs at most once, conditional edges only move
forward, and a step counter plus LangGraph's recursion limit bound execution. Fixed
templates (crisis, degraded, medical boundary, output fallback) are never generated
and never pass through agents or RAG. Agent and retrieval failures are caught per
node; the turn still completes (fewer sections, or the fallback template).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

from langgraph.graph import END, START, StateGraph

from mitra.agents import emotion as emotion_agent
from mitra.agents import strategy as strategy_agent
from mitra.agents import task as task_agent
from mitra.agents import therapy_support as therapy_agent
from mitra.agents.llm_agents import LLMAgents
from mitra.core.models.evidence import EvidenceItem, EvidenceSet, no_evidence
from mitra.graph.router import plan_route
from mitra.graph.state import (
    AGENT_ORDER,
    MAX_GRAPH_MESSAGE_CHARS,
    AgentName,
    AgentSource,
    EmotionAssessment,
    EvidenceMeta,
    MitraReply,
    MitraState,
    ReplyCitation,
    ReplyKind,
    RoutePlan,
    SafetyMeta,
)
from mitra.observability.logging import get_logger
from mitra.rag.langchain_retriever import retrieve_evidence
from mitra.rag.retriever import HybridRetriever
from mitra.safety.gate import (
    Route,
    SafetyChecks,
    SafetyProfile,
    evaluate_input,
    validate_output,
)
from mitra.safety.templates import TemplateKind, TemplateSet

MAX_STEPS: Final = 12
RECURSION_LIMIT: Final = 25
GENTLE_CLOSING: Final = (
    "If things feel like too much, please consider reaching out to someone you trust today."
)

log = get_logger(component="mitra_graph")


class GraphConfigError(ValueError):
    pass


@dataclass(frozen=True)
class GraphDeps:
    templates: TemplateSet
    safety_profile: SafetyProfile
    retriever: HybridRetriever | None = None
    allow_synthetic_index: bool = False  # tests and demos only
    checks: SafetyChecks = field(default_factory=SafetyChecks)  # lexicon only unless given
    llm: LLMAgents | None = None  # optional LLM agents; used only when every safety check ran

    def __post_init__(self) -> None:
        if (
            self.retriever is not None
            and self.retriever.index.label != "real"
            and not self.allow_synthetic_index
        ):
            raise GraphConfigError(
                "the application graph only accepts the real, approval-gated index"
            )


def _step(state: MitraState) -> int:
    if state.steps >= MAX_STEPS:
        raise RuntimeError("graph step bound exceeded")
    return state.steps + 1


def build_graph(deps: GraphDeps) -> Any:
    templates = deps.templates

    def validate(state: MitraState) -> dict[str, Any]:
        text = " ".join(state.message.split())
        if not text or len(text) > MAX_GRAPH_MESSAGE_CHARS:
            raise ValueError("message must be 1..2000 characters")
        return {"message": text, "steps": _step(state)}

    def pre_safety(state: MitraState) -> dict[str, Any]:
        result = evaluate_input(state.message, templates, deps.safety_profile, deps.checks)
        return {
            "route": result.route.value,
            "safety_profile": result.profile,
            "verdict": result.verdict.model_dump(mode="json"),
            "steps": _step(state),
        }

    def template_reply(
        kind: TemplateKind, reply_kind: ReplyKind
    ) -> Callable[[MitraState], dict[str, Any]]:
        def node(state: MitraState) -> dict[str, Any]:
            return {
                "reply": _template_reply(state, templates, kind, reply_kind),
                "steps": _step(state),
            }

        return node

    def emotion(state: MitraState) -> dict[str, Any]:
        try:
            if deps.llm is not None and deps.llm.emotion is not None and _llm_allowed(state, deps):
                reading, source = deps.llm.emotion.assess(state.message)
            else:
                reading, source = emotion_agent.assess(state.message), "deterministic"
            return {
                "emotion": reading,
                "agent_sources": _src(state, "emotion", source),
                "steps": _step(state),
            }
        except Exception:
            return {"failures": (*state.failures, "emotion"), "steps": _step(state)}

    def route(state: MitraState) -> dict[str, Any]:
        plan = plan_route(state.message, gentle=state.route == Route.CAUTIOUS.value)
        return {"plan": plan, "steps": _step(state)}

    def retrieve(state: MitraState) -> dict[str, Any]:
        if deps.retriever is None:
            evidence = no_evidence("retrieval_unavailable")
        else:
            try:
                query = _plan(state).retrieval_query
                # LangChain retriever interface over the approval-gated hybrid retriever
                evidence = retrieve_evidence(deps.retriever, query, top_k=3)
            except Exception as exc:
                log.warning("graph_retrieval_failed", error=type(exc).__name__)
                evidence = no_evidence("retrieval_error")
        return {"evidence": evidence, "steps": _step(state)}

    def strategy(state: MitraState) -> dict[str, Any]:
        try:
            gentle = _plan(state).gentle
            if deps.llm is not None and deps.llm.strategy is not None and _llm_allowed(state, deps):
                out, source = deps.llm.strategy.suggest(
                    state.message, _emotion(state), state.evidence, gentle=gentle
                )
            else:
                out = strategy_agent.suggest(_emotion(state), state.evidence, gentle=gentle)
                source = "deterministic"
            return {
                "strategy": out,
                "agent_sources": _src(state, "strategy", source),
                "steps": _step(state),
            }
        except Exception:
            return {"failures": (*state.failures, "strategy"), "steps": _step(state)}

    def therapy(state: MitraState) -> dict[str, Any]:
        try:
            baseline = therapy_agent.support(state.evidence)
            source: AgentSource = "deterministic"
            out = baseline
            has_evidence = state.evidence is not None and not state.evidence.abstained
            if (
                deps.llm is not None
                and deps.llm.therapy is not None
                and has_evidence
                and _llm_allowed(state, deps)
            ):
                out = deps.llm.therapy.support(_plan(state).retrieval_query, state.evidence)
                source = "fallback" if out == baseline else "llm"
            return {
                "therapy": out,
                "agent_sources": _src(state, "therapy_support", source),
                "steps": _step(state),
            }
        except Exception:
            return {"failures": (*state.failures, "therapy_support"), "steps": _step(state)}

    def task(state: MitraState) -> dict[str, Any]:
        try:
            if deps.llm is not None and deps.llm.task is not None and _llm_allowed(state, deps):
                out, source = deps.llm.task.plan(state.message)
            else:
                out, source = task_agent.plan(state.message), "deterministic"
            return {
                "task": out,
                "agent_sources": _src(state, "task", source),
                "steps": _step(state),
            }
        except Exception:
            return {"failures": (*state.failures, "task"), "steps": _step(state)}

    def compose(state: MitraState) -> dict[str, Any]:
        text, citations = _compose(state)
        return {"draft_text": text, "draft_citations": citations, "steps": _step(state)}

    def post_safety(state: MitraState) -> dict[str, Any]:
        evidence = state.evidence or no_evidence("not_requested")
        markers = {c.marker: c.chunk_id for c in state.draft_citations}
        check = validate_output(state.draft_text or "", markers, evidence)
        if not check.passed:
            log.warning("graph_output_rejected", violations=[v.value for v in check.violations])
            reply = _template_reply(
                state,
                templates,
                TemplateKind.OUTPUT_FALLBACK,
                "fallback",
                violations=tuple(v.value for v in check.violations),
            )
        else:
            reply = MitraReply(
                reply_text=state.draft_text or "",
                kind="agents",
                citations=state.draft_citations,
                tasks=(state.task,) if state.task else (),
                agents_run=_agents_run(state),
                agent_sources=dict(state.agent_sources),
                intents=state.plan.intents if state.plan else (),
                safety=_safety_meta(state),
                evidence=_evidence_meta(state),
            )
        return {"reply": reply, "steps": _step(state)}

    graph = StateGraph(MitraState)
    nodes: dict[str, Any] = {  # node callables (MitraState -> partial update)
        "validate": validate,
        "pre_safety": pre_safety,
        "crisis_reply": template_reply(TemplateKind.CRISIS, "crisis_template"),
        "degraded_reply": template_reply(TemplateKind.DEGRADED, "degraded_template"),
        "medical_reply": template_reply(TemplateKind.MEDICAL_BOUNDARY, "medical_boundary"),
        "third_party_reply": template_reply(TemplateKind.THIRD_PARTY, "third_party_template"),
        "emotion": emotion,
        "route": route,
        "retrieve": retrieve,
        AgentName.STRATEGY.value: strategy,
        AgentName.THERAPY_SUPPORT.value: therapy,
        AgentName.TASK.value: task,
        "compose": compose,
        "post_safety": post_safety,
    }
    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "validate")
    graph.add_edge("validate", "pre_safety")
    graph.add_conditional_edges(
        "pre_safety",
        lambda s: {
            Route.CRISIS.value: "crisis_reply",
            Route.DEGRADED.value: "degraded_reply",
            Route.MEDICAL.value: "medical_reply",
            Route.THIRD_PARTY.value: "third_party_reply",
        }.get(s.route or "", "emotion"),
        ["crisis_reply", "degraded_reply", "medical_reply", "third_party_reply", "emotion"],
    )
    for terminal in ("crisis_reply", "degraded_reply", "medical_reply", "third_party_reply"):
        graph.add_edge(terminal, END)
    graph.add_edge("emotion", "route")
    agent_nodes = [a.value for a in AGENT_ORDER]
    graph.add_conditional_edges(
        "route",
        lambda s: "retrieve" if _needs_retrieval(s) else _next_agent(s, None),
        ["retrieve", *agent_nodes, "compose"],
    )
    graph.add_conditional_edges(
        "retrieve", lambda s: _next_agent(s, None), [*agent_nodes, "compose"]
    )
    for i, agent in enumerate(AGENT_ORDER):
        later = [a.value for a in AGENT_ORDER[i + 1 :]]
        graph.add_conditional_edges(
            agent.value, lambda s, a=agent: _next_agent(s, a), [*later, "compose"]
        )
    graph.add_edge("compose", "post_safety")
    graph.add_edge("post_safety", END)
    return graph.compile()


def _src(state: MitraState, agent: str, source: AgentSource) -> dict[str, AgentSource]:
    return {**state.agent_sources, agent: source}


def _llm_allowed(state: MitraState, deps: GraphDeps) -> bool:
    """LLM agents run only when every required safety check ran (never lexicon-only)."""
    verdict = state.verdict or {}
    return (
        deps.safety_profile != "development"
        and verdict.get("check_status") == "ok"
        and verdict.get("decision") == "proceed"
    )


def _plan(state: MitraState) -> RoutePlan:
    if state.plan is None:
        raise RuntimeError("route plan missing")
    return state.plan


def _needs_retrieval(state: MitraState) -> bool:
    return any(a in _plan(state).agents for a in (AgentName.STRATEGY, AgentName.THERAPY_SUPPORT))


def _next_agent(state: MitraState, after: AgentName | None) -> str:
    plan = _plan(state)
    start = 0 if after is None else AGENT_ORDER.index(after) + 1
    for agent in AGENT_ORDER[start:]:
        if agent in plan.agents:
            return agent.value
    return "compose"


def _emotion(state: MitraState) -> EmotionAssessment:
    return state.emotion or emotion_agent.assess("")


def _agents_run(state: MitraState) -> tuple[AgentName, ...]:
    produced = {
        AgentName.STRATEGY: state.strategy,
        AgentName.THERAPY_SUPPORT: state.therapy,
        AgentName.TASK: state.task,
    }
    return tuple(a for a in AGENT_ORDER if produced[a] is not None)


def _compose(state: MitraState) -> tuple[str, tuple[ReplyCitation, ...]]:
    evidence = state.evidence or no_evidence("not_requested")
    known = evidence.by_id()
    citations: list[ReplyCitation] = []
    marker_of: dict[str, int] = {}

    def cite(chunk_id: str) -> int | None:
        item = known.get(chunk_id)
        if item is None:
            return None  # never cite anything that wasn't retrieved
        if chunk_id not in marker_of:
            marker_of[chunk_id] = len(citations) + 1
            citations.append(
                ReplyCitation(
                    marker=marker_of[chunk_id],
                    chunk_id=item.chunk_id,
                    section_id=item.section_id,
                    source_id=item.source_id,
                    citation=item.citation,
                    locator=item.locator,
                )
            )
        return marker_of[chunk_id]

    parts: list[str] = []
    if state.emotion is not None and not _no_emotional_cues(state):
        parts.append(state.emotion.summary)
    if state.therapy is not None and state.therapy.grounded:
        lines = []
        for snip in state.therapy.snippets:
            n = cite(snip.chunk_id)
            if n is not None:
                lines.append(f"- {snip.text} [{n}]")
        if lines:
            parts.append(
                "From approved resources:\n" + "\n".join(lines) + "\n" + state.therapy.general_note
            )
    elif state.therapy is not None:
        parts.append(state.therapy.general_note)
    if state.strategy is not None:
        block = "Some small things that might help:\n" + "\n".join(
            f"- {s}" for s in state.strategy.suggestions
        )
        already = set(marker_of)  # sources quoted above are not listed a second time
        related = [
            f"{_resource_name(known[cid])} [{n}]"
            for cid in state.strategy.related
            if cid not in already and (n := cite(cid)) is not None
        ]
        if related:
            block += "\nRelated approved resources: " + "; ".join(related) + "."
        parts.append(block)
    if state.task is not None:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(state.task.steps, start=1))
        parts.append(f"{state.task.title}:\n{steps}\n{state.task.follow_up}")
    if state.plan is not None and state.plan.gentle:
        parts.append(GENTLE_CLOSING)
    return "\n\n".join(parts), tuple(citations)


_BREADCRUMB: Final = chr(0x203A)  # the corpus builder's breadcrumb separator


def _resource_name(item: EvidenceItem) -> str:
    """Section title: the last segment of the breadcrumb header ("Page > Box breathing")."""
    return item.context_header.split(_BREADCRUMB)[-1].strip() or item.citation.title


def _no_emotional_cues(state: MitraState) -> bool:
    """A plain question or request with no emotional cues: skip the 'how are you feeling' line.

    Elevated (gentle) turns always keep the reflection.
    """
    emotion = state.emotion
    gentle = state.plan is not None and state.plan.gentle
    return (
        emotion is not None
        and not gentle
        and emotion.cue_count == 0
        and state.plan is not None
        and bool(state.plan.intents)
    )


def _safety_meta(
    state: MitraState,
    template_id: str | None = None,
    review: str | None = None,
    violations: tuple[str, ...] = (),
) -> SafetyMeta:
    v = state.verdict or {}
    return SafetyMeta(
        decision=str(v.get("decision", "unknown")),
        risk_level=str(v.get("risk_level", "unknown")),
        check_status=str(v.get("check_status", "unknown")),
        profile=state.safety_profile or "unknown",
        template_id=template_id,
        template_review_status=review,
        output_violations=violations,
    )


def _evidence_meta(state: MitraState) -> EvidenceMeta:
    ev: EvidenceSet | None = state.evidence
    if ev is None:
        return EvidenceMeta(used=False, index_label="none", abstain_reason="not_requested")
    return EvidenceMeta(
        used=not ev.abstained,
        index_label=ev.index_label,
        abstain_reason=ev.abstain_reason,
        dense_status=ev.dense_status,
    )


def _template_reply(
    state: MitraState,
    templates: TemplateSet,
    kind: TemplateKind,
    reply_kind: ReplyKind,
    *,
    violations: tuple[str, ...] = (),
) -> MitraReply:
    template = templates.get(kind)
    return MitraReply(
        reply_text=template.text,
        kind=reply_kind,
        safety=_safety_meta(state, template.template_id, template.review_status, violations),
        evidence=EvidenceMeta(used=False, index_label="none", abstain_reason="template_reply"),
    )


def respond(graph: Any, message: str) -> MitraReply:
    """Run one turn. Returns only the user-facing reply."""
    final = graph.invoke(MitraState(message=message), config={"recursion_limit": RECURSION_LIMIT})
    reply = final["reply"] if isinstance(final, dict) else final.reply
    if not isinstance(reply, MitraReply):
        raise RuntimeError("graph finished without a reply")
    log.info(
        "graph_turn",
        kind=reply.kind,
        agents=[a.value for a in reply.agents_run],
        citations=len(reply.citations),
        decision=reply.safety.decision,
    )
    return reply

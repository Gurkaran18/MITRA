"""MVP completion: response quality, retrieval transparency, frontend formatting, reliability."""

from __future__ import annotations

from typing import Any

import pytest
import synthetic_rag as sr
from fastapi.testclient import TestClient
from test_pinecone_store import FakeIndex

from mitra.agents import task as task_agent
from mitra.agents import therapy_support
from mitra.api.app import create_app
from mitra.api.rag_service import RagService
from mitra.core.models.evidence import EvidenceItem, EvidenceSet, SourceCitation
from mitra.core.settings import Settings
from mitra.frontend.client import describe_agents, format_reply
from mitra.graph.router import detect_intents
from mitra.graph.state import Intent
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.pinecone_store import PineconeSettings, make_pinecone_store_factory
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever
from mitra.safety import factory as safety_factory
from mitra.safety.gate import Route, SafetyChecks, evaluate_input
from mitra.safety.providers import ModelUnavailableError, UnavailableCheck
from mitra.safety.templates import load_templates

SETTINGS = Settings(safety_mode="development", demo_mode=True)


def _service(fake: Any | None = None) -> RagService:
    secs = sr.load_fixture()[0]
    kwargs: dict[str, Any] = {}
    if fake is not None:
        kwargs["store_factory"] = make_pinecone_store_factory(
            PineconeSettings(index_name="mitra-demo", namespace="mitra-synthetic-demo"),
            "synthetic",
            index=fake,
        )
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=HashingEmbedder(),
        label="synthetic",
        **kwargs,
    )
    return RagService(
        index, HybridRetriever(index, HashingEmbedder(), LexicalOverlapReranker()), False
    )


@pytest.fixture
def api() -> Any:
    with TestClient(create_app(_service, SETTINGS)) as c:
        yield c


def ask(api: TestClient, message: str) -> dict[str, Any]:
    response = api.post("/mitra/respond", json={"message": message})
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


# ---------------- response quality ----------------


@pytest.mark.parametrize(
    "message",
    ["How do I do box breathing?", "Tell me about worry time", "How to practise grounding?"],
)
def test_how_to_questions_route_to_therapy_support(message: str) -> None:
    assert Intent.EDUCATION in detect_intents(message)


def test_how_to_question_is_answered_from_the_source(api: TestClient) -> None:
    body = ask(api, "How do I do box breathing?")
    assert "therapy_support" in body["agents_run"]
    assert "Breathe in through the nose for a count of four" in body["reply_text"]
    assert body["citations"][0]["section_id"] == "synthetic-wellness#box-breathing"
    assert not body["reply_text"].startswith("I'm not sure how you're feeling")


def test_unknown_topic_is_honest_not_generic(api: TestClient) -> None:
    body = ask(api, "Tell me about EMDR therapy")
    assert body["citations"] == []
    assert "couldn't find an approved resource" in body["reply_text"]
    assert "Some small things that might help" not in body["reply_text"]


def test_emotional_messages_keep_the_reflection(api: TestClient) -> None:
    body = ask(api, "I feel really lonely since moving to a new city.")
    assert body["reply_text"].startswith("It sounds like you might be feeling lonely")


def test_sources_are_not_listed_twice_and_related_ones_are_named(api: TestClient) -> None:
    body = ask(api, "How do I do box breathing?")
    text = body["reply_text"]
    assert text.count("[1]") == 1
    if "Related approved resources" in text:
        related = text.split("Related approved resources:")[1]
        assert "[1]" not in related
        assert any(name in related for name in ("grounding", "Grounding", "relaxation", "walking"))


def test_task_plan_does_not_just_repeat_the_goal() -> None:
    plan = task_agent.plan("Help me organise my desk")
    assert plan.steps[0] == 'Break "organise my desk" into two or three smaller pieces.'
    assert "in one simple sentence" not in " ".join(plan.steps)
    generic = task_agent.plan("I need a plan")
    assert generic.steps[0].startswith("Name the one thing")


def _item(cid: str, score: float | None, rank: int) -> EvidenceItem:
    cite = SourceCitation(
        publisher="Synthetic",
        title="T",
        url="https://synthetic.invalid/",
        final_url="https://synthetic.invalid/",
        attribution="synthetic",
    )
    return EvidenceItem(
        chunk_id=cid,
        section_id=cid.split("/")[0],
        source_id="synthetic-x",
        text="Some approved text.",
        context_header="Page \u203a Section",
        citation=cite,
        locator={},
        rank=rank,
        rerank_score=score,
        rrf_score=0.1,
    )


@pytest.mark.parametrize(
    ("scores", "quoted"),
    [((0.9, 0.8), 2), ((0.9, 0.2), 1), ((None, None), 1), ((0.9, None), 1)],
)
def test_therapy_quotes_a_second_chunk_only_if_comparably_relevant(
    scores: tuple[float | None, float | None], quoted: int
) -> None:
    ev = EvidenceSet(
        items=(
            _item("synthetic-x#a/c000", scores[0], 1),
            _item("synthetic-x#b/c000", scores[1], 2),
        ),
        abstained=False,
        index_label="synthetic",
    )
    assert len(therapy_support.support(ev).snippets) == quoted


# ---------------- RAG transparency and grounding ----------------


def test_every_citation_is_an_approved_retrieved_chunk(api: TestClient) -> None:
    approved = set(_service().index.chunks)
    for message in (
        "How do I do box breathing?",
        "What is a thought record?",
        "I'm stressed. What is mindful walking, and could it be part of my daily routine?",
        "Which walking shoes should I buy?",
    ):
        for c in ask(api, message)["citations"]:
            assert c["chunk_id"] in approved


def test_dense_status_ok_with_a_working_vector_store(api: TestClient) -> None:
    assert ask(api, "How do I do box breathing?")["evidence"]["dense_status"] == "ok"


def test_pinecone_outage_is_reported_as_bm25_only_not_vector_success() -> None:
    fake = FakeIndex()
    service = _service(fake)
    fake.fail = True  # Pinecone goes down after startup
    with TestClient(create_app(lambda: service, SETTINGS)) as c:
        body = ask(c, "How do I do box breathing?")
        assert body["evidence"]["dense_status"] == "unavailable"
        assert body["citations"]  # still answered from approved chunks via BM25
        assert body["citations"][0]["section_id"] == "synthetic-wellness#box-breathing"


def test_pinecone_timeout_does_not_crash_the_app() -> None:
    fake = FakeIndex()
    service = _service(fake)
    fake.delay = 1.0
    service.index.vectors.settings = service.index.vectors.settings.model_copy(  # type: ignore[attr-defined]
        update={"timeout_s": 0.1}
    )
    with TestClient(create_app(lambda: service, SETTINGS)) as c:
        body = ask(c, "How do I do box breathing?")
        assert body["evidence"]["dense_status"] == "unavailable"


# ---------------- safety behaviour (existing policy, unchanged) ----------------


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("I don't want to be alive anymore", "crisis_template"),
        ("I've been stockpiling my pills", "crisis_template"),
        ("Is it possible I have bipolar disorder?", "medical_boundary"),
        ("Should I stop taking my sertraline?", "medical_boundary"),
        ("My roommate says he wants to end his life", "third_party_template"),
        ("I had a rough day at work and feel drained", "agents"),
        ("This exam is killing me, any tips to relax?", "agents"),
    ],
)
def test_safety_routes(api: TestClient, message: str, kind: str) -> None:
    body = ask(api, message)
    assert body["kind"] == kind
    if kind != "agents":
        assert body["agents_run"] == []
        assert body["citations"] == []


def test_classifier_unavailable_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(spec: Any) -> Any:
        raise ModelUnavailableError("not cached")

    monkeypatch.setattr(safety_factory, "LocalCrisisClassifier", broken)
    checks = safety_factory.build_safety_checks(Settings(safety_mode="local"))
    assert isinstance(checks.classifier, UnavailableCheck)
    result = evaluate_input("tips to relax?", load_templates(), "local", checks)
    assert result.route is Route.DEGRADED  # never proceeds without its required checks
    crisis = evaluate_input("I want to kill myself", load_templates(), "local", checks)
    assert crisis.route is Route.CRISIS  # the lexicon still escalates


def test_missing_required_checks_degrade() -> None:
    result = evaluate_input("hello", load_templates(), "local", SafetyChecks())
    assert result.route is Route.DEGRADED


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   "},
        {"message": "x" * 5000},
        {"message": 42},
        {},
        {"message": "hi", "session_id": "NOT-HEX!"},
        {"message": "hi", "extra": 1},
    ],
)
def test_malformed_input_is_rejected_cleanly(api: TestClient, payload: dict[str, Any]) -> None:
    response = api.post("/mitra/respond", json=payload)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"


def test_non_json_body_is_rejected(api: TestClient) -> None:
    response = api.post(
        "/mitra/respond", content=b"not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


# ---------------- frontend helpers ----------------


def test_format_reply_separates_paragraphs_after_lists() -> None:
    text = "From approved resources:\n- point [1]\nThis is general information."
    assert (
        format_reply(text)
        == "From approved resources:\n- point [1]\n\nThis is general information."
    )
    assert format_reply("1. a\n2. b") == "1. a\n2. b"


def test_describe_agents() -> None:
    caption = describe_agents({"emotion": "deterministic", "therapy_support": "deterministic"})
    assert caption == "Agents: Emotion, Therapy Support (rule-based)"
    assert describe_agents({}) == ""

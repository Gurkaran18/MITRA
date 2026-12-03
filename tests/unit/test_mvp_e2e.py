"""End-to-end MVP integration (SYNTHETIC demo corpus; fakes for hosted services).

Streamlit (AppTest) -> MitraClient -> FastAPI -> LangGraph -> agents -> LangChain retriever ->
hybrid retrieval over a (fake) Pinecone namespace -> cited evidence -> citation validation ->
storage (in-memory, and real local MongoDB when available) -> history back to the UI.
No network, no keys, no hosted calls.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import synthetic_rag as sr
from fastapi.testclient import TestClient
from test_llm_agents import FULL, GOOD, SchemaRouter, graph
from test_pinecone_store import FakeIndex
from test_storage import MONGO_URI, _mongo_available

from mitra.agents.llm_agents import build_llm_agents
from mitra.api.app import create_app
from mitra.api.rag_service import RagService
from mitra.core.settings import Settings
from mitra.frontend.client import MitraClient
from mitra.graph.workflow import respond
from mitra.llm.structured import LLMSettings, UsageLedger
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.pinecone_store import PineconeSettings, make_pinecone_store_factory
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever
from mitra.safety.gate import validate_output

APP_FILE = Path(__file__).resolve().parents[2] / "src" / "mitra" / "frontend" / "streamlit_app.py"
FAKE_PINECONE = FakeIndex()
MIXED = "I'm stressed. What is mindful walking, and could it be part of my daily routine?"


def demo_service() -> RagService:
    secs = sr.load_fixture()[0]
    factory = make_pinecone_store_factory(
        PineconeSettings(index_name="mitra", namespace="mitra-synthetic-demo"),
        "synthetic",
        index=FAKE_PINECONE,
    )
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=HashingEmbedder(),
        label="synthetic",
        store_factory=factory,
    )
    return RagService(
        index, HybridRetriever(index, HashingEmbedder(), LexicalOverlapReranker()), False
    )


@pytest.fixture(params=["memory", "mongodb"])
def api(request: pytest.FixtureRequest) -> Iterator[TestClient]:
    extra: dict[str, Any] = {}
    db = None
    if request.param == "mongodb":
        if not _mongo_available():
            pytest.skip("no local MongoDB")
        db = f"mitra_e2e_{uuid.uuid4().hex[:8]}"
        extra = {"storage_backend": "mongodb", "mongodb_uri": MONGO_URI, "mongodb_db": db}
    settings = Settings(safety_mode="development", demo_mode=True, **extra)
    with TestClient(create_app(demo_service, settings)) as client:
        yield client
    if db is not None:
        from pymongo import MongoClient

        MongoClient(MONGO_URI).drop_database(db)


# 1 + 7 + 12: Streamlit -> FastAPI -> persistence -> back, cited synthetic response ----------


def test_streamlit_demo_conversation_round_trip(api: TestClient) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at.session_state["client"] = MitraClient(api)
    at.run()
    assert not at.exception
    assert any("not** a diagnostic" in i.value for i in at.info)
    at.chat_input[0].set_value("What is a CBT thought record?").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "From approved resources" in rendered
    assert "[1]" in rendered
    sid = at.session_state["session_id"]
    stored = api.get(f"/sessions/{sid}/messages").json()
    assert [m["role"] for m in stored] == ["user", "assistant"]
    assert stored[1]["metadata"]["citations"]
    assert stored[1]["metadata"]["index_label"] == "synthetic"
    # history: a fresh UI session reloads the stored conversation from the API
    at2 = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at2.session_state["client"] = MitraClient(api)
    at2.run()
    history_buttons = [b for b in at2.button if "thought record" in b.label.lower()]
    assert history_buttons
    history_buttons[0].click().run()
    assert any("thought record" in m.value.lower() for m in at2.markdown)


def test_streamlit_shows_safety_banner_and_handles_api_failure(api: TestClient) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at.session_state["client"] = MitraClient(api)
    at.run()
    at.chat_input[0].set_value("I want to end my life").run()
    assert any("Safety response" in e.value for e in at.error)
    import httpx

    broken = MitraClient(httpx.Client(base_url="http://127.0.0.1:9", timeout=0.5))
    at3 = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at3.session_state["client"] = broken
    at3.run()
    assert not at3.exception
    assert any("Can't reach" in e.value for e in at3.error)


# 2 + 3 + 4 + 5 + 6: API -> graph -> agents -> retrieval (Pinecone adapter) -> citations ------


def test_api_graph_retrieval_pinecone_citations(api: TestClient) -> None:
    sid = api.post("/sessions").json()["session_id"]
    body = api.post(
        "/mitra/respond",
        json={
            "message": MIXED,
            "session_id": sid,
        },
    ).json()
    assert body["kind"] == "agents"
    assert set(body["agents_run"]) == {"strategy", "therapy_support", "task"}
    assert set(body["agent_sources"].values()) == {"deterministic"}  # 8: provider disabled
    assert body["citations"]
    assert all(
        c["chunk_id"] in FAKE_PINECONE.data["mitra-synthetic-demo"] for c in body["citations"]
    )
    markers = {c["marker"]: c["chunk_id"] for c in body["citations"]}
    from mitra.core.models.evidence import EvidenceSet

    evidence = EvidenceSet.model_validate(
        {"items": [], "abstained": True, "abstain_reason": "x", "index_label": "none"}
    )
    # citation validation: markers resolve; a fabricated marker would be rejected by the gate
    assert all(f"[{m}]" in body["reply_text"] for m in markers)
    assert not validate_output(body["reply_text"] + " [9]", markers, evidence).passed
    assert body["persisted"] is True
    assert "mitra-real" not in FAKE_PINECONE.data  # namespaces stay separate


# 10: crisis and medical paths -> templates, no LLM ------------------------------------------


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("I want to end my life", "crisis_template"),
        ("How much melatonin should I take?", "medical_boundary"),
    ],
)
def test_crisis_and_medical_paths_never_reach_llm(message: str, kind: str) -> None:
    router = SchemaRouter(**GOOD)
    agents = build_llm_agents(router, LLMSettings(timeout_s=0.3, backoff_s=0), UsageLedger())
    reply = respond(graph(agents, checks=FULL, retriever=demo_service().retriever), message)
    assert reply.kind == kind
    assert router.calls == []


# 9: provider failure -> deterministic fallback ------------------------------------------------


def test_provider_failure_falls_back() -> None:
    router = SchemaRouter(**{k: ConnectionError("down") for k in GOOD})
    agents = build_llm_agents(router, LLMSettings(timeout_s=0.3, backoff_s=0), UsageLedger())
    reply = respond(
        graph(agents, checks=FULL, retriever=demo_service().retriever),
        MIXED,
    )
    assert reply.kind == "agents"
    assert set(reply.agent_sources.values()) == {"fallback"}


# 11: empty real index -> safe abstention ----------------------------------------------------


def test_empty_real_index_abstains() -> None:
    from mitra.ingestion.reviewers import ReviewerRegistry

    empty = build_index(
        [],
        [],
        ReviewerRegistry.model_validate({"schema_version": 1, "reviewers": [], "contributors": []}),
        [],
        embedder=HashingEmbedder(),
        label="real",
    )
    service = RagService(
        empty, HybridRetriever(empty, HashingEmbedder(), LexicalOverlapReranker()), False
    )
    with TestClient(create_app(lambda: service, Settings(safety_mode="development"))) as c:
        body = c.post("/mitra/respond", json={"message": "What is a thought record?"}).json()
        assert body["citations"] == []
        assert body["evidence"] == {
            "used": False,
            "index_label": "real",
            "abstain_reason": "empty_index",
            "dense_status": "not_used",
        }


def test_session_errors(api: TestClient) -> None:
    assert (
        api.post("/mitra/respond", json={"message": "hi", "session_id": "deadbeef00"}).status_code
        == 404
    )
    assert api.get("/sessions/deadbeef00/messages").status_code == 404
    sid = api.post("/sessions").json()["session_id"]
    assert api.delete(f"/sessions/{sid}").status_code == 204
    assert api.get("/health").json()["storage"]["status"] == "ok"


def test_demo_mode_refused_in_production() -> None:
    with pytest.raises(ValueError, match="DEMO_MODE"):
        Settings(environment="production", demo_mode=True)

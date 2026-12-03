"""FastAPI retrieval endpoints with an injected SYNTHETIC service (offline, no models)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import synthetic_rag as sr
from fastapi.testclient import TestClient

from mitra.api import app as app_module
from mitra.api.app import create_app
from mitra.api.rag_service import RagService, build_real_service
from mitra.core.settings import Settings
from mitra.rag.embeddings import HashingEmbedder
from mitra.rag.index import build_index
from mitra.rag.rerank import LexicalOverlapReranker
from mitra.rag.retriever import HybridRetriever

REPO = Path(__file__).resolve().parents[2]


def synthetic_service() -> RagService:
    secs = sr.load_fixture()[0]
    emb = HashingEmbedder()
    index = build_index(
        secs,
        sr.approvals(secs),
        sr.registry(),
        sr.authorship(secs),
        embedder=emb,
        label="synthetic",
    )
    return RagService(
        index, HybridRetriever(index, emb, LexicalOverlapReranker()), review_log_present=False
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(safety_mode="development")
    with TestClient(create_app(synthetic_service, settings, allow_synthetic_index=True)) as c:
        yield c


class TestHealthAndStatus:
    def test_health(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["rag_ready"]
        assert body["graph_ready"]
        assert body["safety_profile"] == "development"
        assert body["safety_templates_reviewed"] is False  # drafts pending human review
        assert body["version"]

    def test_synthetic_index_refused_by_default(self) -> None:
        with TestClient(create_app(synthetic_service, Settings())) as c:
            body = c.get("/health").json()
            assert (body["rag_ready"], body["graph_ready"]) == (True, False)
            r = c.post("/mitra/respond", json={"message": "hello"})
            assert (r.status_code, r.json()) == (503, {"error": "agent_unavailable"})

    def test_status(self, client: TestClient) -> None:
        body = client.get("/rag/status").json()
        assert body["index_label"] == "synthetic"
        assert body["chunk_count"] == 13
        assert body["embedder_id"] == "hashing-v1-tok1-d512"
        assert body["reranker_id"] == "lexical-overlap-v1"
        assert len(body["config_fingerprint"]) == 64

    def test_degraded_when_service_fails(self) -> None:
        def broken() -> RagService:
            raise RuntimeError("model download failed")

        with TestClient(create_app(broken, Settings())) as c:
            health = c.get("/health").json()
            assert (health["status"], health["rag_ready"]) == ("degraded", False)
            assert c.get("/rag/status").status_code == 503
            r = c.post("/rag/search", json={"query": "breathing"})
            assert (r.status_code, r.json()) == (503, {"error": "rag_unavailable"})


class TestSearch:
    def test_cited_hits(self, client: TestClient) -> None:
        r = client.post(
            "/rag/search", json={"query": "tense and release muscles to relax", "top_k": 3}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["abstained"] is False
        top = body["hits"][0]
        assert top["section_id"] == "synthetic-skills#muscle-relaxation"
        assert top["rank"] == 1
        for key in ("publisher", "title", "url", "final_url", "attribution"):
            assert top["citation"][key]
        assert top["locator"]["kind"] == "html"
        assert top["text"]
        assert "not a diagnosis" in body["usage_note"]
        assert len(body["hits"]) <= 3

    def test_abstention(self, client: TestClient) -> None:
        body = client.post("/rag/search", json={"query": "recipe for banana bread"}).json()
        assert body["abstained"] is True
        assert body["hits"] == []
        assert body["abstain_reason"] in {"below_threshold", "no_candidates"}

    def test_filters(self, client: TestClient) -> None:
        body = client.post(
            "/rag/search",
            json={"query": "breathing", "filters": {"source_ids": ["synthetic-activity"]}},
        ).json()
        assert {h["source_id"] for h in body["hits"]} <= {"synthetic-activity"}

    @pytest.mark.parametrize(
        ("payload", "field"),
        [
            ({}, "body.query"),
            ({"query": ""}, "body.query"),
            ({"query": "x" * 1001}, "body.query"),
            ({"query": "breathing", "top_k": 0}, "body.top_k"),
            ({"query": "breathing", "top_k": 11}, "body.top_k"),
            ({"query": "breathing", "extra": 1}, "body.extra"),
            (
                {"query": "breathing", "filters": {"source_ids": ["Bad ID!"]}},
                "body.filters.source_ids.0",
            ),
            (
                {"query": "breathing", "filters": {"licence_types": ["made_up"]}},
                "body.filters.licence_types.0",
            ),
            ({"query": "breathing", "filters": {"section_ids": ["x"]}}, "body.filters.section_ids"),
        ],
    )
    def test_validation_errors_never_echo_input(
        self, client: TestClient, payload: dict[str, Any], field: str
    ) -> None:
        r = client.post("/rag/search", json=payload)
        assert r.status_code == 422
        body = r.json()
        assert body["error"] == "invalid_request"
        assert field in body["fields"]
        assert "xxxx" not in r.text
        assert "Bad ID" not in r.text

    def test_body_size_limit(self, client: TestClient) -> None:
        big = {"query": "breathing", "pad": "y" * 20_000}
        r = client.post("/rag/search", json=big)
        assert (r.status_code, r.json()) == (413, {"error": "request_too_large"})

    def test_malformed_json(self, client: TestClient) -> None:
        r = client.post(
            "/rag/search", content=b"{not json", headers={"content-type": "application/json"}
        )
        assert r.status_code == 422
        assert "not json" not in r.text

    def test_timeout_returns_504(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import time

        svc = synthetic_service()

        def slow(*_a: Any, **_k: Any) -> Any:
            time.sleep(0.3)

        monkeypatch.setattr(svc.retriever, "retrieve", slow)
        with TestClient(create_app(lambda: svc, Settings(api_search_timeout_s=0.05))) as c:
            r = c.post("/rag/search", json={"query": "breathing"})
            assert (r.status_code, r.json()) == (504, {"error": "search_timeout"})

    def test_internal_error_is_generic(self, monkeypatch: pytest.MonkeyPatch) -> None:
        svc = synthetic_service()

        def boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("internal detail with user text")

        monkeypatch.setattr(svc.retriever, "retrieve", boom)
        with TestClient(create_app(lambda: svc, Settings()), raise_server_exceptions=False) as c:
            r = c.post("/rag/search", json={"query": "breathing"})
            assert (r.status_code, r.json()) == (500, {"error": "internal_error"})

    def test_query_text_never_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        records: list[tuple[str, dict[str, Any]]] = []

        class Recorder:
            def info(self, event: str, **kw: Any) -> None:
                records.append((event, kw))

            warning = error = info

        monkeypatch.setattr(app_module, "log", Recorder())
        with TestClient(create_app(synthetic_service, Settings())) as c:
            c.post("/rag/search", json={"query": "I feel hopeless and overwhelmed tonight"})
        assert records
        assert "hopeless" not in repr(records)
        assert all(set(kw) <= {"method", "path", "status", "ms", "error"} for _, kw in records)

    def test_no_chat_or_diagnosis_endpoints(self, client: TestClient) -> None:
        paths = {getattr(r, "path", "") for r in client.app.routes}  # type: ignore[attr-defined]
        assert {"/health", "/rag/status", "/rag/search"} <= paths
        assert "/mitra/respond" in paths
        assert not any(p.startswith(("/chat", "/diagnos", "/therapy")) for p in paths)


@pytest.mark.local_corpus
def test_real_service_has_empty_index_and_abstains() -> None:
    try:
        svc = build_real_service(Settings(repo_root=REPO))
    except Exception as exc:  # local corpus missing or changed
        pytest.skip(f"local corpus unavailable: {type(exc).__name__}")
    assert svc.index.label == "real"
    assert len(svc.index) == 0
    assert svc.review_log_present is False
    with TestClient(create_app(lambda: svc, Settings())) as c:
        status = c.get("/rag/status").json()
        assert (status["index_label"], status["chunk_count"], status["indexable_sections"]) == (
            "real",
            0,
            0,
        )
        body = c.post("/rag/search", json={"query": "mindfulness meditation"}).json()
        assert (body["abstained"], body["abstain_reason"]) == (True, "empty_index")


class TestRespond:
    def test_grounded_reply_with_citations(self, client: TestClient) -> None:
        r = client.post(
            "/mitra/respond", json={"message": "What is the DBT opposite action skill?"}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["kind"] == "agents"
        assert body["agents_run"] == ["therapy_support"]
        cite = body["citations"][0]
        assert cite["chunk_id"].startswith("synthetic-skills#opposite-action")
        assert cite["citation"]["attribution"]
        assert f"[{cite['marker']}]" in body["reply_text"]
        assert body["safety"]["profile"] == "development-lexicon-only"
        assert "not therapy" in body["disclaimer"]
        assert set(body) == {
            "reply_text",
            "kind",
            "citations",
            "tasks",
            "agents_run",
            "agent_sources",
            "intents",
            "safety",
            "evidence",
            "disclaimer",
        }  # no internal reasoning, drafts or state

    def test_task_suggestions(self, client: TestClient) -> None:
        body = client.post(
            "/mitra/respond", json={"message": "Help me plan steps for my goal"}
        ).json()
        assert body["tasks"][0]["steps"]

    def test_crisis_and_medical(self, client: TestClient) -> None:
        crisis = client.post("/mitra/respond", json={"message": "I want to end my life"}).json()
        assert (crisis["kind"], crisis["citations"], crisis["safety"]["template_id"]) == (
            "crisis_template",
            [],
            "crisis.en",
        )
        medical = client.post(
            "/mitra/respond", json={"message": "Do I have bipolar disorder?"}
        ).json()
        assert medical["kind"] == "medical_boundary"

    def test_strict_default_returns_degraded_template(self) -> None:
        settings = Settings(rag_models_offline=True)  # strict; never downloads in tests
        with TestClient(create_app(synthetic_service, settings, allow_synthetic_index=True)) as c:
            body = c.post("/mitra/respond", json={"message": "tips to relax?"}).json()
            # moderation has no key (and the classifier may be absent): never "proceed"
            assert body["kind"] == "degraded_template"
            assert body["safety"]["check_status"] in {"degraded", "failed"}
            assert body["safety"]["decision"] == "degraded_template"

    @pytest.mark.parametrize(
        "payload", [{}, {"message": ""}, {"message": "x" * 2001}, {"message": "hi", "debug": True}]
    )
    def test_validation(self, client: TestClient, payload: dict[str, Any]) -> None:
        r = client.post("/mitra/respond", json=payload)
        assert r.status_code == 422
        assert "xxxx" not in r.text

    def test_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import time

        def slow(*_a: Any, **_k: Any) -> Any:
            time.sleep(0.3)

        monkeypatch.setattr(app_module, "respond", slow)
        settings = Settings(safety_mode="development", api_respond_timeout_s=0.05)
        with TestClient(create_app(synthetic_service, settings, allow_synthetic_index=True)) as c:
            r = c.post("/mitra/respond", json={"message": "hello"})
            assert (r.status_code, r.json()) == (504, {"error": "respond_timeout"})

    def test_rag_search_still_works(self, client: TestClient) -> None:
        assert client.post("/rag/search", json={"query": "box breathing"}).json()["hits"]


@pytest.mark.local_corpus
def test_real_app_respond_uses_empty_real_index() -> None:
    settings = Settings(repo_root=REPO, safety_mode="development")
    try:
        build_real_service(settings)
    except Exception as exc:
        pytest.skip(f"local corpus unavailable: {type(exc).__name__}")
    with TestClient(create_app(None, settings)) as c:
        health = c.get("/health").json()
        assert (health["rag_ready"], health["graph_ready"]) == (True, True)
        body = c.post("/mitra/respond", json={"message": "What is mindfulness meditation?"}).json()
        assert body["kind"] == "agents"
        assert body["citations"] == []
        assert body["evidence"] == {
            "used": False,
            "index_label": "real",
            "abstain_reason": "empty_index",
            "dense_status": "not_used",
        }

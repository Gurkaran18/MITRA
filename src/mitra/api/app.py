"""FastAPI retrieval API (Phase 2): health, index status and cited search.

Run locally: ``uvicorn mitra.api.app:app`` (needs the ``api`` extra).

* ``GET /health``      process health and whether the retrieval service is ready.
* ``GET /rag/status``  index label, chunk count, model IDs, fingerprints.
* ``POST /rag/search`` bounded query, top-K and metadata filters -> ranked cited hits
                       or an explicit abstention (``RagResult``).
* ``POST /mitra/respond`` one message -> the agent graph's user-facing ``MitraReply``
                       (reply text, citations from retrieved evidence, task suggestions,
                       safe metadata). No internal reasoning is returned.

Safety: request bodies are capped (413), search runs with a timeout (504), errors
are generic codes, validation errors list field paths only (never the submitted
values), and message/query text is never logged. No therapy or diagnosis endpoints.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, StringConstraints
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mitra import __version__
from mitra.api.rag_service import RagService, build_real_service
from mitra.core.models.base import MitraModel
from mitra.core.settings import Settings, get_settings
from mitra.graph.state import MAX_GRAPH_MESSAGE_CHARS, MitraReply
from mitra.graph.workflow import GraphDeps, build_graph, respond
from mitra.ingestion.registry import LicenceType
from mitra.llm.factory import LLMRuntime, build_llm_runtime
from mitra.llm.structured import turn_deadline
from mitra.observability.logging import get_logger
from mitra.rag.retriever import RagResult, RetrievalFilters
from mitra.safety.factory import build_safety_checks
from mitra.safety.templates import load_templates
from mitra.storage.models import AssistantMetadata, Session, StoredCitation
from mitra.storage.models import Message as StoredMessage
from mitra.storage.repository import SessionNotFoundError, StorageError, build_repository

log = get_logger(component="api")

SourceIdStr = Annotated[
    str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=80)
]
MAX_TOP_K = 10


class SearchFilters(MitraModel):
    source_ids: tuple[SourceIdStr, ...] | None = Field(default=None, max_length=20)
    exclude_source_ids: tuple[SourceIdStr, ...] = Field(default=(), max_length=20)
    licence_types: tuple[LicenceType, ...] | None = Field(default=None, max_length=8)


class SearchRequest(MitraModel):
    query: str = Field(min_length=1, max_length=1000, repr=False)
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)
    filters: SearchFilters | None = None


class BodyLimitMiddleware:
    """Reject request bodies over ``max_bytes`` (declared or streamed) with 413."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            await _error(send, 413, "request_too_large")
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    raise _BodyTooLargeError
            return message

        try:
            await self.app(scope, limited, send)
        except _BodyTooLargeError:
            await _error(send, 413, "request_too_large")


class _BodyTooLargeError(Exception):
    pass


async def _error(send: Send, status: int, code: str) -> None:
    body = ('{"error":"' + code + '"}').encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class RespondRequest(MitraModel):
    message: str = Field(min_length=1, max_length=MAX_GRAPH_MESSAGE_CHARS, repr=False)
    # optional: persist this turn (user message + reply metadata) to that conversation
    session_id: str | None = Field(
        default=None, min_length=8, max_length=64, pattern=r"^[a-f0-9]+$"
    )


def create_app(
    service_factory: Callable[[], RagService] | None = None,
    settings: Settings | None = None,
    *,
    allow_synthetic_index: bool = False,  # tests and demos only
) -> FastAPI:
    settings = settings or get_settings()
    factory = service_factory or (lambda: build_real_service(settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.rag = await run_in_threadpool(factory)  # models load once, here
            app.state.rag_error = None
        except Exception as exc:  # degraded mode: health stays up, search returns 503
            app.state.rag, app.state.rag_error = None, type(exc).__name__
            log.error("rag_service_unavailable", error=type(exc).__name__)
        try:
            checks = await run_in_threadpool(build_safety_checks, settings)  # loads once
            app.state.safety_summary = _safety_summary(settings.safety_mode, checks)
            app.state.llm = build_llm_runtime(settings)
            try:
                app.state.store = await run_in_threadpool(build_repository, settings)
                app.state.store_error = None
            except Exception as exc:  # storage down: chat still works, history disabled
                app.state.store, app.state.store_error = None, type(exc).__name__
                log.error("storage_unavailable", error=type(exc).__name__)
            templates = load_templates()
            app.state.templates_reviewed = templates.all_reviewed
            app.state.graph = build_graph(
                GraphDeps(
                    templates=templates,
                    safety_profile=settings.safety_mode,
                    retriever=app.state.rag.retriever if app.state.rag is not None else None,
                    allow_synthetic_index=allow_synthetic_index or settings.demo_mode,
                    checks=checks,
                    llm=app.state.llm.agents,
                )
            )
        except Exception as exc:  # no templates or bad config: no agent endpoint
            app.state.graph, app.state.templates_reviewed = None, False
            log.error("mitra_graph_unavailable", error=type(exc).__name__)
        yield
        store = getattr(app.state, "store", None)
        if store is not None:
            store.close()

    app = FastAPI(title="MITRA retrieval API", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.api_max_body_bytes)

    @app.middleware("http")
    async def access_log(request: Request, call_next: Callable[[Request], Awaitable[Any]]) -> Any:
        start = time.perf_counter()
        response = await call_next(request)
        log.info(
            "api_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        return JSONResponse(status_code=422, content={"error": "invalid_request", "fields": fields})

    @app.exception_handler(Exception)
    async def internal_error(_request: Request, exc: Exception) -> JSONResponse:
        log.error("api_internal_error", error=type(exc).__name__)
        return JSONResponse(status_code=500, content={"error": "internal_error"})

    def service(request: Request) -> RagService | None:
        return getattr(request.app.state, "rag", None)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        svc = service(request)
        ready = svc is not None
        vectors_ready = svc is not None and svc.vectors_ready
        graph_ready = getattr(request.app.state, "graph", None) is not None
        return {
            "status": "ok" if ready and graph_ready and vectors_ready else "degraded",
            "vector_store_ready": vectors_ready,
            "safety_checks": getattr(request.app.state, "safety_summary", None),
            "rag_ready": ready,
            "graph_ready": graph_ready,
            "safety_profile": settings.safety_mode,
            "safety_templates_reviewed": bool(
                getattr(request.app.state, "templates_reviewed", False)
            ),
            "storage": _storage_health(request.app.state, settings),
            "demo_mode": settings.demo_mode,
            "llm": _llm_health(
                getattr(request.app.state, "llm", None), details=settings.api_health_details
            ),
            "version": app.version,
        }

    @app.get("/rag/status", response_model=None)
    async def rag_status(request: Request) -> dict[str, object] | JSONResponse:
        svc = service(request)
        if svc is None:
            return JSONResponse(status_code=503, content={"error": "rag_unavailable"})
        await run_in_threadpool(svc.recheck_vectors)  # one read-only probe if not ready yet
        return svc.status()

    @app.post("/rag/search", response_model=None)
    async def rag_search(request: Request, body: SearchRequest) -> RagResult | JSONResponse:
        svc = service(request)
        if svc is None:
            return JSONResponse(status_code=503, content={"error": "rag_unavailable"})
        filters = (
            RetrievalFilters(
                source_ids=body.filters.source_ids,
                exclude_source_ids=body.filters.exclude_source_ids,
                licence_types=body.filters.licence_types,
            )
            if body.filters is not None
            else None
        )
        try:
            return await asyncio.wait_for(
                run_in_threadpool(
                    svc.retriever.retrieve, body.query, top_k=body.top_k, filters=filters
                ),
                timeout=settings.api_search_timeout_s,
            )
        except TimeoutError:
            log.warning("rag_search_timeout")
            return JSONResponse(status_code=504, content={"error": "search_timeout"})

    @app.post("/mitra/respond", response_model=None)
    async def mitra_respond(request: Request, body: RespondRequest) -> MitraReply | JSONResponse:
        graph = getattr(request.app.state, "graph", None)
        if graph is None:
            return JSONResponse(status_code=503, content={"error": "agent_unavailable"})
        store = getattr(request.app.state, "store", None)
        if body.session_id is not None:
            if store is None:
                return JSONResponse(status_code=503, content={"error": "storage_unavailable"})
            try:
                await run_in_threadpool(store.get_session, body.session_id)
            except SessionNotFoundError:
                return JSONResponse(status_code=404, content={"error": "session_not_found"})
            except StorageError:
                return JSONResponse(status_code=503, content={"error": "storage_unavailable"})
        budget = max(0.5, settings.api_respond_timeout_s - 1.0)  # LLM calls stop before the 504
        try:
            reply = await asyncio.wait_for(
                run_in_threadpool(_respond_within, graph, body.message, budget),
                timeout=settings.api_respond_timeout_s,
            )
        except TimeoutError:
            log.warning("mitra_respond_timeout")
            return JSONResponse(status_code=504, content={"error": "respond_timeout"})
        if body.session_id is None:
            return reply
        persisted = await run_in_threadpool(
            _persist_turn, store, body.session_id, body.message, reply
        )
        content = reply.model_dump(mode="json") | {
            "session_id": body.session_id,
            "persisted": persisted,
        }
        return JSONResponse(content=content)

    # ---------------- conversations ----------------

    def _store(request: Request) -> Any:
        store = getattr(request.app.state, "store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="storage_unavailable")
        return store

    @app.post("/sessions", status_code=201)
    async def create_session(request: Request) -> dict[str, Any]:
        store = _store(request)
        try:
            session: Session = await run_in_threadpool(store.create_session)
        except StorageError:
            raise HTTPException(status_code=503, detail="storage_unavailable") from None
        return session.model_dump(mode="json")

    @app.get("/sessions")
    async def list_sessions(request: Request, limit: int = 50) -> list[dict[str, Any]]:
        store = _store(request)
        try:
            sessions = await run_in_threadpool(store.list_sessions, max(1, min(limit, 200)))
        except StorageError:
            raise HTTPException(status_code=503, detail="storage_unavailable") from None
        return [s.model_dump(mode="json") for s in sessions]

    @app.get("/sessions/{session_id}/messages")
    async def list_messages(request: Request, session_id: str) -> list[dict[str, Any]]:
        store = _store(request)
        try:
            messages = await run_in_threadpool(store.list_messages, session_id)
        except SessionNotFoundError:
            raise HTTPException(status_code=404, detail="session_not_found") from None
        except StorageError:
            raise HTTPException(status_code=503, detail="storage_unavailable") from None
        return [m.model_dump(mode="json") for m in messages]

    @app.delete("/sessions/{session_id}", status_code=204)
    async def delete_session(request: Request, session_id: str) -> None:
        store = _store(request)
        try:
            await run_in_threadpool(store.delete_session, session_id)
        except SessionNotFoundError:
            raise HTTPException(status_code=404, detail="session_not_found") from None
        except StorageError:
            raise HTTPException(status_code=503, detail="storage_unavailable") from None

    return app


def _persist_turn(store: Any, session_id: str, message: str, reply: MitraReply) -> bool:
    """Store the user turn and the reply with coarse metadata. Never raises; logs no content."""
    try:
        store.add_message(StoredMessage(session_id=session_id, role="user", text=message))
        store.add_message(
            StoredMessage(
                session_id=session_id,
                role="assistant",
                text=reply.reply_text,
                metadata=AssistantMetadata(
                    kind=reply.kind,
                    agents_run=tuple(a.value for a in reply.agents_run),
                    agent_sources=dict(reply.agent_sources),
                    safety_decision=reply.safety.decision,
                    template_id=reply.safety.template_id,
                    evidence_used=reply.evidence.used,
                    index_label=reply.evidence.index_label,
                    citations=tuple(
                        StoredCitation(
                            marker=c.marker,
                            chunk_id=c.chunk_id,
                            source_id=c.source_id,
                            title=c.citation.title,
                            url=str(c.citation.url),
                            locator={
                                k: v
                                for k, v in c.locator.items()
                                if isinstance(v, (str, int, float, bool)) or v is None
                            },
                        )
                        for c in reply.citations
                    ),
                ),
            )
        )
    except StorageError as exc:
        log.warning("persist_turn_failed", error=type(exc).__name__)
        return False
    return True


_HOSTED_SOURCES = frozenset({"moderation"})


def _safety_summary(profile: str, checks: Any) -> dict[str, object]:
    """Which input checks run and whether any of them calls a hosted service (no scores)."""
    listed = [
        {"source": c.source.value, "hosted": c.source.value in _HOSTED_SOURCES}
        for c in checks.configured()
    ]
    return {
        "profile": profile,
        "checks": listed,
        "hosted_calls": any(c["hosted"] for c in listed),
    }


def _storage_health(state: Any, settings: Settings) -> dict[str, object]:
    store = getattr(state, "store", None)
    if settings.storage_backend == "none":
        return {"backend": "none", "status": "disabled"}
    if store is None:
        return {"backend": settings.storage_backend, "status": "unavailable"}
    return {"backend": settings.storage_backend, "status": "ok" if store.ping() else "unavailable"}


def _respond_within(graph: Any, message: str, budget_s: float) -> MitraReply:
    """Run a turn in this worker thread with an LLM deadline (see ``llm.structured``)."""
    with turn_deadline(budget_s):
        return respond(graph, message)


def _llm_health(runtime: LLMRuntime | None, *, details: bool) -> dict[str, object]:
    if runtime is None:
        return {"status": "disabled"}
    out: dict[str, object] = {"status": runtime.effective_status}
    if details:  # operator-only: never content, but model / spend are not public information
        out |= {"provider": runtime.provider, "model": runtime.model, **runtime.ledger.snapshot()}
    return out


def __getattr__(name: str) -> FastAPI:
    """``uvicorn mitra.api.app:app`` builds the real-corpus app lazily."""
    if name == "app":
        return create_app()
    raise AttributeError(name)

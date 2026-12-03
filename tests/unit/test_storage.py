"""Conversation storage: in-memory repository and MongoDB repository (real local mongod)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from mitra.core.settings import Settings
from mitra.storage.models import AssistantMetadata, Message, StoredCitation
from mitra.storage.repository import (
    InMemoryConversationRepository,
    MongoConversationRepository,
    SessionNotFoundError,
    StorageError,
    build_repository,
)

MONGO_URI = os.environ.get("MITRA_TEST_MONGODB_URI", "mongodb://127.0.0.1:27018")


def _mongo_available() -> bool:
    try:
        from pymongo import MongoClient

        MongoClient(MONGO_URI, serverSelectionTimeoutMS=500).admin.command("ping")
    except Exception:
        return False
    return True


@pytest.fixture(params=["memory", "mongodb"])
def repo(request: pytest.FixtureRequest) -> Iterator[Any]:
    if request.param == "memory":
        yield InMemoryConversationRepository()
        return
    if not _mongo_available():
        pytest.skip("no local MongoDB at MITRA_TEST_MONGODB_URI")
    request.applymarker(pytest.mark.mongodb_local)
    db = f"mitra_test_{uuid.uuid4().hex[:8]}"
    repository = MongoConversationRepository.connect(MONGO_URI, db, 1000)
    try:
        yield repository
    finally:
        repository._client.drop_database(db)
        repository.close()


def _assistant(session_id: str) -> Message:
    return Message(
        session_id=session_id,
        role="assistant",
        text="Some small things that might help.",
        metadata=AssistantMetadata(
            kind="agents",
            agents_run=("strategy",),
            agent_sources={"strategy": "deterministic"},
            safety_decision="proceed",
            evidence_used=True,
            index_label="synthetic",
            citations=(
                StoredCitation(
                    marker=1,
                    chunk_id="synthetic-x#a/c000",
                    source_id="synthetic-x",
                    title="Synthetic",
                    url="https://synthetic.invalid/",
                    locator={"kind": "html"},
                ),
            ),
        ),
    )


def test_crud_round_trip(repo: Any) -> None:
    session = repo.create_session()
    assert repo.get_session(session.session_id).message_count == 0
    repo.add_message(Message(session_id=session.session_id, role="user", text="I feel tense today"))
    repo.add_message(_assistant(session.session_id))
    messages = repo.list_messages(session.session_id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].metadata.citations[0].chunk_id == "synthetic-x#a/c000"
    stored = repo.get_session(session.session_id)
    assert (stored.message_count, stored.title) == (2, "I feel tense today")
    assert stored.updated_at >= stored.created_at
    repo.delete_session(session.session_id)
    with pytest.raises(SessionNotFoundError):
        repo.get_session(session.session_id)


def test_sessions_listed_newest_first(repo: Any) -> None:
    a = repo.create_session()
    b = repo.create_session()
    repo.add_message(Message(session_id=a.session_id, role="user", text="later message"))
    ids = [s.session_id for s in repo.list_sessions()]
    assert ids.index(a.session_id) < ids.index(b.session_id)


def test_unknown_session_errors(repo: Any) -> None:
    with pytest.raises(SessionNotFoundError):
        repo.add_message(Message(session_id="deadbeef00", role="user", text="hi"))
    with pytest.raises(SessionNotFoundError):
        repo.list_messages("deadbeef00")
    with pytest.raises(SessionNotFoundError):
        repo.delete_session("deadbeef00")
    assert repo.ping()


def test_mongo_indexes_exist() -> None:
    if not _mongo_available():
        pytest.skip("no local MongoDB")
    db = f"mitra_test_{uuid.uuid4().hex[:8]}"
    repository = MongoConversationRepository.connect(MONGO_URI, db, 1000)
    try:
        session_idx = repository.sessions.index_information()
        message_idx = repository.messages.index_information()
        assert any(v.get("unique") for v in session_idx.values())
        assert any(v["key"] == [("session_id", 1), ("created_at", 1)] for v in message_idx.values())
    finally:
        repository._client.drop_database(db)
        repository.close()


def test_unreachable_mongo_fails_fast_with_storage_error() -> None:
    with pytest.raises(StorageError):
        MongoConversationRepository.connect("mongodb://127.0.0.1:1", "mitra_x", 200)


def test_build_repository_from_settings() -> None:
    assert build_repository(Settings(storage_backend="none")) is None
    assert isinstance(build_repository(Settings()), InMemoryConversationRepository)


def test_secrets_not_in_stored_models() -> None:
    fields = set(Message.model_fields) | set(AssistantMetadata.model_fields)
    assert not {"api_key", "score", "signals", "classifier", "prompt"} & fields

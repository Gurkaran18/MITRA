"""Conversation repository: protocol, in-memory implementation and MongoDB implementation."""

from __future__ import annotations

import threading
from typing import Any, Protocol

from mitra.observability.logging import get_logger
from mitra.storage.models import Message, Session

log = get_logger(component="storage")
TITLE_CHARS = 60


class StorageError(RuntimeError):
    """A storage operation failed. Carries an operation code only (no content)."""


class SessionNotFoundError(StorageError):
    pass


class ConversationRepository(Protocol):
    def create_session(self) -> Session: ...
    def get_session(self, session_id: str) -> Session: ...
    def list_sessions(self, limit: int = 50) -> list[Session]: ...
    def add_message(self, message: Message) -> Message: ...
    def list_messages(self, session_id: str, limit: int = 200) -> list[Message]: ...
    def delete_session(self, session_id: str) -> None: ...
    def ping(self) -> bool: ...
    def close(self) -> None: ...


def _title(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= TITLE_CHARS else one_line[: TITLE_CHARS - 1] + "…"


class InMemoryConversationRepository:
    """Process-local storage (default for development and tests)."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._messages: dict[str, list[Message]] = {}
        self._lock = threading.Lock()

    def create_session(self) -> Session:
        session = Session()
        with self._lock:
            self._sessions[session.session_id] = session
            self._messages[session.session_id] = []
        return session

    def get_session(self, session_id: str) -> Session:
        with self._lock:
            if session_id not in self._sessions:
                raise SessionNotFoundError("get_session")
            return self._sessions[session_id]

    def list_sessions(self, limit: int = 50) -> list[Session]:
        with self._lock:
            ordered = sorted(self._sessions.values(), key=lambda s: s.updated_at, reverse=True)
        return ordered[:limit]

    def add_message(self, message: Message) -> Message:
        with self._lock:
            session = self._sessions.get(message.session_id)
            if session is None:
                raise SessionNotFoundError("add_message")
            self._messages[message.session_id].append(message)
            update: dict[str, Any] = {
                "updated_at": message.created_at,
                "message_count": session.message_count + 1,
            }
            if session.message_count == 0 and message.role == "user":
                update["title"] = _title(message.text)
            self._sessions[message.session_id] = session.model_copy(update=update)
        return message

    def list_messages(self, session_id: str, limit: int = 200) -> list[Message]:
        with self._lock:
            if session_id not in self._sessions:
                raise SessionNotFoundError("list_messages")
            return list(self._messages[session_id][-limit:])

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            if self._sessions.pop(session_id, None) is None:
                raise SessionNotFoundError("delete_session")
            self._messages.pop(session_id, None)

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None


class MongoConversationRepository:
    """MongoDB storage: ``sessions`` and ``messages`` collections with query indexes.

    ``client`` is a ``pymongo.MongoClient`` (or a compatible test double). Connection and
    server-selection timeouts come from settings; every driver error becomes ``StorageError``
    with the operation name only.
    """

    def __init__(self, client: Any, database: str) -> None:
        self._client = client
        self._db = client[database]
        self.sessions = self._db["sessions"]
        self.messages = self._db["messages"]
        self._guard("create_indexes", self._ensure_indexes)

    @classmethod
    def connect(cls, uri: str, database: str, timeout_ms: int) -> MongoConversationRepository:
        try:
            from pymongo import MongoClient
        except ImportError:
            raise StorageError("pymongo not installed (extra 'storage')") from None
        client: Any = MongoClient(
            uri,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            socketTimeoutMS=max(timeout_ms * 2, 1000),
            appname="mitra",
            tz_aware=True,
        )
        return cls(client, database)

    def _ensure_indexes(self) -> None:
        self.sessions.create_index("session_id", unique=True)
        self.sessions.create_index([("updated_at", -1)])
        self.messages.create_index([("session_id", 1), ("created_at", 1)])

    def _guard(self, op: str, fn: Any) -> Any:
        try:
            return fn()
        except StorageError:
            raise
        except Exception as exc:  # driver / network errors: type only, never content
            log.warning("storage_error", op=op, error=type(exc).__name__)
            raise StorageError(f"{op}: {type(exc).__name__}") from None

    def create_session(self) -> Session:
        session = Session()
        self._guard("create_session", lambda: self.sessions.insert_one(session.model_dump()))
        return session

    def get_session(self, session_id: str) -> Session:
        doc = self._guard(
            "get_session", lambda: self.sessions.find_one({"session_id": session_id}, {"_id": 0})
        )
        if doc is None:
            raise SessionNotFoundError("get_session")
        return Session.model_validate(doc)

    def list_sessions(self, limit: int = 50) -> list[Session]:
        docs = self._guard(
            "list_sessions",
            lambda: list(self.sessions.find({}, {"_id": 0}).sort("updated_at", -1).limit(limit)),
        )
        return [Session.model_validate(d) for d in docs]

    def add_message(self, message: Message) -> Message:
        session = self.get_session(message.session_id)
        self._guard(
            "add_message", lambda: self.messages.insert_one(message.model_dump(mode="python"))
        )
        update: dict[str, Any] = {"updated_at": message.created_at}
        if session.message_count == 0 and message.role == "user":
            update["title"] = _title(message.text)
        self._guard(
            "touch_session",
            lambda: self.sessions.update_one(
                {"session_id": message.session_id}, {"$set": update, "$inc": {"message_count": 1}}
            ),
        )
        return message

    def list_messages(self, session_id: str, limit: int = 200) -> list[Message]:
        self.get_session(session_id)
        docs = self._guard(
            "list_messages",
            lambda: list(
                self.messages.find({"session_id": session_id}, {"_id": 0})
                .sort("created_at", 1)
                .limit(limit)
            ),
        )
        return [Message.model_validate(d) for d in docs]

    def delete_session(self, session_id: str) -> None:
        result = self._guard(
            "delete_session", lambda: self.sessions.delete_one({"session_id": session_id})
        )
        if getattr(result, "deleted_count", 1) == 0:
            raise SessionNotFoundError("delete_session")
        self._guard(
            "delete_messages", lambda: self.messages.delete_many({"session_id": session_id})
        )

    def ping(self) -> bool:
        try:
            self._client.admin.command("ping")
        except Exception:
            return False
        return True

    def close(self) -> None:
        self._client.close()


def build_repository(settings: Any) -> ConversationRepository | None:
    """From settings: ``none`` -> None, ``memory`` -> in-memory, ``mongodb`` -> MongoDB."""
    if settings.storage_backend == "none":
        return None
    if settings.storage_backend == "memory":
        return InMemoryConversationRepository()
    return MongoConversationRepository.connect(
        settings.mongodb_uri.get_secret_value(), settings.mongodb_db, settings.mongodb_timeout_ms
    )

"""HTTP client for the MITRA API, used by the Streamlit app (and by tests with a TestClient)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_TIMEOUT_S = 75.0  # above the API's own respond budget (60 s)


class ApiError(RuntimeError):
    """User-presentable API failure with a short code (no content)."""

    def __init__(self, code: str, status: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


@dataclass
class MitraClient:
    http: httpx.Client  # base_url set; a FastAPI TestClient also works

    @classmethod
    def from_url(cls, base_url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> MitraClient:
        return cls(httpx.Client(base_url=base_url, timeout=timeout_s))

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise ApiError("timeout") from None
        except httpx.HTTPError:
            raise ApiError("unreachable") from None
        if response.status_code == 204:
            return None
        if response.status_code >= 400:
            try:
                body = response.json()
                code = body.get("error") or body.get("detail") or "error"
            except ValueError:
                code = "error"
            raise ApiError(str(code), response.status_code)
        return response.json()

    def health(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("GET", "/health")
        return result

    def create_session(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("POST", "/sessions")
        return result

    def list_sessions(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call("GET", "/sessions")
        return result

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call("GET", f"/sessions/{session_id}/messages")
        return result

    def delete_session(self, session_id: str) -> None:
        self._call("DELETE", f"/sessions/{session_id}")

    def respond(self, message: str, session_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"message": message}
        if session_id:
            payload["session_id"] = session_id
        result: dict[str, Any] = self._call("POST", "/mitra/respond", json=payload)
        return result


ERROR_TEXT = {
    "timeout": "MITRA took too long to answer. Please try again.",
    "respond_timeout": "MITRA took too long to answer. Please try again.",
    "unreachable": "Can't reach the MITRA service. Is the API running?",
    "agent_unavailable": "The MITRA service is starting or unavailable. Please try again shortly.",
    "storage_unavailable": "Conversation history is unavailable right now.",
    "session_not_found": "That conversation no longer exists. Start a new one.",
    "invalid_request": "That message couldn't be sent (it may be empty or too long).",
}


def friendly_error(err: ApiError) -> str:
    return ERROR_TEXT.get(err.code, "Something went wrong. Please try again.")


KIND_BANNER = {
    "crisis_template": ("error", "Safety response: please reach out for immediate human support."),
    "third_party_template": ("warning", "Safety response about someone else's wellbeing."),
    "medical_boundary": ("info", "MITRA can't give diagnosis, medication or treatment advice."),
    "degraded_template": ("warning", "MITRA is running in a limited, safe mode right now."),
    "fallback": ("info", "MITRA kept this reply simple to stay safe."),
}


_LIST_ITEM = __import__("re").compile(r"^\s*(?:[-*]|\d+\.)\s+")


def format_reply(text: str) -> str:
    """Markdown-safe spacing: a plain line right after a list item starts a new paragraph.

    (In Markdown a following line would otherwise continue the last bullet.)
    """
    out: list[str] = []
    previous_was_item = False
    for line in text.splitlines():
        is_item = bool(_LIST_ITEM.match(line))
        if previous_was_item and line.strip() and not is_item:
            out.append("")
        out.append(line)
        previous_was_item = is_item
    return "\n".join(out)


AGENT_NAMES = {
    "emotion": "Emotion",
    "strategy": "Strategy",
    "therapy_support": "Therapy Support",
    "task": "Task",
}
SOURCE_NAMES = {"deterministic": "rule-based", "llm": "LLM", "fallback": "rule-based fallback"}


def describe_agents(agent_sources: dict[str, str]) -> str:
    """'Emotion, Strategy (rule-based)' style caption for the agents that answered."""
    if not agent_sources:
        return ""
    kinds = {SOURCE_NAMES.get(v, v) for v in agent_sources.values()}
    names = ", ".join(AGENT_NAMES.get(k, k) for k in agent_sources)
    return f"Agents: {names} ({', '.join(sorted(kinds))})"

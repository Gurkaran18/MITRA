"""User input and conversation messages."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID

from pydantic import Field

from mitra.core.models.base import MitraModel

MAX_MESSAGE_CHARS = 4000


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class UserInput(MitraModel):
    """One message from the user, as received by the API.

    ``message`` is excluded from ``repr`` so it can't leak through debug output
    or exception messages that print the model.
    """

    user_id: UUID
    session_id: UUID
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS, repr=False)
    # Coarse ISO 3166-1 alpha-2 country code, used only to pick helplines (§12.3).
    locale: str = Field(default="IN", pattern=r"^[A-Z]{2}$")


class Message(MitraModel):
    role: Role
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS, repr=False)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

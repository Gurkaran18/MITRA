"""Interfaces that agents and services depend on (ARCHITECTURE.md §2.1).

Agents depend on these protocols, never on concrete SDKs. Concrete adapters
(OpenAI, Pinecone, MongoDB) are added in later phases; tests inject fakes.
Only the interfaces needed by the first phases are defined here; more are
added when a phase actually needs them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from mitra.core.models.retrieval import RetrievalResult

ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class LLMUsage:
    model_id: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cost_usd: float


@runtime_checkable
class LLMClient(Protocol):
    def generate_structured(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        schema: type[ModelT],
        prompt_id: str,
        prompt_version: str,
    ) -> tuple[ModelT, LLMUsage]:
        """Return a validated instance of ``schema`` plus usage for tracing."""
        ...


@runtime_checkable
class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        *,
        top_k: int,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> RetrievalResult:
        """Hybrid search + rerank + calibrated threshold (§4.2)."""
        ...

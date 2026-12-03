"""Dense vector store interface plus an exact in-memory backend (Pinecone adapter later)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mitra.rag.embeddings import Vector


@runtime_checkable
class VectorStore(Protocol):
    @property
    def dim(self) -> int: ...

    def upsert(self, items: Sequence[tuple[str, Vector]]) -> None: ...

    def query(
        self, vector: Vector, top_n: int, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]: ...

    def __len__(self) -> int: ...


class InMemoryVectorStore:
    """Exact cosine similarity. Vectors are stored L2-normalised."""

    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._vectors: dict[str, Vector] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self._vectors)

    @staticmethod
    def _normalise(vector: Vector) -> Vector:
        norm = math.sqrt(sum(v * v for v in vector))
        return tuple(v / norm for v in vector) if norm > 0 else vector

    def upsert(self, items: Sequence[tuple[str, Vector]]) -> None:
        for item_id, vector in items:
            if len(vector) != self._dim:
                raise ValueError("vector has the wrong dimension")
            self._vectors[item_id] = self._normalise(vector)

    def query(
        self, vector: Vector, top_n: int, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        if len(vector) != self._dim:
            raise ValueError("query vector has the wrong dimension")
        q = self._normalise(vector)
        hits = [
            (item_id, sum(a * b for a, b in zip(q, v, strict=True)))
            for item_id, v in self._vectors.items()
            if allowed is None or item_id in allowed
        ]
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:top_n]

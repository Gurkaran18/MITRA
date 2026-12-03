"""Embedding providers (ARCHITECTURE.md §4.1).

``Embedder`` is the interface. ``HashingEmbedder`` is the local, dependency-free,
deterministic development backend: signed feature hashing of word unigrams,
bigrams and character trigrams into a fixed dimension, L2-normalised. It is a
lexical-similarity baseline for development and tests, **not** a semantic model;
a sentence-transformer or hosted model plugs in behind the same interface later.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mitra.rag.tokenize import TOKENIZER_VERSION, tokenize

Vector = tuple[float, ...]


class EmbeddingError(RuntimeError):
    """Embedding failed or produced invalid vectors. Messages never contain input text."""


@runtime_checkable
class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        if not 16 <= dim <= 8192:
            raise ValueError("dim must be between 16 and 8192")
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"hashing-v1-tok{TOKENIZER_VERSION}-d{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = tokenize(text)
        feats = [("w:" + w, 1.0) for w in words]
        feats += [("b:" + a + " " + b, 0.7) for a, b in itertools.pairwise(words)]
        for w in words:
            padded = f"#{w}#"
            feats += [("c:" + padded[i : i + 3], 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        out: list[Vector] = []
        for text in texts:
            vec = [0.0] * self._dim
            for feature, weight in self._features(text):
                digest = hashlib.sha256(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self._dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[index] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            out.append(tuple(v / norm for v in vec) if norm > 0 else tuple(vec))
        return out


def embed_in_batches(
    embedder: Embedder, texts: Sequence[str], batch_size: int = 64
) -> list[Vector]:
    """Embed in batches and validate count, dimension and finiteness."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    vectors: list[Vector] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            result = embedder.embed(batch)
        except EmbeddingError:
            raise
        except Exception as exc:  # provider SDKs raise many types; never echo inputs
            raise EmbeddingError(f"embedding provider failed ({type(exc).__name__})") from None
        if len(result) != len(batch):
            raise EmbeddingError("embedding provider returned the wrong number of vectors")
        for vec in result:
            if len(vec) != embedder.dim:
                raise EmbeddingError("embedding has the wrong dimension")
            if not all(math.isfinite(v) for v in vec):
                raise EmbeddingError("embedding contains non-finite values")
        vectors.extend(result)
    return vectors

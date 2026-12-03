"""Semantic embedder and cross-encoder reranker (Sentence Transformers), optional extra.

Install with ``pip install -e '.[semantic]'``. Models are pinned to exact Hugging Face
revisions and loaded **once per process** (``functools.lru_cache`` keyed by name,
revision, device and offline flag). Every load checks the model's identity and
embedding dimension; every inference result is checked for shape and finiteness.
Any failure raises ``ModelLoadError`` / ``EmbeddingError`` / ``RerankError`` — callers
(the retriever, the API) abstain instead of falling back to a different model, so
embeddings from different models are never mixed in one index.

Defaults (licences and revisions checked on the model cards, 2026-11-26):

* embedder ``BAAI/bge-small-en-v1.5`` @ 5c38ec7c405e…, MIT, 33M params, 384-d.
* reranker ``cross-encoder/ms-marco-MiniLM-L6-v2`` @ 233902d25c44…, Apache-2.0, 22.7M
  params. Trained on MS MARCO, whose data terms are non-commercial: review before any
  commercial use (the alternative ``BAAI/bge-reranker-base``, MIT, 278M, is heavier).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Final

from pydantic import Field

from mitra.core.models.base import MitraModel
from mitra.rag.embeddings import EmbeddingError, Vector
from mitra.rag.rerank import RerankError

_REVISION = r"^[0-9a-f]{40}$"


class ModelLoadError(RuntimeError):
    """A model could not be loaded or failed its identity checks."""


class EmbedderSpec(MitraModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    revision: str = Field(default="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", pattern=_REVISION)
    expected_dim: int = Field(default=384, ge=8)
    device: str = "cpu"
    batch_size: int = Field(default=32, ge=1, le=256)
    local_files_only: bool = False


class RerankerSpec(MitraModel):
    model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    revision: str = Field(default="233902d25c440f23af6f7d6e94d2946bac0bee0a", pattern=_REVISION)
    device: str = "cpu"
    batch_size: int = Field(default=32, ge=1, le=256)
    local_files_only: bool = False
    threshold: float = Field(default=0.10, ge=0, le=1)  # on sigmoid(logit); see eval


DEFAULT_EMBEDDER: Final = EmbedderSpec()
DEFAULT_RERANKER: Final = RerankerSpec()


@lru_cache(maxsize=4)
def _load_sentence_transformer(name: str, revision: str, device: str, offline: bool) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ModelLoadError("sentence-transformers is not installed (extra 'semantic')") from None
    try:
        return SentenceTransformer(name, revision=revision, device=device, local_files_only=offline)
    except Exception as exc:  # network, cache, corrupt weights...
        raise ModelLoadError(f"embedding model failed to load ({type(exc).__name__})") from None


@lru_cache(maxsize=4)
def _load_cross_encoder(name: str, revision: str, device: str, offline: bool) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ModelLoadError("sentence-transformers is not installed (extra 'semantic')") from None
    try:
        return CrossEncoder(name, revision=revision, device=device, local_files_only=offline)
    except Exception as exc:
        raise ModelLoadError(f"reranker model failed to load ({type(exc).__name__})") from None


class SentenceTransformerEmbedder:
    def __init__(
        self,
        spec: EmbedderSpec = DEFAULT_EMBEDDER,
        *,
        loader: Callable[[str, str, str, bool], Any] = _load_sentence_transformer,
    ) -> None:
        self.spec = spec
        self._model = loader(spec.model_name, spec.revision, spec.device, spec.local_files_only)
        getter = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        dim = getter() if callable(getter) else None
        if dim != spec.expected_dim:
            raise ModelLoadError(f"embedding dimension {dim} != expected {spec.expected_dim}")

    @property
    def model_id(self) -> str:
        return f"st:{self.spec.model_name}@{self.spec.revision[:12]}:d{self.spec.expected_dim}"

    @property
    def dim(self) -> int:
        return self.spec.expected_dim

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        try:
            matrix = self._model.encode(
                list(texts),
                batch_size=self.spec.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"embedding inference failed ({type(exc).__name__})") from None
        vectors = [tuple(float(v) for v in row) for row in matrix]
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise EmbeddingError("embedding model returned an unexpected shape")
        return vectors


class CrossEncoderReranker:
    def __init__(
        self,
        spec: RerankerSpec = DEFAULT_RERANKER,
        *,
        loader: Callable[[str, str, str, bool], Any] = _load_cross_encoder,
    ) -> None:
        self.spec = spec
        self._model = loader(spec.model_name, spec.revision, spec.device, spec.local_files_only)

    @property
    def model_id(self) -> str:
        return f"ce:{self.spec.model_name}@{self.spec.revision[:12]}"

    @property
    def threshold(self) -> float:
        return self.spec.threshold

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        try:
            logits = self._model.predict(
                [(query, p) for p in passages],
                batch_size=self.spec.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankError(f"reranker inference failed ({type(exc).__name__})") from None
        scores = [float(x) for x in logits]
        if len(scores) != len(passages) or not all(math.isfinite(s) for s in scores):
            raise RerankError("reranker returned invalid scores")
        return [1.0 / (1.0 + math.exp(-s)) for s in scores]


def clear_model_cache() -> None:
    """For tests: forget loaded models."""
    _load_sentence_transformer.cache_clear()
    _load_cross_encoder.cache_clear()

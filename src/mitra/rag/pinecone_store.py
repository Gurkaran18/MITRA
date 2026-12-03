"""Pinecone backend for the dense ``VectorStore`` interface (optional; default is in-memory).

Only vectors and provenance metadata go to Pinecone. Chunk text, BM25 and the review gate stay
in MITRA (``rag.index``), so a Pinecone outage or a stale namespace can never introduce text that
was not approved: a Pinecone hit whose ID is not in the locally built, approval-gated index is
dropped.

* Credentials: ``MITRA_PINECONE_API_KEY`` (a ``SecretStr`` in settings) is passed to the SDK at
  construction. Nothing is hard-coded, logged or stored here.
* Namespaces isolate corpora: the real corpus and the synthetic demo must use different
  namespaces (``check_namespace``); a synthetic index can never write to the real namespace.
* Every call runs under a hard timeout; failures raise ``VectorStoreError``, which the graph turns
  into retrieval abstention (``no_evidence("retrieval_error")``).
* Dimension is validated against the Pinecone index description before any upsert.
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Literal

from pydantic import Field

from mitra.core.models.base import MitraModel
from mitra.observability.logging import get_logger
from mitra.rag.embeddings import Vector

log = get_logger(component="pinecone_store")
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="pinecone")
UPSERT_BATCH: Final = 100
MetadataValue = str | int | float | bool | list[str]


class VectorStoreError(RuntimeError):
    """A vector-store operation failed. Carries an operation code, never data or credentials."""


class PineconeSettings(MitraModel):
    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    namespace: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9-]+$")
    timeout_s: float = Field(default=10.0, gt=0, le=60)


def check_namespace(namespace: str, label: Literal["real", "synthetic"]) -> None:
    """Synthetic data only in namespaces containing 'synthetic'; real data never in them."""
    synthetic_ns = "synthetic" in namespace
    if label == "synthetic" and not synthetic_ns:
        raise VectorStoreError("synthetic data requires a namespace containing 'synthetic'")
    if label == "real" and synthetic_ns:
        raise VectorStoreError("the real corpus may not use a synthetic namespace")


class PineconeVectorStore:
    """``VectorStore`` over a Pinecone index (client = ``pinecone.Pinecone().Index(name)``)."""

    def __init__(
        self,
        index: Any,
        dim: int,
        settings: PineconeSettings,
        *,
        label: Literal["real", "synthetic"],
    ) -> None:
        check_namespace(settings.namespace, label)
        self._index = index
        self._dim = dim
        self.settings = settings
        self._metadata: dict[str, dict[str, MetadataValue]] = {}
        self._count = 0
        described = self._call("describe", self._index.describe_index_stats)
        remote_dim = _get(described, "dimension")
        if remote_dim is not None and int(remote_dim) != dim:
            raise VectorStoreError(f"index dimension {remote_dim} != embedder dimension {dim}")

    # -- VectorStore protocol ---------------------------------------------------------------

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return self._count

    def attach_metadata(self, metadata: Mapping[str, Mapping[str, MetadataValue]]) -> None:
        """Provenance per chunk ID, sent with the next upsert (see ``chunk_metadata``)."""
        self._metadata.update({k: dict(v) for k, v in metadata.items()})

    def upsert(self, items: Sequence[tuple[str, Vector]]) -> None:
        records = []
        for item_id, vector in items:
            if len(vector) != self._dim:
                raise ValueError("vector has the wrong dimension")
            meta = {"chunk_id": item_id, **self._metadata.get(item_id, {})}
            records.append({"id": item_id, "values": list(vector), "metadata": meta})
        namespace = self.settings.namespace
        for start in range(0, len(records), UPSERT_BATCH):
            batch = records[start : start + UPSERT_BATCH]

            def send(b: list[dict[str, Any]] = batch) -> Any:
                return self._index.upsert(vectors=b, namespace=namespace)

            self._call("upsert", send)
        self._count = len({r["id"] for r in records} | set(self._ids_known()))
        log.info("pinecone_upsert", namespace=self.settings.namespace, vectors=len(records))

    def query(
        self,
        vector: Vector,
        top_n: int,
        allowed: set[str] | None = None,
        metadata_filter: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if len(vector) != self._dim:
            raise ValueError("query vector has the wrong dimension")
        if allowed is not None and not allowed:
            return []
        flt: dict[str, Any] = dict(metadata_filter or {})
        if allowed is not None:
            flt["chunk_id"] = {"$in": sorted(allowed)}
        response = self._call(
            "query",
            lambda: self._index.query(
                vector=list(vector),
                top_k=top_n,
                namespace=self.settings.namespace,
                filter=flt or None,
                include_metadata=False,
                include_values=False,
            ),
        )
        hits = [(str(_get(m, "id")), float(_get(m, "score") or 0.0)) for m in _matches(response)]
        if allowed is not None:
            hits = [h for h in hits if h[0] in allowed]
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:top_n]

    # -- extra operations -------------------------------------------------------------------

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._call(
                "delete",
                lambda: self._index.delete(ids=list(ids), namespace=self.settings.namespace),
            )
            self._count = max(0, self._count - len(set(ids)))

    def delete_namespace(self) -> None:
        self._call(
            "delete_all",
            lambda: self._index.delete(delete_all=True, namespace=self.settings.namespace),
        )
        self._count = 0

    def _ids_known(self) -> list[str]:
        return []  # Pinecone has no cheap ID listing; the count reflects this process's upserts

    def _call(self, op: str, fn: Callable[[], Any]) -> Any:
        future = _POOL.submit(fn)
        try:
            return future.result(timeout=self.settings.timeout_s)
        except concurrent.futures.TimeoutError:
            future.cancel()
            log.warning("pinecone_timeout", op=op)
            raise VectorStoreError(f"{op}: timeout") from None
        except VectorStoreError:
            raise
        except Exception as exc:  # SDK / network errors: type name only (no data, no key)
            log.warning("pinecone_error", op=op, error=type(exc).__name__)
            raise VectorStoreError(f"{op}: {type(exc).__name__}") from None


def chunk_metadata(chunk: Any, label: str) -> dict[str, MetadataValue]:
    """Provenance fields stored with each vector (no chunk text)."""
    meta: dict[str, MetadataValue] = {
        "chunk_id": chunk.chunk_id,
        "section_id": chunk.section_id,
        "source_id": chunk.source_id,
        "chunk_sha256": chunk.chunk_sha256,
        "section_text_sha256": chunk.section_text_sha256,
        "licence_type": str(
            chunk.licence_type.value if hasattr(chunk.licence_type, "value") else chunk.licence_type
        ),
        "citation_title": chunk.citation.title,
        "citation_url": str(chunk.citation.url),
        "publisher": chunk.citation.publisher,
        "index_label": label,
    }
    return meta


def make_pinecone_store_factory(
    settings: PineconeSettings,
    label: Literal["real", "synthetic"],
    index: Any | None = None,
    api_key: str | None = None,
) -> Callable[[int], PineconeVectorStore]:
    """``store_factory`` for ``rag.index.build_index``. Builds the SDK client lazily."""

    def factory(dim: int) -> PineconeVectorStore:
        client_index = index
        if client_index is None:
            try:
                from pinecone import Pinecone
            except ImportError:
                raise VectorStoreError("pinecone SDK not installed (extra 'pinecone')") from None
            if not api_key:
                raise VectorStoreError("MITRA_PINECONE_API_KEY is not set")
            client_index = Pinecone(api_key=api_key).Index(settings.index_name)
        return PineconeVectorStore(client_index, dim, settings, label=label)

    return factory


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _matches(response: Any) -> list[Any]:
    matches = _get(response, "matches")
    return list(matches or [])

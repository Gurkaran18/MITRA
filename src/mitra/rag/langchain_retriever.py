"""LangChain retriever over MITRA's approval-gated hybrid retrieval.

``MitraEvidenceRetriever`` is a ``langchain_core.retrievers.BaseRetriever``: the graph's retrieve
node calls it through the standard LangChain ``invoke`` interface (so it also composes with
LangChain chains, callbacks and tracing). Each returned ``Document`` carries the chunk text as
``page_content`` and the complete MITRA provenance (chunk / section / source IDs, citation,
locator, ranking scores) as ``metadata["evidence"]``, so nothing is lost on the way back to
``EvidenceSet``. The review gate, thresholds and abstention all stay in ``HybridRetriever``;
this adapter adds no retrieval logic of its own.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from mitra.core.models.evidence import EvidenceItem, EvidenceSet, no_evidence
from mitra.rag.adapter import to_evidence

# The abstention reason of the last call in this context (a list of Documents cannot carry it).
_LAST_ABSTAIN: ContextVar[str | None] = ContextVar("mitra_last_abstain", default=None)
_LAST_DENSE: ContextVar[str] = ContextVar("mitra_last_dense", default="not_used")


class MitraEvidenceRetriever(BaseRetriever):
    """LangChain view of ``rag.retriever.HybridRetriever`` (top-k cited evidence)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: Any  # HybridRetriever (kept as Any: it is not a pydantic model)
    top_k: int = 3

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        evidence = to_evidence(self.retriever.retrieve(query, top_k=self.top_k))
        _LAST_ABSTAIN.set(evidence.abstain_reason if evidence.abstained else None)
        _LAST_DENSE.set(evidence.dense_status)
        run = {
            "index_label": evidence.index_label,
            "embedder_id": evidence.embedder_id,
            "reranker_id": evidence.reranker_id,
            "dense_status": evidence.dense_status,
        }
        return [
            Document(
                page_content=item.text,
                metadata={
                    "chunk_id": item.chunk_id,
                    "source_id": item.source_id,
                    "citation_title": item.citation.title,
                    "evidence": item.model_dump(mode="json"),
                    "run": run,
                },
            )
            for item in evidence.items
        ]


def evidence_from_documents(
    documents: list[Document],
    index_label: str,
    abstain_reason: str | None = None,
    dense_status: str = "not_used",
) -> EvidenceSet:
    """Rebuild MITRA's ``EvidenceSet`` from retriever ``Document`` objects (lossless)."""
    if not documents:
        label = index_label if index_label in ("real", "synthetic") else "none"
        return no_evidence(abstain_reason or "no_relevant_results").model_copy(
            update={"index_label": label, "dense_status": dense_status}
        )
    items = tuple(EvidenceItem.model_validate(d.metadata["evidence"]) for d in documents)
    run = documents[0].metadata.get("run", {})
    return EvidenceSet(
        items=items,
        abstained=False,
        index_label=run.get("index_label", index_label),
        embedder_id=run.get("embedder_id"),
        reranker_id=run.get("reranker_id"),
        dense_status=run.get("dense_status", "not_used"),
    )


def retrieve_evidence(retriever: Any, query: str, top_k: int = 3) -> EvidenceSet:
    """Graph entry point: retrieval through the LangChain retriever interface."""
    lc = MitraEvidenceRetriever(retriever=retriever, top_k=top_k)
    token = _LAST_ABSTAIN.set(None)
    try:
        dense_token = _LAST_DENSE.set("not_used")
        documents = lc.invoke(query)
        reason = _LAST_ABSTAIN.get()
        dense = _LAST_DENSE.get()
        _LAST_DENSE.reset(dense_token)
    finally:
        _LAST_ABSTAIN.reset(token)
    return evidence_from_documents(documents, str(retriever.index.label), reason, dense)

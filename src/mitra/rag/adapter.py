"""Explicit adapter: ``rag.retriever.RagResult`` -> ``core.models.evidence.EvidenceSet``.

Copies citations and locators verbatim from each hit (which carries the corpus
builder's own citation). Adds nothing that retrieval didn't produce.
"""

from __future__ import annotations

from typing import Any

from mitra.core.models.evidence import EvidenceItem, EvidenceSet, LocatorValue, SourceCitation
from mitra.ingestion.document_model import Citation
from mitra.rag.retriever import CitedHit, RagResult


def to_source_citation(c: Citation) -> SourceCitation:
    return SourceCitation(
        publisher=c.publisher,
        title=c.title,
        identifier=c.identifier,
        published_date=c.published_date,
        url=str(c.url),
        final_url=str(c.final_url),
        attribution=c.attribution,
    )


def _locator(hit: CitedHit) -> dict[str, LocatorValue]:
    raw: dict[str, Any] = hit.locator.model_dump(mode="json")
    out: dict[str, LocatorValue] = {}
    for key, value in raw.items():
        if isinstance(value, list):
            out[key] = tuple(str(v) if not isinstance(v, int) else v for v in value)  # type: ignore[assignment]
        elif isinstance(value, dict):
            continue  # nested structures (e.g. bboxes) are not needed downstream
        else:
            out[key] = value
    return out


def to_evidence(result: RagResult) -> EvidenceSet:
    items = tuple(
        EvidenceItem(
            chunk_id=h.chunk_id,
            section_id=h.section_id,
            source_id=h.source_id,
            text=h.text,
            context_header=h.context_header,
            citation=to_source_citation(h.citation),
            locator=_locator(h),
            also_cited_in=tuple(to_source_citation(m.citation) for m in h.also_cited_in),
            rank=h.rank,
            rerank_score=h.rerank_score,
            rrf_score=h.rrf_score,
        )
        for h in result.hits
    )
    label = result.index_label if result.index_label in ("real", "synthetic") else "none"
    return EvidenceSet(
        items=items,
        abstained=result.abstained,
        abstain_reason=result.abstain_reason,
        index_label=label,  # type: ignore[arg-type]
        embedder_id=result.embedder_id,
        reranker_id=result.reranker_id,
        dense_status=result.dense_status,
    )

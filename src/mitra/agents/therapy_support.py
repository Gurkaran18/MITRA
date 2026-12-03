"""Therapy Support Agent: educational CBT/DBT-informed information from approved sources.

Grounded output is **extractive**: short excerpts of retrieved, approval-gated chunks,
each tied to its chunk ID so the citation can be checked. Without evidence it says so
plainly and gives only a general, unattributed note. It never diagnoses, prescribes or
claims to provide therapy.
"""

from __future__ import annotations

import re
from typing import Final

from mitra.core.models.evidence import EvidenceItem, EvidenceSet
from mitra.graph.state import CitedSnippet, TherapyOutput

MAX_SNIPPETS: Final = 2
MAX_WORDS: Final = 45
RELATIVE_RELEVANCE: Final = 0.5  # quote a 2nd chunk only if its rerank score >= 50% of the top
NO_EVIDENCE_NOTE: Final = (
    "I couldn't find an approved resource on this yet, so I won't quote a source. In general, "
    "CBT- and DBT-informed skills are usually learned step by step, and a qualified professional "
    "can help you explore whether they suit you."
)
GROUNDED_NOTE: Final = "This is general educational information, not therapy or a diagnosis."
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _excerpt(text: str) -> str:
    out: list[str] = []
    for sentence in _SENTENCE.split(" ".join(text.split())):
        if out and len(" ".join([*out, sentence]).split()) > MAX_WORDS:
            break
        out.append(sentence)
    excerpt = " ".join(out)
    words = excerpt.split()
    return excerpt if len(words) <= MAX_WORDS else " ".join(words[:MAX_WORDS]) + "…"


def _relevant(evidence: EvidenceSet) -> list[EvidenceItem]:
    """The top item, plus later items only if their reranker score is comparable.

    Every item already passed the retriever's evidence rule; this only stops a weakly related
    second chunk (a distractor) from being quoted next to the best one. Scores are uncalibrated
    and compared relatively; with no reranker scores only the top item is quoted.
    """
    items = list(evidence.items[:MAX_SNIPPETS])
    top = items[0].rerank_score if items else None
    keep = items[:1]
    for item in items[1:]:
        if (
            top is not None
            and item.rerank_score is not None
            and item.rerank_score >= (RELATIVE_RELEVANCE * top)
        ):
            keep.append(item)
    return keep


def support(evidence: EvidenceSet | None) -> TherapyOutput:
    if evidence is None or evidence.abstained:
        return TherapyOutput(grounded=False, general_note=NO_EVIDENCE_NOTE)
    snippets = tuple(
        CitedSnippet(chunk_id=item.chunk_id, text=_excerpt(item.text))
        for item in _relevant(evidence)
    )
    return TherapyOutput(grounded=True, snippets=snippets, general_note=GROUNDED_NOTE)

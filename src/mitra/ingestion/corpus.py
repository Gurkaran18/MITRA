"""Corpus preparation: normalise, deduplicate, chunk, gate (docs/extraction_plan.md §1.2 steps
9-10, §7; ARCHITECTURE.md §4.1).

Input: extracted sections (in memory), the verified review events, the reviewer
registry and the verified rule-authorship records. Output: a ``CorpusResult`` with
chunks **only for indexable sections** and a metadata-only ``CorpusManifest``.

* **Gate.** A section is indexable only if
  ``review_events.is_indexable_from_events`` says so, with the authorship status
  from ``rule_authorship.status_for``. Nothing else grants indexability: extraction
  states, fingerprints and the older ``review.derive_state`` are never used.
* **Duplicates (plan §7, calibrated: docs/dedup_calibration.md).** Active settings
  (``ACTIVE_PARAMS``): word 4-gram shingles across different sources; grouped only if
  containment >= 0.8 or Jaccard >= 0.5, the shorter side has >= 30 shingles, and
  neither section is quarantined or review-note-flagged. Pairs with containment
  >= 0.5 that aren't grouped are recorded as **overlap candidates** in the manifest
  and are never merged or removed. ``LEGACY_PARAMS`` (plan §7: 5-grams, 0.6/0.5)
  stays selectable for comparison. Nothing is deleted. A group is indexable only if
  **every** member is indexable; only the
  canonical member is chunked, and its chunks carry every other member's citation
  (``also_cited_in``). Canonical: has a publication date, then longer text, then
  section ID. (The plan's first criterion, "own rights notice", isn't recorded in
  the registry; for the NCCIH pair the outcome is the same.)
* **Normalisation** is idempotent and content-preserving: NFC, Unicode spaces to
  ASCII, per-line whitespace collapse, blank lines dropped. Review bindings stay on
  the section's ``text_sha256``; the normalised fingerprint is recorded separately.
* **Chunking** never crosses a section. Lines (paragraphs, ``- `` bullets, column
  labels) are kept whole and packed up to ``max_words``; a label line ending in
  ":" never ends a chunk; only an over-long single line is split, at sentence
  boundaries first.
* **IDs.** ``chunk_id = <section_id>/c<NNN>``; ``chunk_sha256`` covers the section
  ID, its ``text_sha256``, the index and the chunk text, so it is deterministic.

``write_corpus`` writes ``chunks.jsonl`` (text; keep git-ignored) and
``manifest.json`` (metadata only). Nothing here writes review records.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import Field

from mitra.core.models.base import MitraModel
from mitra.ingestion.audit_log import _atomic_write as atomic_write
from mitra.ingestion.document_model import (
    Citation,
    DuplicateGroup,
    ExtractedSection,
    Locator,
    ProvenanceLink,
    SectionState,
)
from mitra.ingestion.registry import LicenceType
from mitra.ingestion.review_events import Event, derive_review_state
from mitra.ingestion.reviewers import ReviewerRegistry
from mitra.ingestion.rule_authorship import AuthorshipEvent, status_for

CORPUS_SCHEMA_VERSION: Final = 1
SHINGLE: Final = 5
CONTAINMENT_MIN: Final = 0.6
JACCARD_MIN: Final = 0.5
CANONICAL_RULE: Final = "has published_date > longer text > section_id"

_SPACES = re.compile(r"[^\S\n]+")
_WORDS = re.compile(r"\w+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


# ---------------- normalisation ----------------


def normalise_text(text: str) -> str:
    """Idempotent, content-preserving normalisation."""
    text = unicodedata.normalize("NFC", text)
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ---------------- duplicate detection ----------------


def shingles(text: str, size: int = SHINGLE) -> frozenset[tuple[str, ...]]:
    words = _WORDS.findall(normalise_text(text).casefold())
    return frozenset(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def similarity(a: str, b: str, size: int = SHINGLE) -> tuple[float, float]:
    """(containment, jaccard) of word ``size``-gram shingles."""
    sa, sb = shingles(a, size), shingles(b, size)
    if not sa or not sb:
        return 0.0, 0.0
    inter = len(sa & sb)
    return inter / min(len(sa), len(sb)), inter / len(sa | sb)


@dataclass(frozen=True)
class DedupParams:
    """Duplicate-detection settings. ``CURRENT`` is what the corpus uses (plan §7)."""

    shingle: int
    containment_min: float
    jaccard_min: float
    min_shingles: int = 1  # shorter side must have at least this many shingles to be grouped
    candidate_min: float | None = None  # containment band reported as overlap, never grouped
    exclude_flagged: bool = False  # quarantined / flagged sections are never auto-grouped

    @property
    def method(self) -> str:
        return (
            f"shingle{self.shingle}: containment>={self.containment_min} or "
            f"jaccard>={self.jaccard_min}; min_shingles={self.min_shingles}; "
            f"exclude_flagged={self.exclude_flagged}"
        )


# Legacy plan §7 settings, kept selectable for comparison only.
CURRENT_PARAMS: Final = DedupParams(SHINGLE, CONTAINMENT_MIN, JACCARD_MIN)
# Calibrated settings (docs/dedup_calibration.md), the ACTIVE configuration.
PROPOSED_PARAMS: Final = DedupParams(
    shingle=4,
    containment_min=0.8,
    jaccard_min=0.5,
    min_shingles=30,
    candidate_min=0.5,
    exclude_flagged=True,
)

ACTIVE_PARAMS: Final = PROPOSED_PARAMS
LEGACY_PARAMS: Final = CURRENT_PARAMS

Relation = Literal["duplicate", "overlap_candidate", "distinct"]


@dataclass(frozen=True)
class Overlap:
    relation: Relation
    containment: float
    jaccard: float
    reason: str


def assess_overlap(a: ExtractedSection, b: ExtractedSection, params: DedupParams) -> Overlap:
    """Classify a pair. Only ``duplicate`` pairs are ever grouped."""
    if a.source_id == b.source_id:
        return Overlap("distinct", 0.0, 0.0, "same_source")
    containment, jaccard = similarity(a.text, b.text, params.shingle)
    meets = containment >= params.containment_min or jaccard >= params.jaccard_min
    near = params.candidate_min is not None and containment >= params.candidate_min
    if not (meets or near):
        return Overlap("distinct", containment, jaccard, "below_threshold")
    shortest = min(len(shingles(a.text, params.shingle)), len(shingles(b.text, params.shingle)))
    if params.exclude_flagged and (a.flags.any or b.flags.any):
        return Overlap("overlap_candidate", containment, jaccard, "safety_flagged")
    if shortest < params.min_shingles:
        return Overlap("overlap_candidate", containment, jaccard, "too_short")
    if meets:
        return Overlap("duplicate", containment, jaccard, "threshold_met")
    return Overlap("overlap_candidate", containment, jaccard, "partial_overlap")


def overlap_candidates(
    sections: Sequence[ExtractedSection], params: DedupParams = ACTIVE_PARAMS
) -> list[tuple[str, str, Overlap]]:
    """Pairs that overlap but must not be grouped automatically (for human attention)."""
    ordered = sorted(sections, key=lambda s: s.section_id)
    out = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            result = assess_overlap(a, b, params)
            if result.relation == "overlap_candidate":
                out.append((a.section_id, b.section_id, result))
    return out


def _canonical_key(section: ExtractedSection) -> tuple[int, int, str]:
    has_date = 1 if section.citation.published_date else 0
    return (-has_date, -len(section.text), section.section_id)


def find_duplicate_groups(
    sections: Sequence[ExtractedSection], params: DedupParams = ACTIVE_PARAMS
) -> list[DuplicateGroup]:
    """Group near-duplicates across different sources. Deterministic; deletes nothing."""
    ordered = sorted(sections, key=lambda s: s.section_id)
    parent = {s.section_id: s.section_id for s in ordered}
    best: dict[frozenset[str], float] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            result = assess_overlap(a, b, params)
            if result.relation == "duplicate":
                parent[find(a.section_id)] = find(b.section_id)
                best[frozenset({a.section_id, b.section_id})] = result.containment
    by_id = {s.section_id: s for s in ordered}
    clusters: dict[str, list[str]] = {}
    for sid in parent:
        clusters.setdefault(find(sid), []).append(sid)
    groups = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        members.sort()
        canonical = min((by_id[m] for m in members), key=_canonical_key).section_id
        sims = [v for k, v in best.items() if k <= set(members)]
        groups.append(
            DuplicateGroup(
                id="dup-" + _sha("\n".join(members))[:12],
                members=tuple(members),
                canonical=canonical,
                citations={m: by_id[m].citation for m in members},
                similarity=round(max(sims), 4),
                method=params.method,
                canonical_rule=CANONICAL_RULE,
            )
        )
    return sorted(groups, key=lambda g: g.id)


# ---------------- chunking ----------------


def _words(line: str) -> int:
    return len(line.split())


def _split_long(line: str, max_words: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE.split(line):
        for part in _hard_split(sentence, max_words):
            if current and _words(" ".join([*current, part])) > max_words:
                pieces.append(" ".join(current))
                current = []
            current.append(part)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _hard_split(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)] or [""]


def chunk_text(text: str, max_words: int) -> list[str]:
    """Pack whole lines up to ``max_words``; never end a chunk on a label line."""
    lines: list[str] = []
    for line in normalise_text(text).split("\n"):
        lines.extend(_split_long(line, max_words) if _words(line) > max_words else [line])
    chunks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if current and _words("\n".join([*current, line])) > max_words:
            carry: list[str] = []
            while current and current[-1].endswith(":") and len(current) > 1:
                carry.insert(0, current.pop())
            chunks.append(current)
            current = carry
        current.append(line)
    if current:
        chunks.append(current)
    return ["\n".join(c) for c in chunks]


# ---------------- models ----------------


class CitedMember(MitraModel):
    section_id: str
    citation: Citation


class Chunk(MitraModel):
    chunk_id: str
    chunk_sha256: str
    section_id: str
    source_id: str
    index: int = Field(ge=0)
    count: int = Field(ge=1)
    text: str = Field(min_length=1, repr=False)
    context_header: str
    word_count: int = Field(ge=1)
    section_text_sha256: str
    normalised_sha256: str
    rules_version: str
    rules_sha256: str
    extractor_version: str
    licence_type: LicenceType
    citation: Citation
    locator: Locator
    links: tuple[ProvenanceLink, ...] = ()
    duplicate_group: str | None = None
    also_cited_in: tuple[CitedMember, ...] = ()


class SectionEntry(MitraModel):
    section_id: str
    extraction_state: SectionState
    review_label: str
    indexable: bool
    reason: str
    approvals: int
    approvals_needed: int
    authorship_established: bool
    text_sha256: str
    normalised_sha256: str
    duplicate_group: str | None = None
    chunk_ids: tuple[str, ...] = ()


class OverlapCandidate(MitraModel):
    """A pair that overlaps but is never merged or removed; both sections stay in the corpus."""

    section_a: str
    section_b: str
    containment: float
    jaccard: float
    reason: str  # partial_overlap | too_short | safety_flagged


class CorpusManifest(MitraModel):
    schema_version: Literal[1] = CORPUS_SCHEMA_VERSION
    corpus_fingerprint: str
    max_words: int
    dedup_method: str
    sections: tuple[SectionEntry, ...]
    duplicate_groups: tuple[DuplicateGroup, ...]
    overlap_candidates: tuple[OverlapCandidate, ...]
    counts: dict[str, int]


@dataclass(frozen=True)
class CorpusResult:
    manifest: CorpusManifest
    chunks: tuple[Chunk, ...]


# ---------------- build ----------------


def build_corpus(
    sections: Sequence[ExtractedSection],
    events: Sequence[Event],
    registry: ReviewerRegistry,
    authorship: Sequence[tuple[int, AuthorshipEvent]],
    *,
    max_words: int = 220,
    params: DedupParams = ACTIVE_PARAMS,
) -> CorpusResult:
    """Pure: decide indexability, deduplicate and chunk. Same input, same output."""
    if max_words < 20:
        raise ValueError("max_words must be at least 20")
    ids = [s.section_id for s in sections]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate section_id in input")
    groups = find_duplicate_groups(sections, params)
    candidates = tuple(
        OverlapCandidate(
            section_a=a,
            section_b=b,
            containment=round(o.containment, 4),
            jaccard=round(o.jaccard, 4),
            reason=o.reason,
        )
        for a, b, o in overlap_candidates(sections, params)
    )
    group_of = {m: g for g in groups for m in g.members}
    by_id = {s.section_id: s for s in sections}

    statuses = {}
    auth = {}
    for s in sections:
        auth[s.section_id] = status_for(s, authorship, registry)
        statuses[s.section_id] = derive_review_state(
            s, events, registry, authorship=auth[s.section_id]
        )
    own_ok = {sid: st.indexable for sid, st in statuses.items()}

    chunks: list[Chunk] = []
    entries: list[SectionEntry] = []
    for s in sorted(sections, key=lambda x: (x.source_id, x.order)):
        st, group = statuses[s.section_id], group_of.get(s.section_id)
        group_ok = group is None or all(own_ok[m] for m in group.members)
        canonical = group is None or group.canonical == s.section_id
        indexable = own_ok[s.section_id] and group_ok and canonical
        if indexable:
            reason = "indexable"
        elif own_ok[s.section_id] and not group_ok:
            reason = "blocked by duplicate group"
        elif own_ok[s.section_id] and not canonical:
            reason = "non-canonical duplicate"
        else:
            reason = st.label
        norm = normalise_text(s.text)
        section_chunks: list[Chunk] = []
        if indexable:
            pieces = chunk_text(s.text, max_words)
            also = tuple(
                CitedMember(section_id=m, citation=by_id[m].citation)
                for m in (group.members if group else ())
                if m != s.section_id
            )
            for i, piece in enumerate(pieces):
                section_chunks.append(
                    Chunk(
                        chunk_id=f"{s.section_id}/c{i:03d}",
                        chunk_sha256=_sha(
                            json.dumps([s.section_id, s.text_sha256, i, piece], ensure_ascii=False)
                        ),
                        section_id=s.section_id,
                        source_id=s.source_id,
                        index=i,
                        count=len(pieces),
                        text=piece,
                        context_header=f"{s.citation.title} \u203a {s.title}",
                        word_count=_words(piece),
                        section_text_sha256=s.text_sha256,
                        normalised_sha256=_sha(norm),
                        rules_version=s.rules.rules_version,
                        rules_sha256=s.rules.rules_sha256,
                        extractor_version=s.rules.extractor_version,
                        licence_type=s.licence_type,
                        citation=s.citation,
                        locator=s.locator,
                        links=s.links,
                        duplicate_group=group.id if group else None,
                        also_cited_in=also,
                    )
                )
        chunks.extend(section_chunks)
        entries.append(
            SectionEntry(
                section_id=s.section_id,
                extraction_state=s.state,
                review_label=st.label,
                indexable=indexable,
                reason=reason,
                approvals=len(st.approvals),
                approvals_needed=st.approvals_needed,
                authorship_established=auth[s.section_id].established,
                text_sha256=s.text_sha256,
                normalised_sha256=_sha(norm),
                duplicate_group=group.id if group else None,
                chunk_ids=tuple(c.chunk_id for c in section_chunks),
            )
        )
    counts = {
        "sections": len(entries),
        "extracted": sum(e.extraction_state is SectionState.EXTRACTED for e in entries),
        "quarantined": sum(e.extraction_state is SectionState.QUARANTINED for e in entries),
        "indexable_sections": sum(e.indexable for e in entries),
        "indexable_chunks": len(chunks),
        "duplicate_groups": len(groups),
        "overlap_candidates": len(candidates),
    }
    fingerprint = _sha(
        json.dumps(
            {
                "max_words": max_words,
                "sections": [(e.section_id, e.text_sha256, e.indexable, e.reason) for e in entries],
                "chunks": [c.chunk_sha256 for c in chunks],
                "groups": [(g.id, g.members, g.canonical) for g in groups],
                "candidates": [(c.section_a, c.section_b, c.reason) for c in candidates],
                "dedup": params.method,
            },
            sort_keys=True,
        )
    )
    manifest = CorpusManifest(
        corpus_fingerprint=fingerprint,
        max_words=max_words,
        dedup_method=params.method,
        sections=tuple(entries),
        duplicate_groups=tuple(groups),
        overlap_candidates=candidates,
        counts=counts,
    )
    return CorpusResult(manifest=manifest, chunks=tuple(chunks))


def write_corpus(result: CorpusResult, out_dir: Path) -> None:
    """Write chunks.jsonl (contains text: keep git-ignored) and manifest.json (metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(c.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        for c in result.chunks
    ]
    atomic_write(out_dir / "chunks.jsonl", ("\n".join(lines) + ("\n" if lines else "")).encode())
    atomic_write(
        out_dir / "manifest.json",
        (
            json.dumps(result.manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"
        ).encode(),
    )

"""Normalised extracted-section contract (docs/extraction_plan.md rev. 3, §4 and §6).

An ``ExtractedSection`` is what the extraction stage produces for one approved
passage. Key guarantees enforced by the schema:

* ``state`` can only be ``extracted`` or ``quarantined``. ``index_approved`` and
  ``rejected`` exist only as *derived* states (see ``mitra.ingestion.review``),
  so extraction code can't mark its own output as approved.
* ``quarantined`` if and only if the section carries a review flag (a
  source-review-note flag or sensitive-topic terms).
* ``text_sha256`` must equal the fingerprint of the stored text (and structured
  content), so a fingerprint can't be asserted without matching content.
* The section ID must be ``<source_id>#<rule_id>``.

No extraction logic lives here: this module only defines contracts.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.registry import LicenceType, Sha256, SourceId

RuleId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=60)]
SemVer = Annotated[str, Field(pattern=r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")]
DuplicateGroupId = Annotated[str, Field(pattern=r"^dup-[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=60)]
# YYYY, YYYY-MM or YYYY-MM-DD. Unknown dates are None, never a guess (plan Q6).
PartialDate = Annotated[str, Field(pattern=r"^\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?$")]


class SectionState(StrEnum):
    """Lifecycle of a section. Only the first two may be set by extraction."""

    EXTRACTED = "extracted"  # passed all checks; not yet read by a human
    QUARANTINED = "quarantined"  # passed all checks but flagged; sensitive review required
    INDEX_APPROVED = "index_approved"  # derived from a human review record only
    REJECTED = "rejected"  # derived from a human review record only


EXTRACTION_STATES = frozenset({SectionState.EXTRACTED, SectionState.QUARANTINED})


# ---------------- locators: where in the source a section came from ----------------


class BBox(MitraModel):
    """PDF box in points, origin top-left (pdfplumber ``top``/``bottom``)."""

    x0: float = Field(ge=0)
    top: float = Field(ge=0)
    x1: float = Field(gt=0)
    bottom: float = Field(gt=0)

    @model_validator(mode="after")
    def _positive_area(self) -> BBox:
        if self.x1 <= self.x0 or self.bottom <= self.top:
            raise ValueError("bbox must have positive width and height (x0 < x1, top < bottom)")
        return self

    def overlaps(self, other: BBox) -> bool:
        return not (
            self.x1 <= other.x0
            or other.x1 <= self.x0
            or self.bottom <= other.top
            or other.bottom <= self.top
        )


class HtmlLocator(MitraModel):
    kind: Literal["html"] = "html"
    heading_id: str | None = Field(default=None, min_length=1)
    heading_text: str | None = Field(default=None, min_length=1)
    css_path: str = Field(min_length=1)

    @model_validator(mode="after")
    def _needs_anchor(self) -> HtmlLocator:
        if self.heading_id is None and self.heading_text is None:
            raise ValueError("html locator needs heading_id or heading_text")
        return self


class EpubLocator(MitraModel):
    kind: Literal["epub"] = "epub"
    file: str = Field(pattern=r"^[\w./-]+\.x?html?$")
    heading_text: str = Field(min_length=1)
    paragraph_index: int = Field(ge=1)


class PdfLocator(MitraModel):
    kind: Literal["pdf"] = "pdf"
    page: int = Field(ge=1)
    region_ids: tuple[RuleId, ...] = Field(min_length=1)
    bboxes: tuple[BBox, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _aligned(self) -> PdfLocator:
        if len(self.region_ids) != len(self.bboxes):
            raise ValueError("region_ids and bboxes must align one-to-one")
        if len(set(self.region_ids)) != len(self.region_ids):
            raise ValueError("duplicate region_id in locator")
        return self


Locator = Annotated[HtmlLocator | EpubLocator | PdfLocator, Field(discriminator="kind")]


# ---------------- citation, links, structured content ----------------


class Citation(MitraModel):
    publisher: str = Field(min_length=1)
    title: str = Field(min_length=1)
    identifier: str | None = Field(default=None, min_length=1)  # e.g. "NIH Pub. No. QF 17-4928"
    published_date: PartialDate | None = None  # None = unknown (plan Q6)
    url: HttpUrl
    final_url: HttpUrl
    attribution: str = Field(min_length=1)


class ProvenanceLink(MitraModel):
    """A link destination removed from corpus text but kept for provenance (plan Q7, C1)."""

    text: str = Field(min_length=1)
    href: HttpUrl
    removed_sentence: bool = False  # True when the whole sentence was dropped (C1)


class Column(MitraModel):
    key: RuleId
    label: str = Field(min_length=1)
    lead: str | None = Field(default=None, min_length=1)
    items: tuple[str, ...] = Field(min_length=1)


class StructuredColumns(MitraModel):
    """Labelled columns, e.g. the PDF Stress / Both / Anxiety comparison (plan Q4)."""

    kind: Literal["columns"] = "columns"
    columns: tuple[Column, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _unique_keys(self) -> StructuredColumns:
        keys = [c.key for c in self.columns]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate column key")
        return self


# ---------------- flags, rule reference ----------------


class ReviewFlags(MitraModel):
    review_note: bool = False  # the source-review note requires human review of this passage
    sensitive_terms: tuple[str, ...] = ()  # sensitive-topic scanner hits (e.g. "self-harm")

    @property
    def any(self) -> bool:
        return self.review_note or bool(self.sensitive_terms)


class RuleReference(MitraModel):
    rules_version: SemVer
    rules_sha256: Sha256
    extractor_version: SemVer


# ---------------- fingerprint ----------------


def compute_text_fingerprint(text: str, structured: StructuredColumns | None = None) -> str:
    """SHA-256 over the corpus text and (if present) canonical structured content.

    A fingerprint detects change. It is never an approval (plan §4.3).
    """
    payload = text
    if structured is not None:
        payload += "\n\x1e" + json.dumps(structured.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------- the section ----------------


class ExtractedSection(MitraModel):
    section_id: str = Field(min_length=3, max_length=150)
    source_id: SourceId
    source_sha256: Sha256
    licence_type: LicenceType
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, repr=False)  # never logged
    structured: StructuredColumns | None = None
    order: int = Field(ge=1)
    locator: Locator
    citation: Citation
    links: tuple[ProvenanceLink, ...] = ()
    rules: RuleReference
    text_sha256: Sha256
    state: SectionState
    flags: ReviewFlags = ReviewFlags()
    duplicate_group: DuplicateGroupId | None = None

    @model_validator(mode="after")
    def _contract(self) -> ExtractedSection:
        prefix = f"{self.source_id}#"
        rule_part = self.section_id.removeprefix(prefix)
        if not self.section_id.startswith(prefix) or not rule_part:
            raise ValueError(
                f"section_id must be '<source_id>#<rule_id>' (got '{self.section_id}')"
            )
        RuleIdCheck.model_validate({"rule_id": rule_part})

        if self.state not in EXTRACTION_STATES:
            raise ValueError(
                f"state '{self.state}' cannot be set by extraction; "
                "approval and rejection are derived from human review records only"
            )
        if self.flags.any and self.state is not SectionState.QUARANTINED:
            raise ValueError("a flagged section must be 'quarantined'")
        if not self.flags.any and self.state is SectionState.QUARANTINED:
            raise ValueError("'quarantined' requires a review-note flag or sensitive terms")

        expected = compute_text_fingerprint(self.text, self.structured)
        if self.text_sha256 != expected:
            raise ValueError("text_sha256 does not match the section's text")
        return self


class RuleIdCheck(MitraModel):
    rule_id: RuleId


# ---------------- duplicate groups (plan §7) ----------------


class DuplicateGroup(MitraModel):
    """Near-duplicate sections from different sources. Nothing is deleted.

    Contract (documented here, enforced elsewhere):

    1. **Every member must have valid indexing approval.** The group is
       indexable only if every member's derived state is ``index_approved``
       for its current text, source and rule hashes.
    2. **Any quarantined, rejected, unreviewed or missing member blocks
       indexing of the entire group**, including the canonical member. A
       quarantined passage can never become indexable through a duplicate.
    3. **All source citations are preserved.** ``citations`` holds one entry per
       member; the canonical member's chunks must carry every other member's
       citation (``also_cited_in``).
    4. **Enforcement is mandatory in the future corpus builder** (Phase 2), which
       must call ``mitra.ingestion.review.is_group_indexable`` before indexing
       any grouped section. This extraction model only records the group; it
       does not and cannot grant indexing.
    """

    id: DuplicateGroupId
    members: tuple[str, ...] = Field(min_length=2)  # section_ids, from at least two sources
    canonical: str = Field(min_length=3)
    citations: dict[str, Citation]  # section_id → citation, one per member
    similarity: float = Field(ge=0.0, le=1.0)
    method: str = Field(min_length=1)  # e.g. "shingle5-containment>=0.6"
    canonical_rule: str = Field(min_length=1)  # e.g. "own-rights-notice > dated > longer"

    @model_validator(mode="after")
    def _consistent(self) -> DuplicateGroup:
        if len(set(self.members)) != len(self.members):
            raise ValueError("duplicate member in group")
        sources = set()
        for member in self.members:
            source, sep, rule = member.partition("#")
            if not sep or not source or not rule:
                raise ValueError(f"member '{member}' is not a '<source_id>#<rule_id>' section id")
            sources.add(source)
        if len(sources) < 2:
            raise ValueError("a duplicate group must span at least two sources")
        if self.canonical not in self.members:
            raise ValueError("canonical must be one of the members")
        if set(self.citations) != set(self.members):
            raise ValueError("citations must be preserved for every member (and only members)")
        return self

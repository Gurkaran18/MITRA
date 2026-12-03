"""Typed extraction-rule schemas (docs/extraction_plan.md rev. 3, §3 and §5).

A rule file (``data/extraction_rules/<source_id>.yaml``, created in a later step)
is an allow-list: only the units it names may be emitted. The schema rejects
rule sets that are empty, ambiguous or internally inconsistent, so an unsafe
rule set can't even be loaded.

Supported rule kinds (one discriminated union):

* ``html_section``: heading-bounded section, anchored by heading id **and** text
* ``html_element``: the N-th element inside a container (e.g. ``li`` #8)
* ``epub_paragraph``: the N-th ``<p>`` under a heading in one XHTML file
* ``pdf_region``: ordered coordinate regions on one page, each with an anchor

Every rule declares a ``basis`` (the review-note phrase it implements),
expectations (counts, start/end text) and optional exact sentence removals.
Rule sets are pinned to the source SHA-256, versioned (semver) and fingerprinted.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import AfterValidator, Field, model_validator

from mitra.core.models.base import MitraModel
from mitra.ingestion.document_model import BBox, PartialDate, RuleId, SemVer
from mitra.ingestion.registry import DocumentFormat, Sha256, SourceId

SCHEMA_VERSION: Literal[1] = 1
NonEmpty = Annotated[str, Field(min_length=1)]
TagName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*$")]


# ---------------- restricted CSS selectors ----------------
#
# Allow-listed grammar (nothing else is accepted):
#
#   compound := [tag] ( "#" ident | "." ident )*      -- at least one part, at most one #id
#   scoped   := compound ( " " compound )*           -- single spaces = descendant combinator
#   root     := tag [ "#" ident ] ( "." ident )*     -- one compound, tag required
#
# Rejected: attribute selectors [..], pseudo-classes/elements (:, ::), selector
# lists (,), child/sibling combinators (> + ~), wildcards (*), escapes, quotes,
# tabs/newlines, non-ASCII, and any html/head/body tag (which would escape the
# document root). Scoped selectors are always evaluated *inside* the rule's root.

_IDENT = r"[A-Za-z_][A-Za-z0-9_-]*"
_COMPOUND = re.compile(rf"(?P<tag>[a-z][a-z0-9]*)?(?P<rest>(?:[#.]{_IDENT})*)")
_FORBIDDEN_TAGS = frozenset({"html", "head", "body"})
_SYNTAX_HINTS = (
    ("[", "attribute selectors are not allowed"),
    ("::", "pseudo-elements are not allowed"),
    (":", "pseudo-classes are not allowed"),
    (",", "selector lists are not allowed"),
    (">", "child combinators are not allowed"),
    ("+", "sibling combinators are not allowed"),
    ("~", "sibling combinators are not allowed"),
    ("*", "wildcards are not allowed"),
)


def _parse_compound(part: str) -> str | None:
    """Return the compound's tag (or None), raising ValueError if it is not allow-listed."""
    match = _COMPOUND.fullmatch(part)
    if not part or match is None:
        raise ValueError(f"unsupported selector syntax: {part!r}")
    tag, rest = match.group("tag"), match.group("rest")
    if not tag and not rest:
        raise ValueError(f"empty selector part: {part!r}")
    if rest.count("#") > 1:
        raise ValueError(f"at most one #id per compound: {part!r}")
    if tag in _FORBIDDEN_TAGS:
        raise ValueError(f"'{tag}' is outside the document root")
    return tag


def _check_syntax_hints(selector: str) -> None:
    for token, message in _SYNTAX_HINTS:
        if token in selector:
            raise ValueError(message)


def validate_scoped_selector(selector: str) -> str:
    _check_syntax_hints(selector)
    parts = selector.split(" ")
    if any(p == "" for p in parts):
        raise ValueError("descendant combinator must be a single space")
    for part in parts:
        _parse_compound(part)
    return selector


def validate_root_selector(selector: str) -> str:
    _check_syntax_hints(selector)
    if " " in selector:
        raise ValueError("a root selector must be a single compound (no combinators)")
    if _parse_compound(selector) is None:
        raise ValueError(
            "a root selector must name a tag (e.g. 'main', 'article#main_content_inner')"
        )
    return selector


ScopedSelector = Annotated[
    str, Field(min_length=1, max_length=200), AfterValidator(validate_scoped_selector)
]
RootSelector = Annotated[
    str, Field(min_length=1, max_length=100), AfterValidator(validate_root_selector)
]


# ---------------- shared building blocks ----------------


class Expectations(MitraModel):
    """Fail-closed checks applied to a rule's matched content."""

    starts_with: NonEmpty
    ends_with: NonEmpty | None = None
    element_counts: dict[TagName, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    bullet_count: int | None = Field(default=None, ge=0)
    min_chars: int = Field(default=1, ge=1)
    max_chars: int = Field(default=20_000, ge=1)

    @model_validator(mode="after")
    def _sane_bounds(self) -> Expectations:
        if self.max_chars < self.min_chars:
            raise ValueError("max_chars must be >= min_chars")
        if len(self.starts_with) > self.max_chars:
            raise ValueError("starts_with is longer than max_chars")
        return self


class SentenceRemoval(MitraModel):
    """Remove one exact sentence (e.g. a printed URL pointer, plan C1)."""

    exact_text: NonEmpty
    must_contain: NonEmpty | None = None  # e.g. the URL, as an extra guard
    expected_matches: Literal[1] = 1  # exactly one match, otherwise the source fails
    keep_url_in_provenance: bool = True
    basis: NonEmpty
    # PDF only (required there): the region the sentence must be found in, exactly once.
    region_id: RuleId | None = None

    @model_validator(mode="after")
    def _guard_inside_sentence(self) -> SentenceRemoval:
        if self.must_contain is not None and self.must_contain not in self.exact_text:
            raise ValueError("must_contain must occur inside exact_text")
        return self


class HeadingAnchor(MitraModel):
    level: int = Field(ge=1, le=6)
    id: NonEmpty | None = None
    text: NonEmpty  # heading text is always required, so an id change alone can't redirect a rule


class _RuleBase(MitraModel):
    rule_id: RuleId
    title: NonEmpty
    basis: NonEmpty  # the review-note phrase this rule implements
    human_review: bool = False  # source-review-note flag → section starts quarantined
    # ePub only: the plan pins this section as quarantined (e.g. C2). If no flag or
    # sensitive term quarantines it, the source fails instead of emitting it as extracted.
    expect_quarantined: bool = False
    expect: Expectations
    remove_sentences: tuple[SentenceRemoval, ...] = ()

    @model_validator(mode="after")
    def _unique_removals(self) -> _RuleBase:
        texts = [r.exact_text for r in self.remove_sentences]
        if len(set(texts)) != len(texts):
            raise ValueError(f"{self.rule_id}: duplicate sentence removal")
        if any(self.expect.starts_with.startswith(t) for t in texts):
            raise ValueError(f"{self.rule_id}: a removed sentence overlaps starts_with")
        return self


# ---------------- rule kinds ----------------


class HtmlSectionRule(_RuleBase):
    kind: Literal["html_section"] = "html_section"
    root: RootSelector  # explicit document root; the section must lie inside it
    heading: HeadingAnchor
    end: Literal["next_same_or_higher_heading"] = "next_same_or_higher_heading"

    @model_validator(mode="after")
    def _needs_id(self) -> HtmlSectionRule:
        if self.heading.id is None:
            raise ValueError(f"{self.rule_id}: html_section requires a heading id")
        return self


class HtmlElementRule(_RuleBase):
    kind: Literal["html_element"] = "html_element"
    root: RootSelector  # explicit document root, e.g. "main"
    container_selector: ScopedSelector  # evaluated only inside `root`, e.g. "ol.tipsol"
    element: TagName
    index: int = Field(ge=1)  # 1-based
    expected_siblings: int = Field(ge=1)  # exact count of `element` children in the container

    @model_validator(mode="after")
    def _index_in_range(self) -> HtmlElementRule:
        if self.index > self.expected_siblings:
            raise ValueError(f"{self.rule_id}: index {self.index} > expected_siblings")
        return self


class EpubParagraphRule(_RuleBase):
    kind: Literal["epub_paragraph"] = "epub_paragraph"
    file: str = Field(pattern=r"^[\w./-]+\.x?html?$")
    heading: HeadingAnchor
    paragraph_index: int = Field(ge=1)
    expected_paragraphs: int = Field(ge=1)  # exact <p> count under the heading

    @model_validator(mode="after")
    def _index_in_range(self) -> EpubParagraphRule:
        if self.paragraph_index > self.expected_paragraphs:
            raise ValueError(f"{self.rule_id}: paragraph_index > expected_paragraphs")
        return self


class PdfRegion(MitraModel):
    region_id: RuleId
    bbox: BBox
    anchor: NonEmpty  # must occur in the region's text
    anchor_position: Literal["starts_with", "contains", "equals"] = "starts_with"
    bullet_count: int | None = Field(default=None, ge=0)
    column_key: RuleId | None = None  # for structured column output (plan Q4)
    column_label: NonEmpty | None = None

    @model_validator(mode="after")
    def _column_pair(self) -> PdfRegion:
        if (self.column_key is None) != (self.column_label is None):
            raise ValueError(f"{self.region_id}: column_key and column_label go together")
        return self


class PdfRegionRule(_RuleBase):
    kind: Literal["pdf_region"] = "pdf_region"
    page: int = Field(ge=1)
    regions: tuple[PdfRegion, ...] = Field(min_length=1)  # tuple order = reading order
    output: Literal["text", "columns"] = "text"
    max_straddling_chars: Literal[0] = 0  # any char crossing a border makes a region ambiguous
    title_region: RuleId | None = None  # region holding the section title (columns output)

    @model_validator(mode="after")
    def _regions_consistent(self) -> PdfRegionRule:
        ids = [r.region_id for r in self.regions]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.rule_id}: duplicate region_id")
        for i, a in enumerate(self.regions):
            for b in self.regions[i + 1 :]:
                if a.bbox.overlaps(b.bbox):
                    raise ValueError(
                        f"{self.rule_id}: regions {a.region_id} and {b.region_id} overlap"
                    )
        columns = [r for r in self.regions if r.column_key is not None]
        if self.output == "columns":
            if len(columns) < 2:
                raise ValueError(f"{self.rule_id}: columns output needs at least 2 column regions")
            keys = [r.column_key for r in columns]
            if len(set(keys)) != len(keys):
                raise ValueError(f"{self.rule_id}: duplicate column_key")
            if self.title_region is not None and self.title_region not in ids:
                raise ValueError(f"{self.rule_id}: title_region not among regions")
        elif columns or self.title_region is not None:
            raise ValueError(f"{self.rule_id}: column settings require output='columns'")
        for removal in self.remove_sentences:
            if removal.region_id is None or removal.region_id not in ids:
                raise ValueError(
                    f"{self.rule_id}: a PDF sentence removal must name one of the rule's regions"
                )
        return self


Rule = Annotated[
    HtmlSectionRule | HtmlElementRule | EpubParagraphRule | PdfRegionRule,
    Field(discriminator="kind"),
]

_KINDS_BY_FORMAT: dict[DocumentFormat, frozenset[str]] = {
    DocumentFormat.HTML: frozenset({"html_section", "html_element"}),
    DocumentFormat.EPUB: frozenset({"epub_paragraph"}),
    DocumentFormat.PDF: frozenset({"pdf_region"}),
}


class ExcludedSection(MitraModel):
    """Documents an exclusion and gives tests marker phrases that must never be emitted."""

    description: NonEmpty
    basis: NonEmpty
    marker_phrases: tuple[NonEmpty, ...] = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)  # PDF: declared region that must not be read
    bbox: BBox | None = None

    @model_validator(mode="after")
    def _page_with_bbox(self) -> ExcludedSection:
        if (self.page is None) != (self.bbox is None):
            raise ValueError("excluded PDF regions need both page and bbox")
        return self


class PublishedDate(MitraModel):
    """Publication date for the citation, grounded in the document.

    ``marker`` (e.g. "Last Reviewed: February 2024") must occur exactly once in the
    document's visible text, so a date can't be asserted without evidence. The
    marker is metadata only and is never emitted as section text.
    """

    date: PartialDate
    marker: NonEmpty


# ---------------- the rule set ----------------


class ExtractionRuleSet(MitraModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    source_id: SourceId
    source_sha256: Sha256  # rules bound to the exact reviewed bytes
    format: DocumentFormat
    rules_version: SemVer
    review_note_sha256: Sha256  # the manifest review note the rules implement
    rules: tuple[Rule, ...] = Field(min_length=1)
    reading_order: tuple[RuleId, ...] = Field(min_length=1)
    excluded: tuple[ExcludedSection, ...] = ()
    published: PublishedDate | None = None  # None = unknown; never guessed (plan Q6)
    # Citation identifier (e.g. "NIH Publication No. 20-MH-8125"); must occur in the document.
    identifier: NonEmpty | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ExtractionRuleSet:
        if self.format is DocumentFormat.APP:
            raise ValueError("apps are not extractable")
        allowed = _KINDS_BY_FORMAT[self.format]
        bad = [r.rule_id for r in self.rules if r.kind not in allowed]
        if bad:
            raise ValueError(f"rule kinds not valid for format '{self.format}': {bad}")
        if self.format is not DocumentFormat.PDF and any(
            removal.region_id is not None for r in self.rules for removal in r.remove_sentences
        ):
            raise ValueError("region_id on a sentence removal is only valid for PDF rules")
        if self.format is not DocumentFormat.EPUB and any(r.expect_quarantined for r in self.rules):
            raise ValueError("expect_quarantined is only supported for ePub rules")

        ids = [r.rule_id for r in self.rules]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate rule_id: {dupes}")
        if sorted(self.reading_order) != sorted(ids):
            raise ValueError("reading_order must list every rule_id exactly once")

        anchors = [
            (r.root, r.heading.id, r.heading.text)
            for r in self.rules
            if isinstance(r, HtmlSectionRule)
        ]
        if len(set(anchors)) != len(anchors):
            raise ValueError("two html_section rules share the same heading anchor")
        targets = [
            (r.file, r.heading.text, r.paragraph_index)
            for r in self.rules
            if isinstance(r, EpubParagraphRule)
        ]
        if len(set(targets)) != len(targets):
            raise ValueError("two epub_paragraph rules target the same paragraph")
        elements = [
            (r.root, r.container_selector, r.element, r.index)
            for r in self.rules
            if isinstance(r, HtmlElementRule)
        ]
        if len(set(elements)) != len(elements):
            raise ValueError("two html_element rules target the same element")

        self._check_pdf_overlaps()
        return self

    def _check_pdf_overlaps(self) -> None:
        kept = [
            (r.page, reg.region_id, reg.bbox)
            for r in self.rules
            if isinstance(r, PdfRegionRule)
            for reg in r.regions
        ]
        for i, (pa, ia, ba) in enumerate(kept):
            for pb, ib, bb in kept[i + 1 :]:
                if pa == pb and ba.overlaps(bb):
                    raise ValueError(f"PDF regions {ia} and {ib} overlap on page {pa}")
        for ex in self.excluded:
            if ex.page is None or ex.bbox is None:
                continue
            for page, region_id, bbox in kept:
                if page == ex.page and bbox.overlaps(ex.bbox):
                    raise ValueError(f"kept region {region_id} overlaps an excluded region")

    def fingerprint(self) -> str:
        """Content fingerprint of the validated rules (independent of YAML formatting)."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LoadedRules(MitraModel):
    rules: ExtractionRuleSet
    file_sha256: Sha256  # exact bytes of the rule file
    fingerprint: Sha256  # canonical content


def load_rules(path: Path) -> LoadedRules:
    raw_bytes = path.read_bytes()
    ruleset = ExtractionRuleSet.model_validate(yaml.safe_load(raw_bytes))
    return LoadedRules(
        rules=ruleset,
        file_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        fingerprint=ruleset.fingerprint(),
    )

"""PDF extraction engine (docs/extraction_plan.md rev. 3, §3.3, §5 and §6).

``extract_pdf`` turns one cleared PDF source plus its validated rule set into
``ExtractedSection`` objects. The PDF's internal text order isn't its reading
order, so **only declared coordinate regions are read**:

1. **Bindings before parsing.** Same gate as HTML: approved source, cleared
   review, file SHA-256 equal to the manifest, registry (when set) and rule
   hashes, review-note hash and rule fingerprint.
2. **Regions.** Each region is read with pdfplumber ``within_bbox`` (characters
   only; images and vector graphics are never touched). A region fails the
   source if any character straddles its border (``crop`` vs ``within_bbox``),
   its anchor doesn't occur exactly once as declared, or its bullet count is off.
   Declared excluded regions must still show one of their markers, which proves
   the layout is the reviewed one.
3. **Normalise.** Lines are joined into paragraphs, "•" starts a list item, and a
   line ending in "-" joins the next line without a space (hyphen kept).
4. **Transform.** Sentence removals must match exactly once, in the declared
   region and nowhere else. The removed sentence's URL is kept in provenance
   with ``removed_sentence: true``.
5. **Emit.** ``text`` output is a paragraph-and-bullets section;
   ``columns`` output is ``StructuredColumns`` plus a labelled text serialisation.
   The forbidden-content scanner runs on the final text; sensitive terms or a
   review-note flag quarantine the section. Nothing is ever approved here.

Any failure raises ``ExtractionError`` and the source yields zero sections.
Messages and logs never contain document text.
"""

from __future__ import annotations

import hashlib
import io
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pdfplumber
from pydantic import ValidationError

from mitra.ingestion.acquisition import AcquisitionRecord, ReviewStatus
from mitra.ingestion.document_model import (
    BBox,
    Citation,
    Column,
    ExtractedSection,
    PdfLocator,
    ProvenanceLink,
    ReviewFlags,
    RuleReference,
    SectionState,
    StructuredColumns,
    compute_text_fingerprint,
)
from mitra.ingestion.extraction_rules import LoadedRules, PdfRegion, PdfRegionRule
from mitra.ingestion.extractors.html import ExtractionError
from mitra.ingestion.registry import DocumentFormat, SourceEntry, SourceStatus
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms
from mitra.observability.logging import get_logger

EXTRACTOR_VERSION: Final = "1.0.0"
BULLET: Final = "•"

log = get_logger(component="pdf_extractor")


def _norm(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\xa0", " ")
    return " ".join(value.split())


def _join(lines: list[str]) -> str:
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and not out.endswith(" -"):
            out += line  # "one-" + "time" -> "one-time"
        else:
            out += " " + line
    return out


@dataclass
class _Region:
    """Normalised content of one region: a lead paragraph and list items."""

    rule_region: PdfRegion
    flat: str  # all lines joined, used for anchor checks
    lead: str
    items: list[str] = field(default_factory=list)

    def parts(self) -> list[str]:
        return [self.lead, *self.items]


class _PdfSourceExtractor:
    def __init__(self, source: SourceEntry, record: AcquisitionRecord, loaded: LoadedRules):
        self.source = source
        self.record = record
        self.loaded = loaded
        self.rules = loaded.rules

    def fail(self, code: str, detail: str) -> ExtractionError:
        return ExtractionError(self.source.id, code, detail)

    # ----- bindings (same contract as the HTML extractor) -----

    def verify_bindings(self, raw: bytes) -> None:
        src, rec, rules = self.source, self.record, self.rules
        if src.status is not SourceStatus.APPROVED:
            raise self.fail("source_not_approved", f"registry status is '{src.status}'")
        if src.format is not DocumentFormat.PDF or rec.format is not DocumentFormat.PDF:
            raise self.fail("wrong_format", "the PDF extractor only accepts PDF sources")
        if rec.source_id != src.id or rules.source_id != src.id:
            raise self.fail("source_mismatch", "record, rules and source ids differ")
        if rules.format is not DocumentFormat.PDF:
            raise self.fail("wrong_format", "rule set is not for PDF")
        if rec.review_status is not ReviewStatus.CLEARED or not rec.review_note:
            raise self.fail("review_not_cleared", f"document review is '{rec.review_status}'")
        if self.loaded.fingerprint != rules.fingerprint():
            raise self.fail("rules_tampered", "rule fingerprint does not match rule content")
        actual = hashlib.sha256(raw).hexdigest()
        expected = {"manifest": rec.sha256, "rules": rules.source_sha256}
        if src.sha256 is not None:
            expected["registry"] = src.sha256
        for where, value in expected.items():
            if actual != value:
                raise self.fail(
                    "source_hash_mismatch",
                    f"file sha256 {actual[:12]} != {where} sha256 {value[:12]}",
                )
        note_hash = hashlib.sha256(rec.review_note.encode("utf-8")).hexdigest()
        if note_hash != rules.review_note_sha256:
            raise self.fail(
                "review_note_hash_mismatch",
                f"review note sha256 {note_hash[:12]} != rules {rules.review_note_sha256[:12]}",
            )

    # ----- region reading -----

    def page(self, pdf: Any, number: int, where: str) -> Any:
        if not 1 <= number <= len(pdf.pages):
            raise self.fail("page_missing", f"{where}: page {number} not in document")
        return pdf.pages[number - 1]

    def region_text(self, page: Any, bbox: BBox, where: str) -> list[str]:
        box = (bbox.x0, bbox.top, bbox.x1, bbox.bottom)
        if bbox.x1 > page.width or bbox.bottom > page.height:
            raise self.fail("region_outside_page", f"{where}: box exceeds the page")
        inside = page.within_bbox(box)
        touching = page.crop(box)
        straddling = len(touching.chars) - len(inside.chars)
        if straddling != 0:
            raise self.fail("straddling_chars", f"{where}: {straddling} chars cross the border")
        text = inside.extract_text() or ""
        return [line for line in (_norm(raw) for raw in text.split("\n")) if line]

    def read_region(self, page: Any, rule_id: str, region: PdfRegion) -> _Region:
        where = f"{rule_id}/{region.region_id}"
        lines = self.region_text(page, region.bbox, where)
        if not lines:
            raise self.fail("empty_region", f"{where}: no text in region")
        flat = _join(lines)
        anchor = _norm(region.anchor)
        ok = {
            "starts_with": flat.startswith(anchor),
            "contains": anchor in flat,
            "equals": flat == anchor,
        }[region.anchor_position]
        if not ok:
            raise self.fail("anchor_missing", f"{where}: anchor not found as declared")
        if flat.count(anchor) != 1:
            raise self.fail("anchor_count", f"{where}: anchor occurs {flat.count(anchor)} times")

        lead: list[str] = []
        items: list[list[str]] = []
        for line in lines:
            if line.startswith(BULLET):
                items.append([line[len(BULLET) :].strip()])
            elif items:
                items[-1].append(line)
            else:
                lead.append(line)
        joined_items = [_join(parts) for parts in items]
        if any(BULLET in part for part in [*lead, *joined_items]):
            raise self.fail("inline_bullet", f"{where}: a bullet is not at a line start")
        if any(not item for item in joined_items):
            raise self.fail("empty_bullet", f"{where}: a bullet has no text")
        if region.bullet_count is not None and len(joined_items) != region.bullet_count:
            raise self.fail(
                "bullet_count",
                f"{where}: {len(joined_items)} bullets, expected {region.bullet_count}",
            )
        return _Region(region, flat, _join(lead), joined_items)

    # ----- transformations -----

    def apply_removals(self, rule: PdfRegionRule, regions: list[_Region]) -> list[ProvenanceLink]:
        links: list[ProvenanceLink] = []
        for i, removal in enumerate(rule.remove_sentences, start=1):
            where = f"{rule.rule_id} removal #{i}"
            counts = {r.rule_region.region_id: sum(p.count(removal.exact_text) for p in r.parts())
                      for r in regions}  # fmt: skip
            if sum(counts.values()) != 1 or counts.get(removal.region_id or "") != 1:
                raise self.fail(
                    "sentence_removal_count",
                    f"{where}: matched {sum(counts.values())} times overall and "
                    f"{counts.get(removal.region_id or '', 0)} in region {removal.region_id}; "
                    "expected exactly 1 in the declared region",
                )
            target = next(r for r in regions if r.rule_region.region_id == removal.region_id)
            target.lead = _norm(target.lead.replace(removal.exact_text, " ", 1))
            target.items = [
                _norm(item.replace(removal.exact_text, " ", 1)) for item in target.items
            ]
            if removal.keep_url_in_provenance and removal.must_contain:
                href = removal.must_contain
                if not href.startswith(("http://", "https://")):
                    href = "https://" + href
                try:
                    links.append(
                        ProvenanceLink(
                            text=removal.exact_text,
                            href=href,  # type: ignore[arg-type]
                            removed_sentence=True,
                        )
                    )
                except ValidationError:
                    raise self.fail("invalid_link", f"{where}: destination is not a URL") from None
        return links

    # ----- rendering -----

    def render(
        self, rule: PdfRegionRule, regions: list[_Region]
    ) -> tuple[str, StructuredColumns | None]:
        rid = rule.rule_id
        body = [r for r in regions if r.rule_region.region_id != rule.title_region]
        if rule.title_region is not None:
            title_region = next(r for r in regions if r.rule_region.region_id == rule.title_region)
            if title_region.flat != _norm(rule.title) or title_region.items:
                raise self.fail("title_changed", f"{rid}: title region differs from the rule title")

        if rule.output == "columns":
            columns = []
            lines: list[str] = []
            for region in body:
                spec = region.rule_region
                if spec.column_key is None or spec.column_label is None:
                    raise self.fail("unlabelled_region", f"{rid}/{spec.region_id}: not a column")
                label = _norm(spec.column_label)
                if not region.lead.startswith(label):
                    raise self.fail("column_label", f"{rid}/{spec.region_id}: label not found")
                lead = region.lead[len(label) :].strip() or None
                if not region.items:
                    raise self.fail("empty_column", f"{rid}/{spec.region_id}: no items")
                columns.append(
                    Column(key=spec.column_key, label=label, lead=lead, items=tuple(region.items))
                )
                lines.append(f"{label}:")
                if lead:
                    lines.append(lead)
                lines.extend(f"- {item}" for item in region.items)
            return "\n".join(lines), StructuredColumns(columns=tuple(columns))

        lines = []
        title = _norm(rule.title)
        for n, region in enumerate(body):
            lead = region.lead
            if n == 0 and lead.startswith(title):
                lead = lead[len(title) :].strip()  # the heading is the section title, not text
            if lead:
                lines.append(lead)
            lines.extend(f"- {item}" for item in region.items)
        return "\n".join(lines), None

    def check_expectations(self, rule: PdfRegionRule, text: str, bullets: int) -> None:
        rid, exp = rule.rule_id, rule.expect
        if exp.element_counts:
            raise self.fail("unsupported_expectation", f"{rid}: element_counts is HTML-only")
        if exp.bullet_count is not None and bullets != exp.bullet_count:
            raise self.fail(
                "bullet_count", f"{rid}: {bullets} bullets, expected {exp.bullet_count}"
            )
        if not text.startswith(exp.starts_with):
            raise self.fail("starts_with", f"{rid}: text does not start with the expected prefix")
        if exp.ends_with is not None and not text.endswith(exp.ends_with):
            raise self.fail("ends_with", f"{rid}: text does not end with the expected suffix")
        if not exp.min_chars <= len(text) <= exp.max_chars:
            raise self.fail("length", f"{rid}: {len(text)} chars outside bounds")

    # ----- whole source -----

    def run(self, raw: bytes) -> tuple[ExtractedSection, ...]:
        self.verify_bindings(raw)
        try:
            pdf = pdfplumber.open(io.BytesIO(raw))
        except Exception:  # pdfminer raises a variety of parser errors
            raise self.fail("unreadable_pdf", "document could not be parsed as PDF") from None
        with pdf:
            return self._extract(pdf)

    def _extract(self, pdf: Any) -> tuple[ExtractedSection, ...]:
        if self.rules.identifier is not None:
            whole = _norm(" ".join(p.extract_text() or "" for p in pdf.pages))
            if _norm(self.rules.identifier) not in whole:
                raise self.fail("identifier_missing", "citation identifier not found in document")
        if self.rules.published is not None:
            raise self.fail("unsupported_rule", "published markers are not supported for PDF yet")
        for i, excluded in enumerate(self.rules.excluded, start=1):
            if excluded.page is None or excluded.bbox is None:
                continue
            page = self.page(pdf, excluded.page, f"excluded #{i}")
            text = _join(self.region_text(page, excluded.bbox, f"excluded #{i}")).casefold()
            if not any(_norm(m).casefold() in text for m in excluded.marker_phrases):
                raise self.fail("excluded_region_changed", f"excluded #{i}: marker not found")

        by_id = {r.rule_id: r for r in self.rules.rules}
        sections = []
        last_key: tuple[int, float] | None = None
        for order, rid in enumerate(self.rules.reading_order, start=1):
            rule = by_id[rid]
            if not isinstance(rule, PdfRegionRule):
                raise self.fail("wrong_rule_kind", f"{rid}: '{rule.kind}' is not a PDF rule")
            key = (rule.page, min(r.bbox.top for r in rule.regions))
            if last_key is not None and key <= last_key:
                raise self.fail("reading_order", f"{rid}: reading_order does not follow the page")
            last_key = key

            page = self.page(pdf, rule.page, rid)
            regions = [self.read_region(page, rid, region) for region in rule.regions]
            links = self.apply_removals(rule, regions)
            text, structured = self.render(rule, regions)
            bullets = sum(len(r.items) for r in regions)
            self.check_expectations(rule, text, bullets)
            sections.append(self.build(order, rule, text, structured, links))
        self.check_exclusions(sections)
        return tuple(sections)

    def build(
        self,
        order: int,
        rule: PdfRegionRule,
        text: str,
        structured: StructuredColumns | None,
        links: list[ProvenanceLink],
    ) -> ExtractedSection:
        rid = rule.rule_id
        hits = forbidden_hits(text) + forbidden_hits(rule.title)
        if hits:
            raise self.fail("forbidden_content", f"{rid}: forbidden content {sorted(set(hits))}")
        flags = ReviewFlags(review_note=rule.human_review, sensitive_terms=sensitive_terms(text))
        src, rec = self.source, self.record
        try:
            return ExtractedSection(
                section_id=f"{src.id}#{rid}",
                source_id=src.id,
                source_sha256=rec.sha256,
                licence_type=src.licence.type,
                title=rule.title,
                text=text,
                structured=structured,
                order=order,
                locator=PdfLocator(
                    page=rule.page,
                    region_ids=tuple(r.region_id for r in rule.regions),
                    bboxes=tuple(r.bbox for r in rule.regions),
                ),
                citation=Citation(
                    publisher=src.publisher,
                    title=src.name,
                    identifier=self.rules.identifier,
                    published_date=self.rules.published.date if self.rules.published else None,
                    url=src.source_url,
                    final_url=rec.final_url,
                    attribution=src.licence.attribution_text or f"Source: {src.publisher}.",
                ),
                links=tuple(links),
                rules=RuleReference(
                    rules_version=self.rules.rules_version,
                    rules_sha256=self.loaded.file_sha256,
                    extractor_version=EXTRACTOR_VERSION,
                ),
                text_sha256=compute_text_fingerprint(text, structured),
                state=SectionState.QUARANTINED if flags.any else SectionState.EXTRACTED,
                flags=flags,
            )
        except ValidationError as exc:
            fields = sorted({".".join(map(str, e["loc"])) or "section" for e in exc.errors()})
            raise self.fail(
                "invalid_section", f"{rid}: section failed validation {fields}"
            ) from None

    def check_exclusions(self, sections: list[ExtractedSection]) -> None:
        for section in sections:
            haystack = section.text.casefold()
            for i, excluded in enumerate(self.rules.excluded, start=1):
                if any(_norm(m).casefold() in haystack for m in excluded.marker_phrases):
                    raise self.fail(
                        "excluded_content",
                        f"{section.section_id}: contains a marker of excluded section #{i}",
                    )


def extract_pdf(
    *,
    source: SourceEntry,
    record: AcquisitionRecord,
    file_path: Path,
    loaded: LoadedRules,
) -> tuple[ExtractedSection, ...]:
    """Extract one cleared PDF source; all-or-nothing (raises ``ExtractionError``)."""
    extractor = _PdfSourceExtractor(source, record, loaded)
    try:
        raw = file_path.read_bytes()
    except OSError:
        raise extractor.fail("file_unreadable", "acquired file cannot be read") from None
    try:
        sections = extractor.run(raw)
    except ExtractionError as exc:
        log.warning("pdf_extraction_failed", source_id=source.id, code=exc.code)
        raise
    log.info(
        "pdf_extraction_complete",
        source_id=source.id,
        source_sha256=record.sha256[:12],
        sections=len(sections),
        quarantined=sum(s.state is SectionState.QUARANTINED for s in sections),
        chars=sum(len(s.text) for s in sections),
    )
    return sections

"""ePub extraction engine (docs/extraction_plan.md rev. 3, §3.4, §5 and §6).

``extract_epub`` turns one cleared ePub source plus its validated rule set into
``ExtractedSection`` objects. Only ``epub_paragraph`` rules are supported: the
N-th ``<p>`` under one exact heading in one spine XHTML file.

1. **Bindings before parsing.** Same gate as HTML and PDF: approved source,
   cleared review, file SHA-256 equal to the manifest, registry (when set) and
   rule hashes, review-note hash and rule fingerprint.
2. **Container.** The ZIP is checked before anything is parsed: ``mimetype``
   first, stored and exact; no encrypted entries, duplicate names, absolute or
   ``..`` paths; bounded sizes. ``META-INF/container.xml`` names one OPF; the
   OPF and container must not declare a DOCTYPE or entities. The rule's file
   must be an XHTML item of the OPF **spine**. Nothing else (images, CSS, nav,
   OPF metadata) is read as content.
3. **Paragraphs.** Exactly one heading of the declared level must have the
   exact text; the section runs to the next heading of the same or higher
   level; its ``<p>`` count must equal ``expected_paragraphs``. The selected
   paragraph must start with ``starts_with``, and no other paragraph in the file
   may start with it (a duplicated anchor is ambiguous). Rules sharing a heading
   must agree on the paragraph count. Media inside a paragraph is never read.
4. **Emit.** Text is the paragraph's NFC-normalised text; link wording stays,
   destinations go to provenance (Q7). The forbidden scanner runs; sensitive
   terms or a review-note flag quarantine the section. ``expect_quarantined``
   rules fail the source if nothing quarantines them. Nothing is approved here.

Any failure raises ``ExtractionError`` and the source yields zero sections.
Messages and logs never contain document text.
"""

from __future__ import annotations

import hashlib
import io
import posixpath
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from bs4.element import Tag
from pydantic import ValidationError

from mitra.ingestion.acquisition import AcquisitionRecord, ReviewStatus
from mitra.ingestion.document_model import (
    Citation,
    EpubLocator,
    ExtractedSection,
    ProvenanceLink,
    ReviewFlags,
    RuleReference,
    SectionState,
    compute_text_fingerprint,
)
from mitra.ingestion.extraction_rules import EpubParagraphRule, LoadedRules
from mitra.ingestion.extractors.html import DROP_TAGS, MEDIA_TAGS, ExtractionError
from mitra.ingestion.registry import DocumentFormat, SourceEntry, SourceStatus
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms
from mitra.observability.logging import get_logger

EXTRACTOR_VERSION: Final = "1.0.0"
MIMETYPE: Final = b"application/epub+zip"
XHTML_MEDIA_TYPE: Final = "application/xhtml+xml"
MAX_ENTRIES: Final = 200
MAX_ENTRY_BYTES: Final = 2_000_000
MAX_TOTAL_BYTES: Final = 10_000_000
_NS: Final = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
}

log = get_logger(component="epub_extractor")


def _norm(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\xa0", " ")
    return " ".join(value.split())


def _heading_level(tag: Tag) -> int | None:
    name = tag.name or ""
    if len(name) == 2 and name[0] == "h" and name[1] in "123456":
        return int(name[1])
    return None


class _EpubSourceExtractor:
    def __init__(self, source: SourceEntry, record: AcquisitionRecord, loaded: LoadedRules):
        self.source = source
        self.record = record
        self.loaded = loaded
        self.rules = loaded.rules

    def fail(self, code: str, detail: str) -> ExtractionError:
        return ExtractionError(self.source.id, code, detail)

    # ----- step 1: bindings (same contract as the HTML and PDF extractors) -----

    def verify_bindings(self, raw: bytes) -> None:
        src, rec, rules = self.source, self.record, self.rules
        if src.status is not SourceStatus.APPROVED:
            raise self.fail("source_not_approved", f"registry status is '{src.status}'")
        if src.format is not DocumentFormat.EPUB or rec.format is not DocumentFormat.EPUB:
            raise self.fail("wrong_format", "the ePub extractor only accepts ePub sources")
        if rec.source_id != src.id or rules.source_id != src.id:
            raise self.fail("source_mismatch", "record, rules and source ids differ")
        if rules.format is not DocumentFormat.EPUB:
            raise self.fail("wrong_format", "rule set is not for ePub")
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

    # ----- step 2: container -----

    def open_zip(self, raw: bytes) -> zipfile.ZipFile:
        try:
            archive = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise self.fail("not_epub", "file is not a ZIP container") from None
        infos = archive.infolist()
        if not infos or len(infos) > MAX_ENTRIES:
            raise self.fail("epub_structure", f"{len(infos)} ZIP entries")
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise self.fail("epub_structure", "duplicate ZIP entry names")
        total = 0
        for info in infos:
            name = info.filename
            if (
                name.startswith("/")
                or "\\" in name
                or ".." in name.split("/")
                or ":" in name.split("/", 1)[0]
            ):
                raise self.fail("epub_structure", "unsafe ZIP entry path")
            if info.flag_bits & 0x1:
                raise self.fail("epub_structure", "encrypted ZIP entry")
            if info.file_size > MAX_ENTRY_BYTES:
                raise self.fail("epub_structure", "ZIP entry exceeds size limit")
            total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise self.fail("epub_structure", "ZIP content exceeds size limit")
        first = infos[0]
        if first.filename != "mimetype" or first.compress_type != zipfile.ZIP_STORED:
            raise self.fail("epub_structure", "'mimetype' must be the first, stored entry")
        if self.read(archive, "mimetype") != MIMETYPE:
            raise self.fail("epub_structure", "unexpected mimetype")
        return archive

    def read(self, archive: zipfile.ZipFile, name: str) -> bytes:
        try:
            with archive.open(name) as handle:
                data = handle.read(MAX_ENTRY_BYTES + 1)
        except KeyError:
            raise self.fail("epub_structure", f"missing entry '{name}'") from None
        except (zipfile.BadZipFile, OSError, RuntimeError):
            raise self.fail("epub_structure", f"entry '{name}' cannot be read") from None
        if len(data) > MAX_ENTRY_BYTES:
            raise self.fail("epub_structure", f"entry '{name}' exceeds size limit")
        return data

    def xml(self, data: bytes, name: str) -> ET.Element:
        if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
            raise self.fail("epub_structure", f"'{name}' declares a DOCTYPE or entities")
        try:
            return ET.fromstring(data)  # noqa: S314 - DOCTYPE/entities rejected above
        except ET.ParseError:
            raise self.fail("epub_structure", f"'{name}' is not well-formed XML") from None

    def spine(self, archive: zipfile.ZipFile) -> list[str]:
        """Return the spine's XHTML file paths (relative to the archive root)."""
        container = self.xml(self.read(archive, "META-INF/container.xml"), "container.xml")
        rootfiles = container.findall("c:rootfiles/c:rootfile", _NS)
        if len(rootfiles) != 1 or not rootfiles[0].get("full-path"):
            raise self.fail("epub_structure", f"container names {len(rootfiles)} rootfiles")
        opf_path = str(rootfiles[0].get("full-path"))
        opf = self.xml(self.read(archive, opf_path), "OPF")
        base = posixpath.dirname(opf_path)
        items: dict[str, tuple[str, str]] = {}
        for item in opf.findall("opf:manifest/opf:item", _NS):
            item_id, href = item.get("id"), item.get("href")
            if not item_id or not href or item_id in items:
                raise self.fail("epub_structure", "invalid or duplicate manifest item")
            items[item_id] = (
                posixpath.normpath(posixpath.join(base, href)),
                item.get("media-type", ""),
            )
        paths: list[str] = []
        for ref in opf.findall("opf:spine/opf:itemref", _NS):
            idref = ref.get("idref", "")
            if idref not in items:
                raise self.fail("epub_structure", "spine references an unknown item")
            path, media_type = items[idref]
            if media_type == XHTML_MEDIA_TYPE:
                paths.append(path)
        if not paths or len(set(paths)) != len(paths):
            raise self.fail("epub_structure", "spine is empty or repeats a document")
        return paths

    def parse(self, archive: zipfile.ZipFile, path: str) -> BeautifulSoup:
        try:
            markup = self.read(archive, path).decode("utf-8")
        except UnicodeDecodeError:
            raise self.fail("not_utf8", f"'{path}' is not valid UTF-8") from None
        soup = BeautifulSoup(markup, "html.parser")
        for el in soup.find_all([*DROP_TAGS, *MEDIA_TAGS]):
            el.decompose()
        for el in soup.find_all(hidden=True):
            el.decompose()
        return soup

    # ----- step 3: paragraphs -----

    def section_paragraphs(self, soup: BeautifulSoup, rule: EpubParagraphRule) -> list[Tag]:
        rid, level, text = rule.rule_id, rule.heading.level, _norm(rule.heading.text)
        headings = [h for h in soup.find_all(f"h{level}") if _norm(h.get_text()) == text]
        if len(headings) != 1:
            raise self.fail("heading_count", f"{rid}: heading matched {len(headings)} times")
        paragraphs: list[Tag] = []
        for node in headings[0].next_elements:
            if not isinstance(node, Tag):
                continue
            found = _heading_level(node)
            if found is not None and found <= level:
                break
            if node.name == "p":
                paragraphs.append(node)
        if len(paragraphs) != rule.expected_paragraphs:
            raise self.fail(
                "paragraph_count",
                f"{rid}: {len(paragraphs)} paragraphs, expected {rule.expected_paragraphs}",
            )
        return paragraphs

    def links(self, paragraph: Tag, rid: str) -> list[ProvenanceLink]:
        out: list[ProvenanceLink] = []
        for anchor in paragraph.find_all("a"):
            href = str(anchor.get("href", "")).strip()
            text = _norm(anchor.get_text())
            if not href or not text:
                continue
            if urlparse(href).scheme not in {"http", "https"}:
                raise self.fail("unsupported_link_scheme", f"{rid}: link is not absolute http(s)")
            try:
                out.append(ProvenanceLink(text=text, href=href))  # type: ignore[arg-type]
            except ValidationError:
                raise self.fail("invalid_link", f"{rid}: link is not a valid URL") from None
        return out

    def check_expectations(self, rule: EpubParagraphRule, text: str) -> None:
        rid, exp = rule.rule_id, rule.expect
        if exp.element_counts or exp.bullet_count is not None:
            raise self.fail("unsupported_rule", f"{rid}: element/bullet counts are not ePub rules")
        if rule.remove_sentences:
            raise self.fail("unsupported_rule", f"{rid}: sentence removals are not ePub rules yet")
        if not text:
            raise self.fail("empty_section", f"{rid}: no text")
        if not text.startswith(exp.starts_with):
            raise self.fail("starts_with", f"{rid}: text does not start with the expected prefix")
        if exp.ends_with is not None and not text.endswith(exp.ends_with):
            raise self.fail("ends_with", f"{rid}: text does not end with the expected suffix")
        if not exp.min_chars <= len(text) <= exp.max_chars:
            raise self.fail("length", f"{rid}: {len(text)} chars outside bounds")

    # ----- whole source -----

    def run(self, raw: bytes) -> tuple[ExtractedSection, ...]:
        self.verify_bindings(raw)
        if self.rules.published is not None:
            raise self.fail("unsupported_rule", "published markers are not supported for ePub yet")
        with self.open_zip(raw) as archive:
            spine = self.spine(archive)
            soups: dict[str, BeautifulSoup] = {}
            by_id = {r.rule_id: r for r in self.rules.rules}
            counts: dict[tuple[str, int, str], int] = {}
            sections: list[ExtractedSection] = []
            last_key: tuple[int, int] | None = None
            for order, rid in enumerate(self.rules.reading_order, start=1):
                rule = by_id[rid]
                if not isinstance(rule, EpubParagraphRule):
                    raise self.fail("wrong_rule_kind", f"{rid}: '{rule.kind}' is not an ePub rule")
                if rule.file not in spine:
                    raise self.fail("file_not_in_spine", f"{rid}: rule file is not in the spine")
                heading_key = (rule.file, rule.heading.level, _norm(rule.heading.text))
                if counts.setdefault(heading_key, rule.expected_paragraphs) != (
                    rule.expected_paragraphs
                ):
                    raise self.fail("rule_conflict", f"{rid}: paragraph count disagrees")
                if rule.file not in soups:
                    soups[rule.file] = self.parse(archive, rule.file)
                soup = soups[rule.file]

                paragraphs = self.section_paragraphs(soup, rule)
                target = paragraphs[rule.paragraph_index - 1]
                text = _norm(target.get_text())
                self.check_expectations(rule, text)
                prefix = _norm(rule.expect.starts_with)
                starts = [p for p in soup.find_all("p") if _norm(p.get_text()).startswith(prefix)]
                if len(starts) != 1:
                    raise self.fail(
                        "anchor_not_unique", f"{rid}: anchor starts {len(starts)} paragraphs"
                    )

                position = next(i for i, p in enumerate(soup.find_all("p")) if p is target)
                key = (spine.index(rule.file), position)
                if last_key is not None and key <= last_key:
                    raise self.fail(
                        "reading_order", f"{rid}: reading_order does not follow the book"
                    )
                last_key = key
                sections.append(self.build(order, rule, text, self.links(target, rid)))

            if self.rules.identifier is not None:
                whole = _norm(" ".join(s.get_text(" ") for s in soups.values()))
                if _norm(self.rules.identifier) not in whole:
                    raise self.fail(
                        "identifier_missing", "citation identifier not found in document"
                    )
        self.check_exclusions(sections)
        return tuple(sections)

    def build(
        self, order: int, rule: EpubParagraphRule, text: str, links: list[ProvenanceLink]
    ) -> ExtractedSection:
        rid = rule.rule_id
        hits = forbidden_hits(text) + forbidden_hits(rule.title)
        if hits:
            raise self.fail("forbidden_content", f"{rid}: forbidden content {sorted(set(hits))}")
        flags = ReviewFlags(review_note=rule.human_review, sensitive_terms=sensitive_terms(text))
        if rule.expect_quarantined and not flags.any:
            raise self.fail(
                "expected_quarantine", f"{rid}: section is pinned as quarantined but has no flag"
            )
        src, rec = self.source, self.record
        try:
            return ExtractedSection(
                section_id=f"{src.id}#{rid}",
                source_id=src.id,
                source_sha256=rec.sha256,
                licence_type=src.licence.type,
                title=rule.title,
                text=text,
                order=order,
                locator=EpubLocator(
                    file=rule.file,
                    heading_text=rule.heading.text,
                    paragraph_index=rule.paragraph_index,
                ),
                citation=Citation(
                    publisher=src.publisher,
                    title=src.name,
                    identifier=self.rules.identifier,
                    published_date=None,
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
                text_sha256=compute_text_fingerprint(text, None),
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


def extract_epub(
    *,
    source: SourceEntry,
    record: AcquisitionRecord,
    file_path: Path,
    loaded: LoadedRules,
) -> tuple[ExtractedSection, ...]:
    """Extract one cleared ePub source; all-or-nothing (raises ``ExtractionError``)."""
    extractor = _EpubSourceExtractor(source, record, loaded)
    try:
        raw = file_path.read_bytes()
    except OSError:
        raise extractor.fail("file_unreadable", "acquired file cannot be read") from None
    try:
        sections = extractor.run(raw)
    except ExtractionError as exc:
        log.warning("epub_extraction_failed", source_id=source.id, code=exc.code)
        raise
    log.info(
        "epub_extraction_complete",
        source_id=source.id,
        source_sha256=record.sha256[:12],
        sections=len(sections),
        quarantined=sum(s.state is SectionState.QUARANTINED for s in sections),
        chars=sum(len(s.text) for s in sections),
    )
    return sections

"""HTML extraction engine (docs/extraction_plan.md rev. 3, §1, §3, §5 and §6).

``extract_html`` turns one cleared HTML source plus its validated rule set into
``ExtractedSection`` objects. It is an allow-list engine that fails closed:

1. **Bindings before parsing.** The source must be approved and HTML, its
   acquisition review ``cleared``, and the file's SHA-256 must equal the manifest
   hash, the registry hash (when set) and the rule set's ``source_sha256``. The
   rule set's ``review_note_sha256`` must equal the hash of the manifest review
   note, so rules written for a different review can't be used.
2. **Parse and strip.** ``html.parser`` via BeautifulSoup (both MIT). Scripts,
   styles, navigation, page chrome, forms and ``hidden`` elements are removed.
   Media (img, iframe, svg, figure…) is kept only so it can be counted; its text
   is never read.
3. **Apply rules.** Each rule's ``root`` must match exactly one element, and all
   matching happens inside it with the restricted selector grammar. Headings are
   matched by id **and** level **and** exact text; containers must be unique and
   element counts exact.
4. **Validate.** Rules may not overlap, must follow document order, sentence
   removals must match exactly once, expectations must hold, excluded-section
   marker phrases must be absent and the forbidden-content scanner must be clean.
5. **Emit.** Sections are ``extracted`` or ``quarantined`` (review-note flag or
   sensitive-topic terms). Nothing is ever approved here.

Any failure raises ``ExtractionError`` and the source yields **zero** sections.
There is no fallback to whole-document text. Error messages and logs carry
rule IDs, counts, categories and hash prefixes, never document text.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PageElement, Tag
from pydantic import ValidationError

from mitra.ingestion.acquisition import AcquisitionRecord, ReviewStatus
from mitra.ingestion.document_model import (
    Citation,
    ExtractedSection,
    HtmlLocator,
    ProvenanceLink,
    ReviewFlags,
    RuleReference,
    SectionState,
    compute_text_fingerprint,
)
from mitra.ingestion.extraction_rules import (
    HtmlElementRule,
    HtmlSectionRule,
    LoadedRules,
    validate_root_selector,
    validate_scoped_selector,
)
from mitra.ingestion.registry import DocumentFormat, SourceEntry, SourceStatus
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms
from mitra.observability.logging import get_logger

EXTRACTOR_VERSION: Final = "1.0.0"

# Removed from the tree before anything is matched or read.
DROP_TAGS: Final = frozenset(
    {
        "script", "style", "noscript", "template", "nav", "header", "footer", "aside",
        "form", "button", "input", "select", "textarea", "label", "link", "meta",
        "object", "embed", "canvas", "dialog",
    }
)  # fmt: skip
# Kept so expectations can count them, but their text is never read.
MEDIA_TAGS: Final = frozenset(
    {
        "img", "iframe", "svg", "figure", "figcaption", "picture", "video", "audio",
        "source", "track", "map", "math",
    }
)  # fmt: skip
HEADING_TAGS: Final = ("h1", "h2", "h3", "h4", "h5", "h6")
BLOCK_TAGS: Final = frozenset(
    {
        *HEADING_TAGS, "p", "li", "div", "section", "article", "main", "td", "th", "dd",
        "dt", "blockquote", "pre", "ul", "ol", "dl", "table", "tr", "caption",
    }
)  # fmt: skip

_IDENT_PART = re.compile(r"([#.])([A-Za-z_][A-Za-z0-9_-]*)")
_TAG_PART = re.compile(r"^[a-z][a-z0-9]*")
_SPACES = re.compile(r"[^\S\n]+")

log = get_logger(component="html_extractor")


class ExtractionError(Exception):
    """The source failed extraction. The message never contains document text."""

    def __init__(self, source_id: str, code: str, detail: str) -> None:
        self.source_id = source_id
        self.code = code
        super().__init__(f"{source_id}: [{code}] {detail}")


# ---------------- restricted selector matching (grammar: extraction_rules) ----------------


@dataclass(frozen=True)
class _Compound:
    tag: str | None
    element_id: str | None
    classes: frozenset[str]

    def matches(self, el: Tag) -> bool:
        if self.tag is not None and el.name != self.tag:
            return False
        if self.element_id is not None and el.get("id") != self.element_id:
            return False
        return self.classes <= set(el.get_attribute_list("class"))


def _compound(part: str) -> _Compound:
    tag_match = _TAG_PART.match(part)
    tag = tag_match.group(0) if tag_match else None
    element_id: str | None = None
    classes: set[str] = set()
    for kind, name in _IDENT_PART.findall(part):
        if kind == "#":
            element_id = name
        else:
            classes.add(name)
    return _Compound(tag, element_id, frozenset(classes))


def _select_scoped(root: Tag, selector: str) -> list[Tag]:
    """Descendant-combinator matching strictly inside ``root`` (root itself excluded)."""
    validate_scoped_selector(selector)  # defence in depth: never trust a constructed rule
    chain = [_compound(p) for p in selector.split(" ")]
    found = []
    for el in root.find_all(True):
        if not chain[-1].matches(el):
            continue
        remaining = chain[:-1]
        ancestor = el.parent
        while remaining and ancestor is not None and ancestor is not root:
            if remaining[-1].matches(ancestor):
                remaining.pop()
            ancestor = ancestor.parent
        if not remaining:
            found.append(el)
    return found


def _select_root(soup: BeautifulSoup, selector: str) -> list[Tag]:
    validate_root_selector(selector)
    compound = _compound(selector)
    return [el for el in soup.find_all(True) if compound.matches(el)]


# ---------------- text helpers ----------------


def _norm(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\xa0", " ")
    return " ".join(value.split())


def _clean_lines(text: str) -> str:
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def _is_text(node: PageElement) -> bool:
    # Exact type: excludes Comment, Doctype, CData, ProcessingInstruction, etc.
    return type(node) is NavigableString


@dataclass
class _Rendered:
    text: str
    links: list[ProvenanceLink]
    text_nodes: set[int] = field(default_factory=set)


# ---------------- the engine ----------------


class _HtmlSourceExtractor:
    def __init__(self, source: SourceEntry, record: AcquisitionRecord, loaded: LoadedRules):
        self.source = source
        self.record = record
        self.loaded = loaded
        self.rules = loaded.rules

    def fail(self, code: str, detail: str) -> ExtractionError:
        return ExtractionError(self.source.id, code, detail)

    # ----- step 1: bindings -----

    def verify_bindings(self, raw: bytes) -> None:
        src, rec, rules = self.source, self.record, self.rules
        if src.status is not SourceStatus.APPROVED:
            raise self.fail("source_not_approved", f"registry status is '{src.status}'")
        if src.format is not DocumentFormat.HTML or rec.format is not DocumentFormat.HTML:
            raise self.fail("wrong_format", "the HTML extractor only accepts HTML sources")
        if rec.source_id != src.id or rules.source_id != src.id:
            raise self.fail("source_mismatch", "record, rules and source ids differ")
        if rules.format is not DocumentFormat.HTML:
            raise self.fail("wrong_format", "rule set is not for HTML")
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

    # ----- step 2: parse -----

    def parse(self, raw: bytes) -> BeautifulSoup:
        try:
            markup = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise self.fail("not_utf8", "document is not valid UTF-8") from None
        soup = BeautifulSoup(markup, "html.parser")
        for el in soup.find_all(list(DROP_TAGS)):
            el.decompose()
        for el in soup.find_all(hidden=True):
            el.decompose()
        return soup

    # ----- step 3: rules -----

    def root_of(self, soup: BeautifulSoup, selector: str, rule_id: str) -> Tag:
        try:
            matches = _select_root(soup, selector)
        except ValueError:
            raise self.fail("unsupported_selector", f"{rule_id}: root selector rejected") from None
        if len(matches) != 1:
            raise self.fail("root_count", f"{rule_id}: root matched {len(matches)} elements")
        return matches[0]

    def section_nodes(
        self, soup: BeautifulSoup, rule: HtmlSectionRule
    ) -> tuple[Tag, list[PageElement]]:
        rid = rule.rule_id
        root = self.root_of(soup, rule.root, rid)
        heading_tag = f"h{rule.heading.level}"
        by_id = soup.find_all(id=rule.heading.id or "")
        if len(by_id) != 1:
            raise self.fail("heading_count", f"{rid}: heading id matched {len(by_id)} elements")
        heading = by_id[0]
        if not any(parent is root for parent in heading.parents):
            raise self.fail("outside_root", f"{rid}: heading is outside the declared root")
        if heading.name != heading_tag:
            raise self.fail(
                "heading_level", f"{rid}: heading is <{heading.name}>, expected <{heading_tag}>"
            )
        if _norm(heading.get_text()) != _norm(rule.heading.text):
            raise self.fail("heading_text_changed", f"{rid}: heading text differs from the rule")
        same_text = [
            h for h in root.find_all(heading_tag) if _norm(h.get_text()) == _norm(rule.heading.text)
        ]
        if len(same_text) != 1:
            raise self.fail("duplicate_heading", f"{rid}: {len(same_text)} headings share the text")

        inside_root = {id(n) for n in root.descendants}
        own = {id(n) for n in heading.descendants}
        stop_levels = set(HEADING_TAGS[: rule.heading.level])
        nodes: list[PageElement] = []
        for node in heading.next_elements:
            if id(node) not in inside_root:
                break
            if isinstance(node, Tag) and node.name in stop_levels:
                break
            if id(node) in own:
                continue
            nodes.append(node)
        return heading, nodes

    def element_nodes(
        self, soup: BeautifulSoup, rule: HtmlElementRule
    ) -> tuple[Tag, list[PageElement]]:
        rid = rule.rule_id
        root = self.root_of(soup, rule.root, rid)
        try:
            containers = _select_scoped(root, rule.container_selector)
        except ValueError:
            raise self.fail("unsupported_selector", f"{rid}: container selector rejected") from None
        if len(containers) != 1:
            raise self.fail(
                "container_count", f"{rid}: container matched {len(containers)} elements"
            )
        children = [
            c for c in containers[0].children if isinstance(c, Tag) and c.name == rule.element
        ]
        if len(children) != rule.expected_siblings:
            raise self.fail(
                "element_count",
                f"{rid}: {len(children)} <{rule.element}> children, "
                f"expected {rule.expected_siblings}",
            )
        target = children[rule.index - 1]
        return target, [target, *target.descendants]

    # ----- rendering -----

    def render(
        self, nodes: Sequence[PageElement], rid: str, *, collect_links: bool = True
    ) -> _Rendered:
        # (block id, nearest <li> id or None, strings). The first non-empty block of each
        # list item gets the "- " marker, also when the <li> wraps <p> blocks.
        blocks: list[tuple[int, int | None, list[str]]] = []
        links: list[ProvenanceLink] = []
        seen_anchors: set[int] = set()
        text_nodes: set[int] = set()
        for node in nodes:
            if not _is_text(node):
                continue
            block: Tag | None = None
            anchor: Tag | None = None
            item: Tag | None = None
            skip = False
            for parent in node.parents:
                if parent.name in MEDIA_TAGS:
                    skip = True
                    break
                if anchor is None and parent.name == "a" and parent.get("href") is not None:
                    anchor = parent
                if block is None and parent.name in BLOCK_TAGS:
                    block = parent
                if item is None and parent.name == "li":
                    item = parent
            if skip or block is None:
                continue
            text_nodes.add(id(node))
            if blocks and blocks[-1][0] == id(block):
                blocks[-1][2].append(str(node))
            else:
                blocks.append((id(block), id(item) if item is not None else None, [str(node)]))
            if collect_links and anchor is not None and id(anchor) not in seen_anchors:
                seen_anchors.add(id(anchor))
                link = self.link(anchor, rid)
                if link is not None:
                    links.append(link)
        lines = []
        marked: set[int] = set()
        for _, item_id, strings in blocks:
            line = _norm("".join(strings))
            if not line:
                continue
            if item_id is not None and item_id not in marked:
                marked.add(item_id)
                line = f"- {line}"
            lines.append(line)
        return _Rendered("\n".join(lines), links, text_nodes)

    def link(self, anchor: Tag, rid: str) -> ProvenanceLink | None:
        text = _norm(anchor.get_text())
        href = str(anchor.get("href", "")).strip()
        if not text or not href:
            return None
        absolute = urljoin(str(self.record.final_url), href)
        if urlparse(absolute).scheme not in {"http", "https"}:
            raise self.fail("unsupported_link_scheme", f"{rid}: link is not http(s)")
        try:
            return ProvenanceLink(text=text, href=absolute)  # type: ignore[arg-type]
        except ValidationError:
            raise self.fail("invalid_link", f"{rid}: link destination is not a valid URL") from None

    # ----- validation of one rule's output -----

    def apply_removals(
        self, rule: HtmlSectionRule | HtmlElementRule, text: str, links: list[ProvenanceLink]
    ) -> tuple[str, list[ProvenanceLink]]:
        for i, removal in enumerate(rule.remove_sentences, start=1):
            count = text.count(removal.exact_text)
            if count != removal.expected_matches:
                raise self.fail(
                    "sentence_removal_count",
                    f"{rule.rule_id}: removal #{i} matched {count} times, expected exactly 1",
                )
            text = _clean_lines(text.replace(removal.exact_text, " ", 1))
            kept: list[ProvenanceLink] = []
            for link in links:
                if link.text in removal.exact_text:
                    if removal.keep_url_in_provenance:
                        kept.append(link.model_copy(update={"removed_sentence": True}))
                else:
                    kept.append(link)
            links = kept
        return text, links

    def check_expectations(
        self, rule: HtmlSectionRule | HtmlElementRule, nodes: Sequence[PageElement], text: str
    ) -> None:
        rid, exp = rule.rule_id, rule.expect
        tags = [n.name for n in nodes if isinstance(n, Tag)]
        for tag, expected in exp.element_counts.items():
            if tags.count(tag) != expected:
                raise self.fail(
                    "element_count", f"{rid}: {tags.count(tag)} <{tag}>, expected {expected}"
                )
        if exp.bullet_count is not None and tags.count("li") != exp.bullet_count:
            raise self.fail(
                "bullet_count", f"{rid}: {tags.count('li')} bullets, expected {exp.bullet_count}"
            )
        if not text:
            raise self.fail("empty_section", f"{rid}: no text")
        if not text.startswith(exp.starts_with):
            raise self.fail("starts_with", f"{rid}: text does not start with the expected prefix")
        if exp.ends_with is not None and not text.endswith(exp.ends_with):
            raise self.fail("ends_with", f"{rid}: text does not end with the expected suffix")
        if not exp.min_chars <= len(text) <= exp.max_chars:
            raise self.fail(
                "length", f"{rid}: {len(text)} chars outside [{exp.min_chars}, {exp.max_chars}]"
            )

    # ----- whole source -----

    def run(self, raw: bytes) -> tuple[ExtractedSection, ...]:
        self.verify_bindings(raw)
        soup = self.parse(raw)
        positions = {id(el): i for i, el in enumerate(soup.find_all(True))}

        published = None
        if self.rules.published is not None:
            visible = _norm(
                " ".join(
                    self.render(
                        list(soup.descendants), "published", collect_links=False
                    ).text.split("\n")
                )
            )
            count = visible.count(_norm(self.rules.published.marker))
            if count != 1:
                raise self.fail("published_marker", f"date marker found {count} times, expected 1")
            published = self.rules.published.date

        by_id = {r.rule_id: r for r in self.rules.rules}
        drafts = []
        claimed: dict[int, str] = {}
        last_position = -1
        for order, rid in enumerate(self.rules.reading_order, start=1):
            rule = by_id[rid]
            if isinstance(rule, HtmlSectionRule):
                anchor, nodes = self.section_nodes(soup, rule)
                locator = HtmlLocator(
                    heading_id=rule.heading.id,
                    heading_text=rule.heading.text,
                    css_path=f"{rule.root} h{rule.heading.level}#{rule.heading.id}",
                )
            elif isinstance(rule, HtmlElementRule):
                anchor, nodes = self.element_nodes(soup, rule)
                locator = self.element_locator(anchor, rule)
            else:
                raise self.fail("wrong_rule_kind", f"{rid}: '{rule.kind}' is not an HTML rule")

            position = positions[id(anchor)]
            if position <= last_position:
                raise self.fail(
                    "reading_order", f"{rid}: reading_order does not follow document order"
                )
            last_position = position

            rendered = self.render(nodes, rid)
            for node_id in rendered.text_nodes:
                other = claimed.setdefault(node_id, rid)
                if other != rid:
                    raise self.fail(
                        "overlapping_rules", f"{rid} and {other} cover the same content"
                    )
            text, links = self.apply_removals(rule, rendered.text, rendered.links)
            self.check_expectations(rule, nodes, text)
            drafts.append((order, rule, locator, text, links))

        sections = [self.build(*draft, published=published) for draft in drafts]
        self.check_exclusions(sections)
        return tuple(sections)

    def element_locator(self, target: Tag, rule: HtmlElementRule) -> HtmlLocator:
        heading = target.find_previous(list(HEADING_TAGS))
        if heading is None:
            raise self.fail("no_heading", f"{rule.rule_id}: no heading precedes the element")
        return HtmlLocator(
            heading_id=heading.get("id") or None,  # type: ignore[arg-type]
            heading_text=_norm(heading.get_text()) or None,
            css_path=(
                f"{rule.root} {rule.container_selector} > {rule.element}:nth-of-type({rule.index})"
            ),
        )

    def build(
        self,
        order: int,
        rule: HtmlSectionRule | HtmlElementRule,
        locator: HtmlLocator,
        text: str,
        links: list[ProvenanceLink],
        *,
        published: str | None,
    ) -> ExtractedSection:
        rid = rule.rule_id
        hits = forbidden_hits(text) + forbidden_hits(rule.title)
        if hits:
            raise self.fail("forbidden_content", f"{rid}: forbidden content {sorted(set(hits))}")
        flags = ReviewFlags(review_note=rule.human_review, sensitive_terms=sensitive_terms(text))
        state = SectionState.QUARANTINED if flags.any else SectionState.EXTRACTED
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
                locator=locator,
                citation=Citation(
                    publisher=src.publisher,
                    title=src.name,
                    published_date=published,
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
                text_sha256=compute_text_fingerprint(text),
                state=state,
                flags=flags,
            )
        except ValidationError as exc:
            fields = sorted({".".join(map(str, e["loc"])) or "section" for e in exc.errors()})
            raise self.fail(
                "invalid_section", f"{rid}: section failed validation {fields}"
            ) from None

    def check_exclusions(self, sections: Iterable[ExtractedSection]) -> None:
        for section in sections:
            haystack = section.text.casefold()
            for i, excluded in enumerate(self.rules.excluded, start=1):
                if any(m.casefold() in haystack for m in excluded.marker_phrases):
                    raise self.fail(
                        "excluded_content",
                        f"{section.section_id}: contains a marker of excluded section #{i}",
                    )


def extract_html(
    *,
    source: SourceEntry,
    record: AcquisitionRecord,
    file_path: Path,
    loaded: LoadedRules,
) -> tuple[ExtractedSection, ...]:
    """Extract one cleared HTML source; all-or-nothing (raises ``ExtractionError``)."""
    extractor = _HtmlSourceExtractor(source, record, loaded)
    try:
        raw = file_path.read_bytes()
    except OSError:
        raise extractor.fail("file_unreadable", "acquired file cannot be read") from None
    try:
        sections = extractor.run(raw)
    except ExtractionError as exc:
        log.warning("html_extraction_failed", source_id=source.id, code=exc.code)
        raise
    log.info(
        "html_extraction_complete",
        source_id=source.id,
        source_sha256=record.sha256[:12],
        sections=len(sections),
        quarantined=sum(s.state is SectionState.QUARANTINED for s in sections),
        chars=sum(len(s.text) for s in sections),
    )
    return sections

"""ePub extraction engine tests on a synthetic, generated ePub (placeholder text only).

``make_epub`` writes a small ePub with the same structure as the approved
source: title page, nav and one chapter in the spine; an ``h3`` section with
four paragraphs, the third holding a link; sibling sections before and after.
No real source text, images or logos.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mitra.ingestion.acquisition import AcquisitionRecord
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import ExtractionRuleSet, LoadedRules
from mitra.ingestion.extractors import ExtractionError, extract_epub
from mitra.ingestion.registry import SourceEntry

SOURCE_ID = "synthetic-epub"
REVIEW_NOTE = "Synthetic ePub review note: two therapy paragraphs only."
RULES_FILE_SHA = "e" * 64
LINK = "https://partner.example/evidence/"
P3 = (
    'Alpha therapy, <a href="https://partner.example/evidence/">which was designed for '
    "placeholder readers</a>, teaches placeholder skills and reduces self-destructive "
    "placeholder habits."
)
P4 = "Beta therapy helps placeholder readers notice placeholder thoughts and patterns."

CONTAINER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/>'
    "</rootfiles></container>"
)


def opf(
    spine: str = '<itemref idref="title_page"/><itemref idref="nav" linear="no"/>'
    '<itemref idref="ch001"/>',
) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package version="2.0" xmlns="http://www.idpf.org/2007/opf" unique-identifier="id">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="id">urn:uuid:placeholder</dc:identifier>'
        "<dc:title>METADATA-MARKER Title</dc:title></metadata><manifest>"
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="title_page" href="title_page.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch001" href="ch001.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="img" href="cover.png" media-type="image/png"/>'
        f'</manifest><spine toc="ncx">{spine}</spine></package>'
    )


def chapter(
    *,
    heading: str = "Therapies",
    paragraphs: tuple[str, ...] | None = None,
    extra_after: str = "",
    duplicate_heading: bool = False,
) -> str:
    paras = (
        paragraphs
        if paragraphs is not None
        else (
            "OVERVIEW-MARKER first placeholder paragraph.",
            "LIST-MARKER second placeholder paragraph with <strong>******</strong>.",
            P3,
            P4,
        )
    )
    body = "".join(f"<p>{p}</p>" for p in paras)
    dup = "<div><h3>Therapies</h3><p>Another placeholder.</p></div>" if duplicate_heading else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head><body>'
        "<div><h1>Placeholder Book</h1>"
        "<div><h2>DEFINITION-MARKER What is it?</h2><p>Defining placeholder text.</p></div>"
        '<div><h2>Treatment</h2><div class="section level3">'
        f"<h3>{heading}</h3>{body}{extra_after}</div>"
        "<div><h3>MEDS-MARKER Medicines</h3><p>Placeholder medicine paragraph.</p>"
        '<img src="cover.png" alt="IMAGE-MARKER"/></div>'
        f"{dup}</div>"
        "<div><h2>HELP-MARKER Where to get help</h2><p>CRISIS-MARKER placeholder.</p></div>"
        "<div><h2>Reprints</h2><p>Placeholder Pub. No. XY 00-0000.</p></div>"
        "</div></body></html>"
    )


NAV = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body><nav><ol><li>'
    "NAV-MARKER Therapies</li></ol></nav></body></html>"
)
TITLE_PAGE = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>TITLEPAGE-MARKER</h1></body></html>'
)


def make_epub(
    *,
    ch: str | None = None,
    opf_xml: str | None = None,
    container: str = CONTAINER,
    mimetype_first: bool = True,
    extra: dict[str, bytes] | None = None,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        entries: list[tuple[str, bytes]] = [
            ("META-INF/container.xml", container.encode()),
            ("content.opf", (opf_xml or opf()).encode()),
            ("title_page.xhtml", TITLE_PAGE.encode()),
            ("nav.xhtml", NAV.encode()),
            ("ch001.xhtml", (ch or chapter()).encode()),
            ("cover.png", b"\x89PNG placeholder"),
            *(extra or {}).items(),
        ]
        if mimetype_first:
            z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in entries:
            z.writestr(name, data)
        if not mimetype_first:
            z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


# ---------------- rules ----------------


def para_rule(rule_id: str, index: int, **over: Any) -> dict[str, Any]:
    starts = {3: "Alpha therapy, which was designed", 4: "Beta therapy helps"}[index]
    rule: dict[str, Any] = {
        "kind": "epub_paragraph",
        "rule_id": rule_id,
        "title": f"{rule_id} title",
        "basis": "two therapy paragraphs only",
        "file": "ch001.xhtml",
        "heading": {"level": 3, "text": "Therapies"},
        "paragraph_index": index,
        "expected_paragraphs": 4,
        "expect": {"starts_with": starts},
    }
    rule.update(over)
    return rule


def ruleset(sha: str, rules: list[dict[str, Any]] | None = None, **over: Any) -> dict[str, Any]:
    rules = (
        rules
        if rules is not None
        else [
            para_rule("alpha", 3, expect_quarantined=True),
            para_rule("beta", 4),
        ]
    )
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_sha256": sha,
        "format": "epub",
        "rules_version": "1.0.0",
        "review_note_sha256": hashlib.sha256(REVIEW_NOTE.encode()).hexdigest(),
        "identifier": "Placeholder Pub. No. XY 00-0000",
        "rules": rules,
        "reading_order": [r["rule_id"] for r in rules],
        "excluded": [
            {
                "description": "everything else",
                "basis": "excluded",
                "marker_phrases": [
                    "OVERVIEW-MARKER",
                    "LIST-MARKER",
                    "******",
                    "DEFINITION-MARKER",
                    "MEDS-MARKER",
                    "HELP-MARKER",
                    "CRISIS-MARKER",
                    "IMAGE-MARKER",
                    "NAV-MARKER",
                    "TITLEPAGE-MARKER",
                    "METADATA-MARKER",
                    "Reprints",
                ],
            }
        ],
    }
    data.update(over)
    return data


def source(**over: Any) -> SourceEntry:
    data: dict[str, Any] = {
        "id": SOURCE_ID,
        "name": "Synthetic Placeholder Book",
        "publisher": "Placeholder Publisher",
        "source_url": "https://site.example/book.epub",
        "category": "DBT",
        "format": "epub",
        "licence": {
            "type": "public_domain_us_gov",
            "evidence_url": "https://site.example/policies",
            "redistribution": "allowed",
            "attribution_required": True,
            "attribution_text": "Source: Placeholder Publisher.",
            "commercial_use": "allowed",
        },
        "status": "approved",
        "verification": {"checked_at": "2026-11-25", "method": "read directly"},
    }
    data.update(over)
    return SourceEntry.model_validate(data)


def record(sha: str, **over: Any) -> AcquisitionRecord:
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_url": "https://site.example/book.epub",
        "final_url": "https://site.example/book.epub",
        "format": "epub",
        "licence_type": "public_domain_us_gov",
        "registry_version": 1,
        "sha256": sha,
        "size_bytes": 1,
        "content_type": "application/epub+zip",
        "stored_path": "data/raw/synthetic-epub/x.epub",
        "retrieved_at": "2026-11-25T10:00:00Z",
        "rights_scan": "scanned",
        "review_status": "cleared",
        "review_note": REVIEW_NOTE,
        "reviewed_at": "2026-11-25T11:00:00Z",
    }
    data.update(over)
    return AcquisitionRecord.model_validate(data)


class Case:
    def __init__(self, tmp_path: Path, data: bytes | None = None, **epub: Any) -> None:
        self.path = tmp_path / "book.epub"
        self.path.write_bytes(data if data is not None else make_epub(**epub))
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def run(
        self,
        rules: list[dict[str, Any]] | None = None,
        *,
        src: SourceEntry | None = None,
        rec: AcquisitionRecord | None = None,
        loaded_rules: LoadedRules | None = None,
        **ruleset_over: Any,
    ) -> tuple[ExtractedSection, ...]:
        if loaded_rules is None:
            rs = ExtractionRuleSet.model_validate(ruleset(self.sha, rules, **ruleset_over))
            loaded_rules = LoadedRules(
                rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint()
            )
        return extract_epub(
            source=src or source(),
            record=rec or record(self.sha),
            file_path=self.path,
            loaded=loaded_rules,
        )


def fails(case: Case, code: str, *args: Any, **kwargs: Any) -> ExtractionError:
    with pytest.raises(ExtractionError) as info:
        case.run(*args, **kwargs)
    assert info.value.code == code, str(info.value)
    return info.value


# ---------------- happy path ----------------


class TestSelection:
    def test_two_paragraphs_exact_text(self, tmp_path: Path) -> None:
        alpha, beta = Case(tmp_path).run()
        assert alpha.section_id == f"{SOURCE_ID}#alpha"
        assert alpha.text == (
            "Alpha therapy, which was designed for placeholder readers, teaches placeholder "
            "skills and reduces self-destructive placeholder habits."
        )
        assert beta.text == P4
        assert [alpha.order, beta.order] == [1, 2]

    def test_locators(self, tmp_path: Path) -> None:
        alpha, beta = Case(tmp_path).run()
        assert (alpha.locator.kind, alpha.locator.file, alpha.locator.heading_text) == (
            "epub",
            "ch001.xhtml",
            "Therapies",
        )
        assert [alpha.locator.paragraph_index, beta.locator.paragraph_index] == [3, 4]

    def test_link_wording_kept_destination_in_provenance(self, tmp_path: Path) -> None:
        alpha, beta = Case(tmp_path).run()
        assert "partner.example" not in alpha.text
        assert [(str(link.href), link.text, link.removed_sentence) for link in alpha.links] == [
            (LINK, "which was designed for placeholder readers", False)
        ]
        assert beta.links == ()

    def test_provenance_and_fingerprint(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        for section in case.run():
            assert section.source_sha256 == case.sha
            assert section.citation.identifier == "Placeholder Pub. No. XY 00-0000"
            assert section.citation.published_date is None
            assert str(section.citation.final_url) == "https://site.example/book.epub"
            assert section.rules.rules_sha256 == RULES_FILE_SHA
            assert section.rules.extractor_version == "1.0.0"
            assert section.structured is None
            assert section.text_sha256 == compute_text_fingerprint(section.text, None)

    def test_deterministic(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        assert case.run() == case.run()

    def test_single_rule(self, tmp_path: Path) -> None:
        (only,) = Case(tmp_path).run([para_rule("beta", 4)])
        assert only.locator.paragraph_index == 4


# ---------------- quarantine and scanners ----------------


class TestQuarantine:
    def test_sensitive_term_quarantines(self, tmp_path: Path) -> None:
        alpha, beta = Case(tmp_path).run()
        assert alpha.state is SectionState.QUARANTINED
        assert alpha.flags.sensitive_terms == ("self-destructive",)
        assert beta.state is SectionState.EXTRACTED

    def test_human_review_quarantines(self, tmp_path: Path) -> None:
        _, beta = Case(tmp_path).run(
            [para_rule("alpha", 3), para_rule("beta", 4, human_review=True)]
        )
        assert beta.state is SectionState.QUARANTINED
        assert beta.flags.review_note

    def test_expect_quarantined_without_flag_fails(self, tmp_path: Path) -> None:
        fails(
            Case(tmp_path),
            "expected_quarantine",
            [para_rule("alpha", 3), para_rule("beta", 4, expect_quarantined=True)],
        )

    def test_forbidden_content_fails_without_text_in_error(self, tmp_path: Path) -> None:
        p4 = "Beta therapy helps; call 988 for placeholder support."
        case = Case(tmp_path, ch=chapter(paragraphs=("o", "l", P3, p4)))
        err = fails(case, "forbidden_content")
        assert "988" not in str(err).replace("emergency_number", "")
        assert "placeholder support" not in str(err)

    def test_expect_quarantined_rejected_outside_epub(self) -> None:
        data = ruleset("a" * 64)
        data["format"] = "html"
        with pytest.raises(ValidationError):
            ExtractionRuleSet.model_validate(data)


# ---------------- structure, anchors, order ----------------


class TestFailClosed:
    def test_changed_heading(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, ch=chapter(heading="Therapy")), "heading_count")

    def test_duplicated_heading(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, ch=chapter(duplicate_heading=True)), "heading_count")

    def test_extra_paragraph(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, ch=chapter(extra_after="<p>Extra.</p>")), "paragraph_count")

    def test_missing_paragraph(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, ch=chapter(paragraphs=("o", P3, P4))), "paragraph_count")

    def test_reordered_paragraphs(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, ch=chapter(paragraphs=("o", "l", P4, P3))), "starts_with")

    def test_changed_anchor(self, tmp_path: Path) -> None:
        p4 = "Gamma therapy helps placeholder readers."
        fails(Case(tmp_path, ch=chapter(paragraphs=("o", "l", P3, p4))), "starts_with")

    def test_duplicated_anchor_elsewhere(self, tmp_path: Path) -> None:
        ch = chapter().replace("<p>Placeholder medicine paragraph.</p>", f"<p>{P4} Again.</p>")
        fails(Case(tmp_path, ch=ch), "anchor_not_unique")

    def test_ends_with(self, tmp_path: Path) -> None:
        rules = [para_rule("beta", 4, expect={"starts_with": "Beta", "ends_with": "nope."})]
        fails(Case(tmp_path), "ends_with", rules)

    def test_length_bounds(self, tmp_path: Path) -> None:
        rules = [para_rule("beta", 4, expect={"starts_with": "Beta", "max_chars": 20})]
        fails(Case(tmp_path), "length", rules)

    def test_reading_order_must_follow_book(self, tmp_path: Path) -> None:
        rules = [para_rule("alpha", 3, expect_quarantined=True), para_rule("beta", 4)]
        fails(Case(tmp_path), "reading_order", rules, reading_order=["beta", "alpha"])

    def test_conflicting_paragraph_counts(self, tmp_path: Path) -> None:
        rules = [
            para_rule("alpha", 3, expect_quarantined=True),
            para_rule("beta", 4, expected_paragraphs=5),
        ]
        fails(Case(tmp_path), "rule_conflict", rules)

    def test_file_not_in_spine(self, tmp_path: Path) -> None:
        spine = '<itemref idref="title_page"/><itemref idref="nav"/>'
        fails(Case(tmp_path, opf_xml=opf(spine)), "file_not_in_spine")

    def test_identifier_missing(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "identifier_missing", identifier="Pub. No. ZZ 99")

    def test_unsupported_expectations(self, tmp_path: Path) -> None:
        rules = [para_rule("beta", 4, expect={"starts_with": "Beta", "bullet_count": 1})]
        fails(Case(tmp_path), "unsupported_rule", rules)

    def test_relative_link_rejected(self, tmp_path: Path) -> None:
        p3 = P3.replace(LINK, "other.xhtml#x")
        case = Case(tmp_path, ch=chapter(paragraphs=("o", "l", p3, P4)))
        fails(case, "unsupported_link_scheme")


# ---------------- container safety ----------------


class TestContainer:
    def test_not_a_zip(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, data=b"not a zip"), "not_epub")

    def test_mimetype_not_first(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, mimetype_first=False), "epub_structure")

    def test_unsafe_path(self, tmp_path: Path) -> None:
        fails(Case(tmp_path, extra={"../escape.xhtml": b"x"}), "epub_structure")

    def test_doctype_in_opf(self, tmp_path: Path) -> None:
        bad = opf().replace("<package", '<!DOCTYPE p [<!ENTITY x "y">]><package', 1)
        fails(Case(tmp_path, opf_xml=bad), "epub_structure")

    def test_two_rootfiles(self, tmp_path: Path) -> None:
        two = CONTAINER.replace("</rootfiles>", '<rootfile full-path="b.opf"/></rootfiles>')
        fails(Case(tmp_path, container=two), "epub_structure")

    def test_missing_opf(self, tmp_path: Path) -> None:
        moved = CONTAINER.replace("content.opf", "missing.opf")
        fails(Case(tmp_path, container=moved), "epub_structure")


# ---------------- bindings ----------------


class TestBindings:
    def test_tampered_file(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        rs = ExtractionRuleSet.model_validate(ruleset(case.sha))
        loaded = LoadedRules(rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint())
        case.path.write_bytes(make_epub(ch=chapter(paragraphs=("o", "l", P3, P4 + " x"))))
        fails(case, "source_hash_mismatch", loaded_rules=loaded, rec=record(case.sha))

    def test_registry_hash(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_hash_mismatch", src=source(sha256="b" * 64))

    def test_rules_hash(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_hash_mismatch", source_sha256="c" * 64)

    def test_review_note_hash(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        fails(case, "review_note_hash_mismatch", rec=record(case.sha, review_note="Other note."))

    def test_rules_fingerprint(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        rs = ExtractionRuleSet.model_validate(ruleset(case.sha))
        loaded = LoadedRules(rules=rs, file_sha256=RULES_FILE_SHA, fingerprint="d" * 64)
        fails(case, "rules_tampered", loaded_rules=loaded)

    def test_not_cleared(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        rec = record(case.sha, review_status="pending", review_note=None, reviewed_at=None)
        fails(case, "review_not_cleared", rec=rec)

    def test_not_approved(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_not_approved", src=source(status="needs_verification"))

    def test_wrong_format(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "wrong_format", src=source(format="html"))


# ---------------- exclusions, logs, no output on failure ----------------


class TestExclusionsAndLogs:
    def test_excluded_content_never_emitted(self, tmp_path: Path) -> None:
        markers = ruleset("a" * 64)["excluded"][0]["marker_phrases"]
        for section in Case(tmp_path).run():
            for marker in markers:
                assert marker.casefold() not in section.text.casefold()

    def test_excluded_marker_in_selection_fails(self, tmp_path: Path) -> None:
        p4 = "Beta therapy helps HELP-MARKER readers."
        fails(Case(tmp_path, ch=chapter(paragraphs=("o", "l", P3, p4))), "excluded_content")

    def test_failure_yields_no_sections_and_no_text_in_logs(self, tmp_path: Path) -> None:
        case = Case(tmp_path, ch=chapter(extra_after="<p>Extra.</p>"))
        with capture_logs() as logs, pytest.raises(ExtractionError):
            case.run()
        assert [e["event"] for e in logs] == ["epub_extraction_failed"]
        assert "placeholder" not in repr(logs).casefold()

    def test_success_logs_metadata_only(self, tmp_path: Path) -> None:
        with capture_logs() as logs:
            Case(tmp_path).run()
        (event,) = logs
        assert event["event"] == "epub_extraction_complete"
        assert (event["sections"], event["quarantined"]) == (2, 1)
        assert "placeholder" not in repr(logs).casefold()

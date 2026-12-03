"""PDF extraction engine tests on a synthetic, generated PDF (placeholder text only).

The PDF is written by ``make_pdf`` below: standard Helvetica, WinAnsi encoding,
text placed at the same kind of coordinates as the approved fact sheet (two
text blocks, an excluded heading, a title, three columns on page 1 and a tip
list on page 2). No real source text, images or logos.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mitra.ingestion.acquisition import AcquisitionRecord
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.extraction_rules import ExtractionRuleSet, LoadedRules
from mitra.ingestion.extractors import ExtractionError, extract_pdf
from mitra.ingestion.registry import SourceEntry

SOURCE_ID = "synthetic-pdf"
REVIEW_NOTE = "Synthetic PDF review note: definitions, comparison and tips only."
RULES_FILE_SHA = "e" * 64
URL_SENTENCE = "Details are available at www.placeholder.gov/details."
BULLET = "•"

Line = tuple[float, float, str]  # (x, top, text)


# ---------------- tiny PDF writer ----------------


def make_pdf(pages: list[list[Line]], size: float = 10) -> bytes:
    """Minimal valid PDF with Helvetica text at (x, top) in top-left coordinates."""
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    for lines in pages:
        ops = []
        for x, top, text in lines:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            baseline = 792 - top - size * 0.8
            ops.append(f"BT /F1 {size} Tf {x} {baseline:.2f} Td ({escaped}) Tj ET")
        stream = "\n".join(ops).encode("cp1252")
        content_id = len(objects) + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def page1(**replace: str) -> list[Line]:
    lines: list[Line] = [
        (30, 40, "TITLE-MARKER Placeholder Fact Sheet"),
        # A1
        (30, 110, "Placeholder heading?"),
        (30, 125, "Alpha definition sentence one."),
        (30, 140, "Alpha definition with a hyphen-"),
        (30, 155, "ated word."),
        # A2
        (320, 110, "Beta continues the definition."),
        (320, 125, "Beta closes it. Details are"),
        (320, 140, "available at www.placeholder.gov/details."),
        # excluded seek-help heading
        (320, 220, "SEEK-HELP-MARKER when to get help"),
        # B0 title
        (30, 265, "Compare Title"),
        # B1 Stress
        (30, 305, "Stress"),
        (30, 320, f"{BULLET} S1 stress item one"),
        (36, 335, "continued on a line"),
        (30, 350, f"{BULLET} S2 stress item two"),
        (30, 365, f"{BULLET} S3 stress item three"),
        # B2 Both
        (246, 305, "Both Stress"),
        (246, 320, "and Anxiety"),
        (246, 335, "Shared lead sentence:"),
        *[(246, 350 + 12 * i, f"{BULLET} B{i + 1} both item") for i in range(6)],
        # B3 Anxiety
        (462, 305, "Anxiety"),
        (462, 320, f"{BULLET} A1 anxiety item one"),
        (462, 335, f"{BULLET} A2 anxiety item two"),
        (462, 350, f"{BULLET} A3 anxiety item three"),
    ]
    return [(x, top, replace.get(text, text)) for x, top, text in lines]


def page2(**replace: str) -> list[Line]:
    lines: list[Line] = [
        (30, 100, "Coping Placeholder"),
        (30, 115, "Heading"),
        (30, 130, "Lead sentence for the tips:"),
        *[(30, 145 + 15 * i, f"{BULLET} Tip {i + 1} placeholder.") for i in range(7)],
        (30, 450, "RISK-CRITERIA-MARKER placeholder"),
        (30, 500, "CRISIS-BOX-MARKER placeholder"),
    ]
    return [(x, top, replace.get(text, text)) for x, top, text in lines]


# ---------------- rules ----------------


def bbox(x0: float, top: float, x1: float, bottom: float) -> dict[str, float]:
    return {"x0": x0, "top": top, "x1": x1, "bottom": bottom}


def definitions_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "pdf_region",
        "rule_id": "definitions",
        "title": "Placeholder heading?",
        "basis": "definitions",
        "page": 1,
        "regions": [
            {"region_id": "a1", "bbox": bbox(20, 100, 300, 180), "anchor": "Placeholder heading?"},
            {"region_id": "a2", "bbox": bbox(310, 100, 592, 160), "anchor": "Beta continues"},
        ],
        "remove_sentences": [
            {
                "exact_text": URL_SENTENCE,
                "must_contain": "www.placeholder.gov/details",
                "region_id": "a2",
                "basis": "C1-style printed URL",
            }
        ],
        "expect": {"starts_with": "Alpha definition sentence one.", "ends_with": "Beta closes it."},
    }
    rule.update(over)
    return rule


def column(rid: str, box: dict[str, float], anchor: str, n: int, key: str) -> dict[str, Any]:
    return {
        "region_id": rid,
        "bbox": box,
        "anchor": anchor,
        "bullet_count": n,
        "column_key": key,
        "column_label": anchor,
    }


def comparison_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "pdf_region",
        "rule_id": "comparison",
        "title": "Compare Title",
        "basis": "comparison",
        "page": 1,
        "output": "columns",
        "title_region": "b0",
        "regions": [
            {
                "region_id": "b0",
                "bbox": bbox(20, 255, 180, 285),
                "anchor": "Compare Title",
                "anchor_position": "equals",
            },
            column("b1", bbox(20, 295, 205, 430), "Stress", 3, "stress"),
            column("b2", bbox(236, 295, 380, 430), "Both Stress and Anxiety", 6, "both"),
            column("b3", bbox(452, 295, 594, 430), "Anxiety", 3, "anxiety"),
        ],
        "expect": {"starts_with": "Stress:\n- S1", "bullet_count": 12},
    }
    rule.update(over)
    return rule


def tips_rule(**over: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "kind": "pdf_region",
        "rule_id": "tips",
        "title": "Coping Placeholder Heading",
        "basis": "tips",
        "page": 2,
        "regions": [
            {
                "region_id": "c",
                "bbox": bbox(20, 90, 296, 280),
                "anchor": "Coping Placeholder Heading",
                "bullet_count": 7,
            }
        ],
        "expect": {
            "starts_with": "Lead sentence for the tips:",
            "ends_with": "Tip 7 placeholder.",
            "bullet_count": 7,
        },
    }
    rule.update(over)
    return rule


def ruleset(
    source_sha: str, rules: list[dict[str, Any]] | None = None, **over: Any
) -> dict[str, Any]:
    rules = rules if rules is not None else [definitions_rule(), comparison_rule(), tips_rule()]
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_sha256": source_sha,
        "format": "pdf",
        "rules_version": "1.0.0",
        "review_note_sha256": hashlib.sha256(REVIEW_NOTE.encode()).hexdigest(),
        "rules": rules,
        "reading_order": [r["rule_id"] for r in rules],
        "excluded": [
            {
                "description": "seek-help heading",
                "basis": "excluded",
                "marker_phrases": ["SEEK-HELP-MARKER"],
                "page": 1,
                "bbox": bbox(310, 210, 592, 240),
            },
            {
                "description": "page 2 risk and crisis content, title",
                "basis": "excluded",
                "marker_phrases": ["RISK-CRITERIA", "CRISIS-BOX", "TITLE-MARKER"],
            },
        ],
    }
    data.update(over)
    return data


def source(**over: Any) -> SourceEntry:
    data: dict[str, Any] = {
        "id": SOURCE_ID,
        "name": "Synthetic Placeholder Fact Sheet",
        "publisher": "Placeholder Publisher",
        "source_url": "https://site.example/sheet.pdf",
        "category": "stress_coping",
        "format": "pdf",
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


def record(file_sha: str, **over: Any) -> AcquisitionRecord:
    data: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "source_url": "https://site.example/sheet.pdf",
        "final_url": "https://site.example/sheet.pdf",
        "format": "pdf",
        "licence_type": "public_domain_us_gov",
        "registry_version": 1,
        "sha256": file_sha,
        "size_bytes": 1,
        "content_type": "application/pdf",
        "stored_path": "data/raw/synthetic-pdf/x.pdf",
        "retrieved_at": "2026-11-25T10:00:00Z",
        "rights_scan": "not_scanned_pdf",
        "review_status": "cleared",
        "review_note": REVIEW_NOTE,
        "reviewed_at": "2026-11-25T11:00:00Z",
    }
    data.update(over)
    return AcquisitionRecord.model_validate(data)


class Case:
    def __init__(
        self,
        tmp_path: Path,
        p1: list[Line] | None = None,
        p2: list[Line] | None = None,
    ) -> None:
        self.path = tmp_path / "sheet.pdf"
        self.path.write_bytes(make_pdf([p1 if p1 is not None else page1(), p2 or page2()]))
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def run(
        self,
        rules: list[dict[str, Any]] | None = None,
        *,
        src: SourceEntry | None = None,
        rec: AcquisitionRecord | None = None,
        rules_data: dict[str, Any] | None = None,
        loaded_rules: LoadedRules | None = None,
        **ruleset_over: Any,
    ) -> tuple[ExtractedSection, ...]:
        if loaded_rules is None:
            rs = ExtractionRuleSet.model_validate(
                rules_data or ruleset(self.sha, rules, **ruleset_over)
            )
            loaded_rules = LoadedRules(
                rules=rs, file_sha256=RULES_FILE_SHA, fingerprint=rs.fingerprint()
            )
        return extract_pdf(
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


DEFINITIONS_TEXT = (
    "Alpha definition sentence one. Alpha definition with a hyphen-ated word.\n"
    "Beta continues the definition. Beta closes it."
)
TIPS_TEXT = "Lead sentence for the tips:\n" + "\n".join(
    f"- Tip {i} placeholder." for i in range(1, 8)
)


# ---------------- coordinate extraction and order ----------------


class TestExtraction:
    def test_sections_text_order_and_locators(self, tmp_path: Path) -> None:
        definitions, comparison, tips = Case(tmp_path).run()
        assert [s.section_id for s in (definitions, comparison, tips)] == [
            f"{SOURCE_ID}#definitions",
            f"{SOURCE_ID}#comparison",
            f"{SOURCE_ID}#tips",
        ]
        assert [s.order for s in (definitions, comparison, tips)] == [1, 2, 3]
        assert definitions.text == DEFINITIONS_TEXT
        assert tips.text == TIPS_TEXT
        assert definitions.locator.kind == "pdf"
        assert definitions.locator.page == 1
        assert definitions.locator.region_ids == ("a1", "a2")
        assert definitions.locator.bboxes[1].x0 == 310
        assert tips.locator.page == 2
        assert comparison.locator.region_ids == ("b0", "b1", "b2", "b3")

    def test_titles_and_states(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run()
        assert [s.title for s in sections] == [
            "Placeholder heading?",
            "Compare Title",
            "Coping Placeholder Heading",
        ]
        assert all(s.state is SectionState.EXTRACTED for s in sections)

    def test_review_note_flag_quarantines(self, tmp_path: Path) -> None:
        (tips,) = Case(tmp_path).run([tips_rule(human_review=True)])
        assert tips.state is SectionState.QUARANTINED
        assert tips.flags.review_note is True

    def test_reading_order_must_follow_pages(self, tmp_path: Path) -> None:
        fails(
            Case(tmp_path),
            "reading_order",
            reading_order=["tips", "definitions", "comparison"],
        )

    def test_provenance_and_fingerprints(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        first = case.run()
        second = case.run()
        for a, b in zip(first, second, strict=True):
            assert a.model_dump(mode="json") == b.model_dump(mode="json")
            assert a.text_sha256 == compute_text_fingerprint(a.text, a.structured)
            assert a.source_sha256 == case.sha
            assert a.rules.rules_sha256 == RULES_FILE_SHA
            assert a.citation.attribution == "Source: Placeholder Publisher."
        assert first[1].structured is not None
        assert first[1].text_sha256 != compute_text_fingerprint(first[1].text)

    def test_structured_content_round_trip(self, tmp_path: Path) -> None:
        _, comparison, _ = Case(tmp_path).run()
        restored = ExtractedSection.model_validate_json(comparison.model_dump_json())
        assert restored == comparison


class TestColumns:
    def test_column_assignment_and_labels(self, tmp_path: Path) -> None:
        _, comparison, _ = Case(tmp_path).run()
        assert comparison.structured is not None
        cols = {c.key: c for c in comparison.structured.columns}
        assert [c.key for c in comparison.structured.columns] == ["stress", "both", "anxiety"]
        assert cols["stress"].items == (
            "S1 stress item one continued on a line",
            "S2 stress item two",
            "S3 stress item three",
        )
        assert cols["both"].label == "Both Stress and Anxiety"
        assert cols["both"].lead == "Shared lead sentence:"
        assert cols["both"].items == tuple(f"B{i} both item" for i in range(1, 7))
        assert cols["anxiety"].items == (
            "A1 anxiety item one",
            "A2 anxiety item two",
            "A3 anxiety item three",
        )
        for col in cols.values():
            tag = col.key[0].upper()
            assert all(item.startswith(tag) for item in col.items), col.key

    def test_labels_in_normalised_text(self, tmp_path: Path) -> None:
        _, comparison, _ = Case(tmp_path).run()
        lines = comparison.text.split("\n")
        assert lines[0] == "Stress:"
        assert lines.index("Both Stress and Anxiety:") < lines.index("Anxiety:")
        assert "Shared lead sentence:" in lines
        assert "Compare Title" not in comparison.text  # the title is the section title

    def test_changed_title_region(self, tmp_path: Path) -> None:
        case = Case(tmp_path, page1(**{"Compare Title": "Compare Title Two"}))
        fails(case, "anchor_missing", [comparison_rule()])

    def test_wrong_column_count(self, tmp_path: Path) -> None:
        # S3 loses its bullet and becomes a continuation of S2: 2 bullets instead of 3.
        p1 = [(x, t, s.replace(f"{BULLET} S3", "S3")) for x, t, s in page1()]
        fails(Case(tmp_path, p1), "bullet_count", [comparison_rule()])


class TestBulletsAndTips:
    def test_seven_tips_in_order(self, tmp_path: Path) -> None:
        *_, tips = Case(tmp_path).run()
        items = [line for line in tips.text.split("\n") if line.startswith("- ")]
        assert items == [f"- Tip {i} placeholder." for i in range(1, 8)]

    def test_eighth_tip_fails(self, tmp_path: Path) -> None:
        p2 = [*page2(), (30, 250, f"{BULLET} Tip 8 placeholder.")]
        fails(Case(tmp_path, p2=p2), "bullet_count", [tips_rule()])

    def test_missing_tip_fails(self, tmp_path: Path) -> None:
        p2 = [line for line in page2() if "Tip 4" not in line[2]]
        fails(Case(tmp_path, p2=p2), "bullet_count", [tips_rule()])


# ---------------- URL sentence (C1) ----------------


class TestUrlSentence:
    def test_removed_exactly_and_kept_in_provenance(self, tmp_path: Path) -> None:
        (definitions,) = Case(tmp_path).run([definitions_rule()])
        assert "placeholder.gov" not in definitions.text
        assert "Details are" not in definitions.text
        assert definitions.text.endswith("Beta closes it.")
        assert [
            (link.text, str(link.href), link.removed_sentence) for link in definitions.links
        ] == [(URL_SENTENCE, "https://www.placeholder.gov/details", True)]

    def test_missing_sentence_fails(self, tmp_path: Path) -> None:
        p1 = [line for line in page1() if "placeholder.gov" not in line[2]]
        p1 = [(x, t, "Beta closes it." if s.startswith("Beta closes") else s) for x, t, s in p1]
        fails(Case(tmp_path, p1), "sentence_removal_count", [definitions_rule()])

    def test_reworded_sentence_fails(self, tmp_path: Path) -> None:
        p1 = page1(
            **{"available at www.placeholder.gov/details.": "found at www.placeholder.gov/details."}
        )
        fails(Case(tmp_path, p1), "sentence_removal_count", [definitions_rule()])

    def test_duplicated_sentence_fails(self, tmp_path: Path) -> None:
        # The same sentence also printed inside region A1: two matches in total.
        p1 = [*page1(), (22, 166, URL_SENTENCE)]
        fails(Case(tmp_path, p1), "sentence_removal_count", [definitions_rule()])

    def test_sentence_in_wrong_region_fails(self, tmp_path: Path) -> None:
        removal = {**definitions_rule()["remove_sentences"][0], "region_id": "a1"}
        fails(
            Case(tmp_path), "sentence_removal_count", [definitions_rule(remove_sentences=[removal])]
        )

    def test_pdf_removal_requires_region(self) -> None:
        removal = {
            k: v for k, v in definitions_rule()["remove_sentences"][0].items() if k != "region_id"
        }
        with pytest.raises(ValidationError, match="must name one of the rule's regions"):
            ExtractionRuleSet.model_validate(
                ruleset("0" * 64, [definitions_rule(remove_sentences=[removal])])
            )


# ---------------- region geometry ----------------


class TestRegionGeometry:
    def test_overlapping_regions_rejected_by_schema(self) -> None:
        overlapping = comparison_rule()
        overlapping["regions"][2]["bbox"] = bbox(190, 295, 380, 430)
        with pytest.raises(ValidationError, match="overlap"):
            ExtractionRuleSet.model_validate(ruleset("0" * 64, [overlapping]))

    def test_zero_area_region_rejected_by_schema(self) -> None:
        flat = tips_rule()
        flat["regions"][0]["bbox"] = bbox(20, 90, 296, 90)
        with pytest.raises(ValidationError, match="positive width and height"):
            ExtractionRuleSet.model_validate(ruleset("0" * 64, [flat]))

    def test_region_overlapping_excluded_region_rejected(self) -> None:
        bad = definitions_rule()
        bad["regions"][1]["bbox"] = bbox(310, 100, 592, 230)
        with pytest.raises(ValidationError, match="excluded region"):
            ExtractionRuleSet.model_validate(ruleset("0" * 64, [bad]))

    def test_text_crossing_column_boundary(self, tmp_path: Path) -> None:
        p1 = [*page1(), (150, 400, "STRADDLING placeholder text crossing the column edge")]
        fails(Case(tmp_path, p1), "straddling_chars", [comparison_rule()])

    def test_region_outside_page(self, tmp_path: Path) -> None:
        wide = tips_rule()
        wide["regions"][0]["bbox"] = bbox(20, 90, 700, 260)
        fails(Case(tmp_path), "region_outside_page", [wide])

    def test_missing_page(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "page_missing", [tips_rule(page=3)])


# ---------------- anchors ----------------


class TestAnchors:
    def test_changed_anchor(self, tmp_path: Path) -> None:
        p1 = page1(**{"Beta continues the definition.": "Gamma continues the definition."})
        fails(Case(tmp_path, p1), "anchor_missing", [definitions_rule()])

    def test_missing_region_text(self, tmp_path: Path) -> None:
        p2 = [line for line in page2() if line[1] >= 300]
        fails(Case(tmp_path, p2=p2), "empty_region", [tips_rule()])

    def test_duplicated_anchor(self, tmp_path: Path) -> None:
        p1 = page1(**{f"{BULLET} S2 stress item two": f"{BULLET} S2 Stress item two"})
        fails(Case(tmp_path, p1), "anchor_count", [comparison_rule()])

    def test_changed_excluded_region(self, tmp_path: Path) -> None:
        p1 = page1(**{"SEEK-HELP-MARKER when to get help": "Something else entirely"})
        fails(Case(tmp_path, p1), "excluded_region_changed")

    def test_identifier_must_be_in_document(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "identifier_missing", identifier="Publication No. 99-XX-0000")

    def test_identifier_in_citation(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run(identifier="TITLE-MARKER Placeholder Fact Sheet")
        assert sections[0].citation.identifier == "TITLE-MARKER Placeholder Fact Sheet"


# ---------------- hashes ----------------


class TestHashes:
    def test_changed_file(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        good = case.sha
        case.path.write_bytes(case.path.read_bytes().replace(b"Tip 1", b"Tip I", 1))
        fails(case, "source_hash_mismatch", rec=record(good), rules_data=ruleset(good))

    def test_stale_rules_hash(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_hash_mismatch", rules_data=ruleset("0" * 64))

    def test_registry_hash(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "source_hash_mismatch", src=source(sha256="1" * 64))

    def test_review_note_hash(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        fails(
            case,
            "review_note_hash_mismatch",
            rec=record(case.sha, review_note="Another note, other rules."),
        )

    def test_tampered_rules(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        rs = ExtractionRuleSet.model_validate(ruleset(case.sha))
        lr = LoadedRules(rules=rs, file_sha256=RULES_FILE_SHA, fingerprint="2" * 64)
        fails(case, "rules_tampered", loaded_rules=lr)

    def test_not_a_pdf(self, tmp_path: Path) -> None:
        case = Case(tmp_path)
        case.path.write_bytes(b"not a pdf at all")
        case.sha = hashlib.sha256(case.path.read_bytes()).hexdigest()
        fails(case, "unreadable_pdf")

    def test_html_source_refused(self, tmp_path: Path) -> None:
        fails(Case(tmp_path), "wrong_format", src=source(format="html"))


# ---------------- exclusions, scanners, no fallback ----------------


class TestExclusionsAndScanners:
    def test_excluded_content_absent(self, tmp_path: Path) -> None:
        joined = "\n".join(s.text for s in Case(tmp_path).run())
        for marker in ("TITLE-MARKER", "SEEK-HELP", "RISK-CRITERIA", "CRISIS-BOX", "Compare Title"):
            assert marker not in joined

    def test_excluded_marker_inside_region_fails(self, tmp_path: Path) -> None:
        p2 = page2(**{"Lead sentence for the tips:": "Lead sentence RISK-CRITERIA:"})
        fails(
            Case(tmp_path, p2=p2), "excluded_content", [tips_rule(expect={"starts_with": "Lead"})]
        )

    def test_crisis_contact_fails(self, tmp_path: Path) -> None:
        p2 = page2(**{f"{BULLET} Tip 3 placeholder.": f"{BULLET} Tip 3: call or text 988."})
        err = fails(Case(tmp_path, p2=p2), "forbidden_content", [tips_rule()])
        assert "988" not in str(err)

    def test_sensitive_terms_quarantine(self, tmp_path: Path) -> None:
        p2 = page2(**{f"{BULLET} Tip 3 placeholder.": f"{BULLET} Tip 3 about self-harm."})
        (tips,) = Case(tmp_path, p2=p2).run([tips_rule()])
        assert tips.state is SectionState.QUARANTINED
        assert tips.flags.sensitive_terms == ("self-harm",)


class TestNoFallback:
    @pytest.mark.parametrize(
        "replace",
        [
            {"Placeholder heading?": "Other heading?"},
            {"Compare Title": "Other Title"},
            {"Stress": "Strain"},
        ],
    )
    def test_any_broken_anchor_yields_nothing(
        self, tmp_path: Path, replace: dict[str, str]
    ) -> None:
        with pytest.raises(ExtractionError):
            Case(tmp_path, page1(**replace)).run()

    def test_output_never_exceeds_regions(self, tmp_path: Path) -> None:
        sections = Case(tmp_path).run()
        joined = "\n".join(s.text for s in sections)
        assert "SEEK-HELP" not in joined
        assert len(sections) == 3

    def test_no_text_in_logs_or_errors(self, tmp_path: Path) -> None:
        with capture_logs() as logs:
            Case(tmp_path).run()
            with pytest.raises(ExtractionError) as info:
                Case(tmp_path, page1(**{"Compare Title": "Other Title"})).run()
        dumped = json.dumps(logs) + str(info.value)
        for fragment in ("placeholder", "Alpha", "Tip 1", "Other Title"):
            assert fragment not in dumped

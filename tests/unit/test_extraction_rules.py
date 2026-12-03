"""Extraction-rule schemas: valid rule sets load; empty, ambiguous or inconsistent ones don't."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mitra.ingestion.extraction_rules import ExtractionRuleSet, load_rules

SHA = "a" * 64
NOTE_SHA = "b" * 64


def expect(**kw: Any) -> dict[str, Any]:
    return {"starts_with": "Placeholder", **kw}


def html_section(rule_id: str = "overview", hid: str = "part_1", **kw: Any) -> dict[str, Any]:
    return {
        "kind": "html_section",
        "rule_id": rule_id,
        "title": "Overview",
        "basis": "Use Overview",
        "root": "main",
        "heading": {"level": 2, "id": hid, "text": "Overview"},
        "expect": expect(),
        **kw,
    }


def html_element(rule_id: str = "point-8", index: int = 8, **kw: Any) -> dict[str, Any]:
    return {
        "kind": "html_element",
        "rule_id": rule_id,
        "title": "Point 8",
        "basis": "point 8",
        "root": "main",
        "container_selector": "ol.tipsol",
        "element": "li",
        "index": index,
        "expected_siblings": 8,
        "human_review": True,
        "expect": expect(),
        **kw,
    }


def epub_para(rule_id: str = "dbt", index: int = 3, **kw: Any) -> dict[str, Any]:
    return {
        "kind": "epub_paragraph",
        "rule_id": rule_id,
        "title": "DBT",
        "basis": "DBT paragraph",
        "file": "ch001.xhtml",
        "heading": {"level": 3, "text": "Psychotherapy"},
        "paragraph_index": index,
        "expected_paragraphs": 4,
        "expect": expect(),
        **kw,
    }


def region(rid: str, x0: float, top: float, x1: float, bottom: float, **kw: Any) -> dict[str, Any]:
    return {
        "region_id": rid,
        "bbox": {"x0": x0, "top": top, "x1": x1, "bottom": bottom},
        "anchor": "Placeholder",
        **kw,
    }


def pdf_columns(rule_id: str = "comparison", **kw: Any) -> dict[str, Any]:
    return {
        "kind": "pdf_region",
        "rule_id": rule_id,
        "title": "Comparison",
        "basis": "comparison",
        "page": 1,
        "output": "columns",
        "title_region": "b0",
        "regions": [
            region("b0", 20, 484, 180, 512, anchor_position="equals"),
            region(
                "b1", 20, 538, 205, 740, bullet_count=3, column_key="stress", column_label="Stress"
            ),
            region(
                "b2", 236, 525, 380, 730, bullet_count=6, column_key="both", column_label="Both"
            ),
            region(
                "b3",
                452,
                538,
                594,
                740,
                bullet_count=3,
                column_key="anxiety",
                column_label="Anxiety",
            ),
        ],
        "expect": expect(),
        **kw,
    }


def ruleset(fmt: str, rules: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return {
        "source_id": "example-source",
        "source_sha256": SHA,
        "format": fmt,
        "rules_version": "1.0.0",
        "review_note_sha256": NOTE_SHA,
        "rules": rules,
        "reading_order": [r["rule_id"] for r in rules],
        **kw,
    }


def load(data: dict[str, Any]) -> ExtractionRuleSet:
    return ExtractionRuleSet.model_validate(data)


# ---------------- valid rule sets ----------------


class TestValid:
    def test_html_rules(self) -> None:
        rs = load(ruleset("html", [html_section(), html_section("tips", "part_2"), html_element()]))
        assert len(rs.rules) == 3
        assert rs.rules[2].human_review

    def test_epub_two_paragraphs(self) -> None:
        rs = load(ruleset("epub", [epub_para("dbt", 3), epub_para("cbt", 4)]))
        assert [r.rule_id for r in rs.rules] == ["dbt", "cbt"]

    def test_pdf_columns_and_text(self) -> None:
        text_rule = {
            "kind": "pdf_region",
            "rule_id": "coping",
            "title": "Coping",
            "basis": "coping",
            "page": 2,
            "regions": [region("c", 20, 168, 296, 522, bullet_count=7)],
            "expect": expect(),
        }
        rs = load(ruleset("pdf", [pdf_columns(), text_rule]))
        assert rs.rules[0].output == "columns"  # type: ignore[union-attr]

    def test_sentence_removal(self) -> None:
        removal = {
            "exact_text": "More information is available at www.example.gov/x.",
            "must_contain": "www.example.gov/x",
            "basis": "C1",
        }
        rs = load(ruleset("html", [html_section(remove_sentences=[removal])]))
        assert rs.rules[0].remove_sentences[0].expected_matches == 1

    def test_excluded_sections(self) -> None:
        excluded = [
            {
                "description": "hotlines",
                "basis": "exclude hotline section",
                "marker_phrases": ["Health hotlines"],
            }
        ]
        assert load(ruleset("html", [html_section()], excluded=excluded)).excluded


# ---------------- invalid rule sets ----------------


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (ruleset("html", []), "at least 1"),
        (ruleset("html", [html_section()], source_id="Bad_ID"), "source_id"),
        (ruleset("html", [html_section()], source_sha256="abc"), "source_sha256"),
        (ruleset("html", [html_section()], rules_version="v1"), "rules_version"),
        (ruleset("html", [html_section()], schema_version=2), "schema_version"),
        (ruleset("html", [html_section()], unexpected=1), "unexpected"),
        (ruleset("app", [html_section()]), "apps are not extractable"),
        (ruleset("pdf", [html_section()]), "not valid for format"),
        (ruleset("epub", [html_element()]), "not valid for format"),
        (ruleset("html", [html_section(), html_section()]), "duplicate rule_id"),
        (
            ruleset("html", [html_section("a", "part_1"), html_section("b", "part_1")]),
            "same heading anchor",
        ),
        (ruleset("html", [html_element("p8a"), html_element("p8b")]), "same element"),
        (ruleset("epub", [epub_para("a", 3), epub_para("b", 3)]), "same paragraph"),
        (ruleset("html", [html_section()], reading_order=[]), "at least 1"),
        (
            ruleset("html", [html_section()], reading_order=["overview", "overview"]),
            "reading_order",
        ),
        (ruleset("html", [html_section()], reading_order=["other"]), "reading_order"),
    ],
)
def test_invalid_rulesets(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        load(data)


@pytest.mark.parametrize(
    ("rule", "match"),
    [
        (html_section(heading={"level": 2, "text": "Overview"}), "requires a heading id"),
        (html_section(heading={"level": 2, "id": "part_1", "text": ""}), "text"),
        (html_section(heading={"level": 7, "id": "part_1", "text": "X"}), "level"),
        (html_section(expect={"starts_with": ""}), "starts_with"),
        (html_section(expect={}), "starts_with"),
        (html_section(expect=expect(min_chars=50, max_chars=10)), "max_chars"),
        (html_section(expect=expect(element_counts={"LI": 8})), "element_counts"),
        (html_section(expect=expect(element_counts={"li": -1})), "element_counts"),
        (html_section(basis=""), "basis"),
        (html_section(rule_id="Bad Id"), "rule_id"),
        (html_section(remove_sentences=[{"exact_text": "", "basis": "x"}]), "exact_text"),
        (
            html_section(
                remove_sentences=[
                    {"exact_text": "A sentence.", "must_contain": "url", "basis": "x"}
                ]
            ),
            "must_contain",
        ),
        (
            html_section(
                remove_sentences=[{"exact_text": "A.", "expected_matches": 2, "basis": "x"}]
            ),
            "expected_matches",
        ),
        (
            html_section(remove_sentences=[{"exact_text": "A.", "basis": "x"}] * 2),
            "duplicate sentence",
        ),
        (
            html_section(remove_sentences=[{"exact_text": "Placeholder", "basis": "x"}]),
            "overlaps starts_with",
        ),
        (html_element(index=9), "expected_siblings"),
        (html_element(index=0), "index"),
        (html_element(container_selector=""), "container_selector"),
        (epub_para(index=5), "paragraph_index"),
        (epub_para(file="ch001.txt"), "file"),
    ],
)
def test_invalid_rules(rule: dict[str, Any], match: str) -> None:
    fmt = {"html_section": "html", "html_element": "html", "epub_paragraph": "epub"}[rule["kind"]]
    with pytest.raises(ValidationError, match=match):
        load(ruleset(fmt, [rule]))


class TestPdfAmbiguity:
    def test_overlapping_regions_in_rule(self) -> None:
        bad = pdf_columns()
        bad["regions"][2]["bbox"]["x0"] = 150  # b2 now overlaps b1
        with pytest.raises(ValidationError, match="overlap"):
            load(ruleset("pdf", [bad]))

    def test_overlapping_regions_across_rules(self) -> None:
        other = {
            "kind": "pdf_region",
            "rule_id": "other",
            "title": "O",
            "basis": "o",
            "page": 1,
            "regions": [region("z", 30, 490, 60, 500)],
            "expect": expect(),
        }
        with pytest.raises(ValidationError, match="overlap"):
            load(ruleset("pdf", [pdf_columns(), other]))

    def test_same_box_on_different_pages_ok(self) -> None:
        other = {
            "kind": "pdf_region",
            "rule_id": "other",
            "title": "O",
            "basis": "o",
            "page": 2,
            "regions": [region("z", 30, 490, 60, 500)],
            "expect": expect(),
        }
        assert load(ruleset("pdf", [pdf_columns(), other]))

    def test_kept_region_overlapping_excluded_region(self) -> None:
        excluded = [
            {
                "description": "seek-help heading",
                "basis": "exclude",
                "marker_phrases": ["seek help"],
                "page": 1,
                "bbox": {"x0": 100, "top": 600, "x1": 120, "bottom": 610},
            }
        ]
        with pytest.raises(ValidationError, match="overlaps an excluded region"):
            load(ruleset("pdf", [pdf_columns()], excluded=excluded))

    @pytest.mark.parametrize(
        ("mutate", "match"),
        [
            (lambda r: r["regions"][1].update(column_key="both"), "duplicate column_key"),
            (lambda r: r["regions"][1].pop("column_label"), "go together"),
            (lambda r: r.update(output="text"), "require output='columns'"),
            (lambda r: r.update(title_region="nope"), "title_region"),
            (lambda r: r.update(max_straddling_chars=2), "max_straddling_chars"),
            (lambda r: r.update(regions=[]), "regions"),
            (lambda r: r["regions"].append(copy.deepcopy(r["regions"][0])), "duplicate region_id"),
            (lambda r: r["regions"][0].update(anchor=""), "anchor"),
            (lambda r: r["regions"][0]["bbox"].update(x1=10), "positive"),
        ],
    )
    def test_invalid_pdf_rules(self, mutate: Any, match: str) -> None:
        rule = pdf_columns()
        mutate(rule)
        with pytest.raises(ValidationError, match=match):
            load(ruleset("pdf", [rule]))

    def test_columns_need_two(self) -> None:
        rule = pdf_columns()
        rule["regions"] = rule["regions"][:2]
        with pytest.raises(ValidationError, match="at least 2 column"):
            load(ruleset("pdf", [rule]))

    def test_excluded_region_needs_page_and_bbox(self) -> None:
        excluded = [{"description": "x", "basis": "y", "marker_phrases": ["z"], "page": 1}]
        with pytest.raises(ValidationError, match="page and bbox"):
            load(ruleset("pdf", [pdf_columns()], excluded=excluded))

    def test_excluded_needs_marker_phrases(self) -> None:
        with pytest.raises(ValidationError, match="marker_phrases"):
            load(
                ruleset(
                    "html",
                    [html_section()],
                    excluded=[{"description": "x", "basis": "y", "marker_phrases": []}],
                )
            )


# ---------------- versioning and fingerprints ----------------


class TestFingerprint:
    def test_fingerprint_stable_and_sensitive(self) -> None:
        base = ruleset("html", [html_section()])
        assert load(base).fingerprint() == load(copy.deepcopy(base)).fingerprint()
        changed = copy.deepcopy(base)
        changed["rules"][0]["expect"]["starts_with"] = "Different"
        assert load(changed).fingerprint() != load(base).fingerprint()
        bumped = copy.deepcopy(base) | {"rules_version": "1.0.1"}
        assert load(bumped).fingerprint() != load(base).fingerprint()

    def test_load_rules_from_file(self, tmp_path: Path) -> None:
        data = ruleset("epub", [epub_para("dbt", 3), epub_para("cbt", 4)])
        a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
        a.write_text(yaml.safe_dump(data, sort_keys=False))
        b.write_text("# reformatted\n" + yaml.safe_dump(data, sort_keys=True))
        la, lb = load_rules(a), load_rules(b)
        assert la.fingerprint == lb.fingerprint  # same content, different formatting
        assert la.file_sha256 != lb.file_sha256  # but the exact bytes differ

    def test_load_rules_rejects_malformed_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(ruleset("html", [html_section()]) | {"rules": "not-a-list"}))
        with pytest.raises(ValidationError):
            load_rules(path)


# ---------------- restricted selectors and document root ----------------


@pytest.mark.parametrize(
    "selector",
    [
        "ol",
        "ol.tipsol",
        ".tipsol",
        "#main_content_inner",
        "section.box_section",
        "div.fullwidth.lp50",
        "article#main_content_inner.box",
        "div.row div.col ol.tipsol",
    ],
)
def test_accepted_scoped_selectors(selector: str) -> None:
    rs = load(ruleset("html", [html_element(container_selector=selector)]))
    assert rs.rules[0].container_selector == selector  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("selector", "match"),
    [
        ("ol[class=tipsol]", "attribute selectors"),
        ("a[href^='http']", "attribute selectors"),
        ("li:nth-child(8)", "pseudo-classes"),
        ("ol:first-of-type", "pseudo-classes"),
        ("p::before", "pseudo-elements"),
        ("ol, ul", "selector lists"),
        ("main > ol", "child combinators"),
        ("h2 + p", "sibling combinators"),
        ("h2 ~ p", "sibling combinators"),
        ("*", "wildcards"),
        ("ol *", "wildcards"),
        ("ol  li", "single space"),
        ("ol\tli", "unsupported selector syntax"),
        ("ol\nli", "unsupported selector syntax"),
        ("OL", "unsupported selector syntax"),
        ("ol.", "unsupported selector syntax"),
        ("#a#b", "at most one #id"),
        ("ol.tips\\ol", "unsupported selector syntax"),
        ('ol."x"', "unsupported selector syntax"),
        ("ol.tipsöl", "unsupported selector syntax"),
        ("ol.9tips", "unsupported selector syntax"),
        (
            "section h2-wrapper",
            "unsupported selector syntax",
        ),  # custom-element tags not allow-listed
    ],
)
def test_rejected_scoped_selectors(selector: str, match: str) -> None:
    selector = selector.replace("\\t", "\t").replace("\\n", "\n")
    with pytest.raises(ValidationError, match=match):
        load(ruleset("html", [html_element(container_selector=selector)]))


@pytest.mark.parametrize(
    "selector",
    [
        "body",
        "html",
        "head",
        "body ol.tipsol",
        "html body main ol",
        "div body ol",
        "head title",
        ":root ol",
        ":scope ol",
        "main:has(ol)",
        "body > main ol",
    ],
)
def test_selectors_cannot_escape_document_root(selector: str) -> None:
    with pytest.raises(ValidationError):
        load(ruleset("html", [html_element(container_selector=selector)]))


@pytest.mark.parametrize("root", ["main", "article", "article#main_content_inner", "main.content"])
def test_accepted_roots(root: str) -> None:
    assert load(ruleset("html", [html_element(root=root), html_section(root=root)]))


@pytest.mark.parametrize(
    ("root", "match"),
    [
        ("body", "outside the document root"),
        ("html", "outside the document root"),
        ("head", "outside the document root"),
        ("main article", "single compound"),
        ("#main-content", "must name a tag"),
        (".box", "must name a tag"),
        ("main > article", "child combinators"),
        ("main, article", "selector lists"),
        ("*", "wildcards"),
        (":root", "pseudo-classes"),
        ("main[role=main]", "attribute selectors"),
        ("", "root"),
    ],
)
def test_rejected_roots(root: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        load(ruleset("html", [html_element(root=root)]))
    with pytest.raises(ValidationError, match=match):
        load(ruleset("html", [html_section(root=root)]))


def test_root_is_required() -> None:
    element = html_element()
    del element["root"]
    section_rule = html_section()
    del section_rule["root"]
    for rule in (element, section_rule):
        with pytest.raises(ValidationError, match="root"):
            load(ruleset("html", [rule]))


def test_same_target_under_different_roots_is_distinct() -> None:
    assert load(
        ruleset("html", [html_element("a", root="main"), html_element("b", root="article")])
    )

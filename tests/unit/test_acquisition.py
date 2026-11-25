"""Gated acquisition: offline tests with a fake fetcher (no network)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mitra.ingestion.acquisition import (
    AcquisitionError,
    FetchResult,
    HttpFetcher,
    ReviewStatus,
    acquire,
    check_format,
    load_manifest,
    mark_review,
    require_cleared,
    scan_rights_notices,
    upsert_record,
)
from mitra.ingestion.registry import (
    DocumentFormat,
    LicenceRegistry,
    SourceStatus,
    UnapprovedSourceError,
    load_registry,
)

REPO_REGISTRY = Path(__file__).resolve().parents[2] / "data" / "sources.yaml"
FIXED_NOW = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF"
HTML = (
    b"<!DOCTYPE html><html><body><p>Breathe slowly.</p>"
    b"<footer>Photo courtesy of Getty</footer></body></html>"
)


def make_epub(body: str = "<p>DBT skills overview.</p>") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("OEBPS/ch1.xhtml", f"<html><body>{body}</body></html>")
    return buf.getvalue()


class FakeFetcher:
    """Returns canned responses and records every URL requested."""

    def __init__(
        self, content: bytes, *, final_url: str | None = None, content_type: str = "text/html"
    ) -> None:
        self.content = content
        self.final_url = final_url
        self.content_type = content_type
        self.calls: list[str] = []

    def fetch(self, url: str) -> FetchResult:
        self.calls.append(url)
        return FetchResult(self.content, self.final_url or url, self.content_type)


def entry(source_id: str, fmt: str, url: str, status: str = "approved") -> dict[str, Any]:
    e: dict[str, Any] = {
        "id": source_id,
        "name": source_id,
        "publisher": "NIMH",
        "source_url": url,
        "category": "CBT",
        "format": fmt,
        "licence": {
            "type": "public_domain_us_gov",
            "evidence_url": "https://www.nimh.nih.gov/site-info/policies",
            "redistribution": "allowed",
            "attribution_required": True,
            "attribution_text": "Source: NIMH.",
            "commercial_use": "allowed",
        },
        "status": status,
        "verification": {"checked_at": "2026-11-25", "method": "read directly"},
    }
    if status == "rejected":
        e["rejection_reason"] = "test"
    return e


@pytest.fixture
def reg() -> LicenceRegistry:
    return LicenceRegistry.model_validate(
        {
            "version": 1,
            "project_use": "non_commercial",
            "sources": [
                entry("doc-html", "html", "https://www.nimh.nih.gov/health/topics/a"),
                entry("doc-pdf", "pdf", "https://www.nimh.nih.gov/files/a.pdf"),
                entry("doc-epub", "epub", "https://www.nimh.nih.gov/files/a.epub"),
                entry("doc-pending", "html", "https://example.org/a", "needs_verification"),
                entry("doc-rejected", "html", "https://example.org/b", "rejected"),
            ],
        }
    )


def run(reg: LicenceRegistry, source_id: str, fetcher: FakeFetcher, root: Path) -> Any:
    return acquire(
        reg, source_id, fetcher, raw_dir=Path("data/raw"), repo_root=root, now=lambda: FIXED_NOW
    )


# ---------------- licence gate comes first ----------------


@pytest.mark.parametrize("source_id", ["doc-pending", "doc-rejected", "not-registered"])
def test_unapproved_sources_are_never_fetched(
    reg: LicenceRegistry, tmp_path: Path, source_id: str
) -> None:
    fetcher = FakeFetcher(HTML)
    with pytest.raises(UnapprovedSourceError):
        run(reg, source_id, fetcher, tmp_path)
    assert fetcher.calls == []  # gate runs before any network request
    assert not (tmp_path / "data").exists()


def test_real_registry_only_plans_approved_sources() -> None:
    real = load_registry(REPO_REGISTRY)
    for e in real.sources:
        if e.status is SourceStatus.APPROVED:
            assert e.format in (DocumentFormat.HTML, DocumentFormat.PDF, DocumentFormat.EPUB)
        else:
            with pytest.raises(UnapprovedSourceError):
                acquire(real, e.id, FakeFetcher(HTML))


# ---------------- successful acquisition ----------------


@pytest.mark.parametrize(
    ("source_id", "content", "ext", "scan"),
    [
        ("doc-html", HTML, "html", "scanned"),
        ("doc-pdf", PDF, "pdf", "not_scanned_pdf"),
        ("doc-epub", make_epub(), "epub", "scanned"),
    ],
)
def test_acquire_stores_file_and_provenance(
    reg: LicenceRegistry, tmp_path: Path, source_id: str, content: bytes, ext: str, scan: str
) -> None:
    rec = run(reg, source_id, FakeFetcher(content), tmp_path)
    sha = hashlib.sha256(content).hexdigest()
    assert rec.sha256 == sha
    assert rec.size_bytes == len(content)
    assert rec.stored_path == f"data/raw/{source_id}/{sha[:12]}.{ext}"
    assert (tmp_path / rec.stored_path).read_bytes() == content
    assert rec.review_status is ReviewStatus.PENDING
    assert rec.retrieved_at == FIXED_NOW
    assert rec.registry_version == 1
    assert rec.rights_scan == scan
    assert not list(tmp_path.rglob("*.part"))  # atomic write leaves no temp files


def test_rights_notices_flagged_for_review(reg: LicenceRegistry, tmp_path: Path) -> None:
    rec = run(reg, "doc-html", FakeFetcher(HTML), tmp_path)
    assert any("courtesy of" in f.pattern for f in rec.rights_flags)
    assert all(len(f.snippet) <= 200 for f in rec.rights_flags)


def test_epub_text_is_scanned(reg: LicenceRegistry, tmp_path: Path) -> None:
    epub = make_epub("<p>Copyright 2020 Some Publisher. All rights reserved.</p>")
    rec = run(reg, "doc-epub", FakeFetcher(epub), tmp_path)
    patterns = {f.pattern for f in rec.rights_flags}
    assert "all rights reserved" in patterns


def test_same_site_redirect_allowed(reg: LicenceRegistry, tmp_path: Path) -> None:
    fetcher = FakeFetcher(HTML, final_url="https://nimh.nih.gov/health/topics/a")
    assert run(reg, "doc-html", fetcher, tmp_path).final_url.host == "nimh.nih.gov"


# ---------------- refusals: nothing is stored ----------------


@pytest.mark.parametrize(
    ("source_id", "fetcher", "match"),
    [
        ("doc-html", FakeFetcher(HTML, final_url="https://evil.example.com/a"), "redirected"),
        ("doc-html", FakeFetcher(HTML, final_url="https://nimh.nih.gov.evil.com/a"), "redirected"),
        ("doc-html", FakeFetcher(HTML, final_url="http://www.nimh.nih.gov/a"), "redirected"),
        ("doc-pdf", FakeFetcher(HTML), "does not look like pdf"),
        ("doc-epub", FakeFetcher(b"PK\x03\x04notreallyazip"), "does not look like epub"),
        ("doc-html", FakeFetcher(b"%PDF-1.4 binary"), "does not look like html"),
        ("doc-html", FakeFetcher(b""), "empty"),
    ],
)
def test_unsafe_responses_rejected(
    reg: LicenceRegistry, tmp_path: Path, source_id: str, fetcher: FakeFetcher, match: str
) -> None:
    with pytest.raises(AcquisitionError, match=match):
        run(reg, source_id, fetcher, tmp_path)
    assert not (tmp_path / "data").exists()


def test_http_fetcher_refuses_non_https() -> None:
    with pytest.raises(AcquisitionError, match="non-HTTPS"):
        HttpFetcher().fetch("http://www.nimh.nih.gov/")


@pytest.mark.parametrize(
    ("content", "fmt"), [(PDF, DocumentFormat.PDF), (HTML, DocumentFormat.HTML)]
)
def test_check_format_accepts_valid(content: bytes, fmt: DocumentFormat) -> None:
    check_format(content, fmt)


def test_scan_rights_notices_no_false_flag_on_plain_text() -> None:
    assert scan_rights_notices("Slow breathing can calm the body.") == ()


# ---------------- manifest and review workflow ----------------


def test_manifest_round_trip_and_review(reg: LicenceRegistry, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rec = upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    assert load_manifest(manifest)["doc-pdf"] == rec

    with pytest.raises(AcquisitionError, match="pending"):
        require_cleared(reg, "doc-pdf", path=manifest, repo_root=tmp_path)

    mark_review(
        "doc-pdf",
        ReviewStatus.CLEARED,
        "Read copyright page: NIMH public domain notice.",
        path=manifest,
        now=lambda: FIXED_NOW,
    )
    cleared = require_cleared(reg, "doc-pdf", path=manifest, repo_root=tmp_path)
    assert cleared.review_status is ReviewStatus.CLEARED
    assert cleared.reviewed_at == FIXED_NOW


def test_excluded_document_is_blocked(reg: LicenceRegistry, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    mark_review(
        "doc-pdf", ReviewStatus.EXCLUDED, "Contains third-party copyrighted chapter.", path=manifest
    )
    with pytest.raises(AcquisitionError, match="excluded"):
        require_cleared(reg, "doc-pdf", path=manifest, repo_root=tmp_path)


def test_tampered_file_is_blocked(reg: LicenceRegistry, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rec = upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    mark_review("doc-pdf", ReviewStatus.CLEARED, "ok", path=manifest)
    (tmp_path / rec.stored_path).write_bytes(PDF + b"tampered")
    with pytest.raises(AcquisitionError, match="sha256"):
        require_cleared(reg, "doc-pdf", path=manifest, repo_root=tmp_path)


def test_missing_file_is_blocked(reg: LicenceRegistry, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rec = upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    mark_review("doc-pdf", ReviewStatus.CLEARED, "ok", path=manifest)
    (tmp_path / rec.stored_path).unlink()
    with pytest.raises(AcquisitionError, match="missing"):
        require_cleared(reg, "doc-pdf", path=manifest, repo_root=tmp_path)


def test_changed_document_resets_review(reg: LicenceRegistry, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    mark_review("doc-pdf", ReviewStatus.CLEARED, "ok", path=manifest)

    same = upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    assert same.review_status is ReviewStatus.CLEARED  # unchanged file keeps its review

    changed = upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF + b"\n% v2"), tmp_path), manifest)
    assert changed.review_status is ReviewStatus.PENDING  # new content must be re-reviewed


def test_cleared_gate_still_requires_licence_approval(tmp_path: Path) -> None:
    """If a source is later demoted in the registry, its cleared review no longer counts."""
    approved = LicenceRegistry.model_validate(
        {
            "version": 1,
            "project_use": "non_commercial",
            "sources": [entry("doc-pdf", "pdf", "https://www.nimh.nih.gov/a.pdf")],
        }
    )
    manifest = tmp_path / "manifest.jsonl"
    upsert_record(run(approved, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    mark_review("doc-pdf", ReviewStatus.CLEARED, "ok", path=manifest)

    demoted = LicenceRegistry.model_validate(
        {
            "version": 2,
            "project_use": "non_commercial",
            "sources": [
                entry("doc-pdf", "pdf", "https://www.nimh.nih.gov/a.pdf", "needs_verification")
            ],
        }
    )
    with pytest.raises(UnapprovedSourceError):
        require_cleared(demoted, "doc-pdf", path=manifest, repo_root=tmp_path)


@pytest.mark.parametrize(
    ("status", "note"), [(ReviewStatus.PENDING, "x"), (ReviewStatus.CLEARED, "  ")]
)
def test_review_requires_decision_and_note(
    reg: LicenceRegistry, tmp_path: Path, status: ReviewStatus, note: str
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    upsert_record(run(reg, "doc-pdf", FakeFetcher(PDF), tmp_path), manifest)
    with pytest.raises(ValueError, match="review decision"):
        mark_review("doc-pdf", status, note, path=manifest)


def test_review_of_unacquired_source_fails(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        mark_review("never-downloaded", ReviewStatus.CLEARED, "ok", path=tmp_path / "m.jsonl")

"""Gated acquisition of approved knowledge sources (Phase 1.2).

Flow for one source::

    registry.require_ingestible(id)        # licence gate: approved only
      → fetcher.fetch(url)                 # single polite request, size-capped
      → final URL must stay on the registered host
      → content must match the declared format (magic bytes, not just headers)
      → store at data/raw/<id>/<sha12>.<ext>   (git-ignored)
      → scan for rights notices (HTML/ePub) → AcquisitionRecord(review_status=pending)
      → upsert into data/processed/acquisition_manifest.jsonl (committed, no content)

Nothing downstream (extraction, chunking) may use a document until a human has
read its own copyright notice and marked the record ``cleared``
(ARCHITECTURE.md §4.3, docs/knowledge_sources.md §1 rule 5). ``require_cleared``
enforces that.

Provenance lives in the manifest rather than being written back into
``data/sources.yaml``: the registry is hand-curated (comments, YAML anchors) and
re-dumping it would destroy that. The registry stays the licence authority; the
manifest is the record of what was actually downloaded.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from pydantic import Field, HttpUrl

from mitra.core.models.base import MitraModel
from mitra.ingestion.registry import DocumentFormat, LicenceRegistry, LicenceType, SourceEntry

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_MANIFEST_PATH = Path("data/processed/acquisition_manifest.jsonl")
MAX_BYTES = 50 * 1024 * 1024
TIMEOUT_S = 30.0
# Generic client name: no personal or project-owner details are sent to publishers.
USER_AGENT = "MITRA-research-ingest/0.1 (non-commercial academic project)"

_EXTENSIONS = {DocumentFormat.HTML: "html", DocumentFormat.PDF: "pdf", DocumentFormat.EPUB: "epub"}

RIGHTS_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"©",
        r"\(c\)\s*\d{4}",
        r"\bcopyright(ed)?\b",
        r"all rights reserved",
        r"(used|reprinted|reproduced) (with|by) permission",
        r"may not be (reproduced|copied|reused)",
        r"courtesy of",
        r"licensed under",
    )
)


class AcquisitionError(Exception):
    """The source could not be acquired safely; nothing was stored."""


class ReviewStatus(StrEnum):
    PENDING = "pending"  # downloaded, own copyright notice not yet read by a human
    CLEARED = "cleared"  # human confirmed the document carries no conflicting rights
    EXCLUDED = "excluded"  # human found conflicting rights; must not be used


@dataclass(frozen=True, slots=True)
class FetchResult:
    content: bytes
    final_url: str
    content_type: str


class Fetcher(Protocol):
    def fetch(self, url: str) -> FetchResult: ...


class HttpFetcher:
    """Minimal stdlib HTTP client: one GET, timeout, hard size cap, generic User-Agent."""

    def __init__(self, *, timeout_s: float = TIMEOUT_S, max_bytes: int = MAX_BYTES) -> None:
        self._timeout_s = timeout_s
        self._max_bytes = max_bytes

    def fetch(self, url: str) -> FetchResult:
        if urlparse(url).scheme != "https":
            raise AcquisitionError(f"refusing non-HTTPS URL: {url}")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
        with urllib.request.urlopen(request, timeout=self._timeout_s) as resp:  # noqa: S310
            data = resp.read(self._max_bytes + 1)
            if len(data) > self._max_bytes:
                raise AcquisitionError(f"response exceeds {self._max_bytes} bytes")
            return FetchResult(
                content=data,
                final_url=resp.geturl(),
                content_type=resp.headers.get_content_type(),
            )


class RightsFlag(MitraModel):
    pattern: str
    snippet: str = Field(max_length=200)


class AcquisitionRecord(MitraModel):
    source_id: str
    source_url: HttpUrl
    final_url: HttpUrl
    format: DocumentFormat
    licence_type: LicenceType
    registry_version: int
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(gt=0)
    content_type: str
    stored_path: str  # relative to the repo root
    retrieved_at: datetime
    rights_flags: tuple[RightsFlag, ...] = ()
    rights_scan: str  # "scanned" | "not_scanned_pdf" (PDF scanning needs extraction)
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_note: str | None = None
    reviewed_at: datetime | None = None


# ---------------- validation helpers ----------------


def _same_site(registered: str, final: str) -> bool:
    reg_host = (urlparse(registered).hostname or "").lower().removeprefix("www.")
    fin_host = (urlparse(final).hostname or "").lower().removeprefix("www.")
    if urlparse(final).scheme != "https":
        return False
    return fin_host == reg_host or fin_host.endswith("." + reg_host)


def check_format(content: bytes, fmt: DocumentFormat) -> None:
    """Verify the bytes really are the declared format (headers can lie)."""
    if fmt is DocumentFormat.PDF:
        ok = content.startswith(b"%PDF-")
    elif fmt is DocumentFormat.EPUB:
        ok = _is_epub(content)
    elif fmt is DocumentFormat.HTML:
        head = content[:4096].lower()
        ok = b"<html" in head or b"<!doctype html" in head
    else:
        ok = False
    if not ok:
        raise AcquisitionError(f"content does not look like {fmt}")


def _is_epub(content: bytes) -> bool:
    if not content.startswith(b"PK\x03\x04"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            return zf.read("mimetype").strip() == b"application/epub+zip"
    except (zipfile.BadZipFile, KeyError):
        return False


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def _html_text(markup: str) -> str:
    parser = _TextExtractor()
    parser.feed(markup)
    return " ".join(" ".join(parser.parts).split())


def scan_rights_notices(text: str, *, max_flags: int = 20) -> tuple[RightsFlag, ...]:
    """Find phrases a human reviewer must look at. Flags are prompts, not verdicts."""
    flags: list[RightsFlag] = []
    for pattern in RIGHTS_PATTERNS:
        for match in pattern.finditer(text):
            start, end = max(0, match.start() - 80), min(len(text), match.end() + 80)
            flags.append(RightsFlag(pattern=pattern.pattern, snippet=text[start:end][:200]))
            if len(flags) >= max_flags:
                return tuple(flags)
    return tuple(flags)


def _document_text(content: bytes, fmt: DocumentFormat) -> str | None:
    if fmt is DocumentFormat.HTML:
        return _html_text(content.decode("utf-8", errors="replace"))
    if fmt is DocumentFormat.EPUB:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            pages = [n for n in zf.namelist() if n.endswith((".xhtml", ".html", ".htm"))]
            return " ".join(_html_text(zf.read(n).decode("utf-8", errors="replace")) for n in pages)
    return None  # PDF text needs the extraction stage


# ---------------- acquisition ----------------


def acquire(
    registry: LicenceRegistry,
    source_id: str,
    fetcher: Fetcher,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    repo_root: Path = Path(),
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> AcquisitionRecord:
    """Download one approved source and return its provenance record (review pending)."""
    entry: SourceEntry = registry.require_ingestible(source_id)
    if entry.format not in _EXTENSIONS:
        raise AcquisitionError(f"format '{entry.format}' is not downloadable")

    url = str(entry.source_url)
    result = fetcher.fetch(url)
    if not _same_site(url, result.final_url):
        raise AcquisitionError(f"redirected off the registered site: {result.final_url}")
    if not result.content:
        raise AcquisitionError("empty response")
    if len(result.content) > MAX_BYTES:
        raise AcquisitionError(f"response exceeds {MAX_BYTES} bytes")
    check_format(result.content, entry.format)

    sha = hashlib.sha256(result.content).hexdigest()
    target = raw_dir / entry.id / f"{sha[:12]}.{_EXTENSIONS[entry.format]}"
    abs_target = repo_root / target
    if not abs_target.exists():
        abs_target.parent.mkdir(parents=True, exist_ok=True)
        tmp = abs_target.with_suffix(abs_target.suffix + ".part")
        tmp.write_bytes(result.content)
        tmp.replace(abs_target)  # atomic: no half-written files

    text = _document_text(result.content, entry.format)
    return AcquisitionRecord(
        source_id=entry.id,
        source_url=entry.source_url,
        final_url=HttpUrl(result.final_url),
        format=entry.format,
        licence_type=entry.licence.type,
        registry_version=registry.version,
        sha256=sha,
        size_bytes=len(result.content),
        content_type=result.content_type,
        stored_path=target.as_posix(),
        retrieved_at=now(),
        rights_flags=scan_rights_notices(text) if text is not None else (),
        rights_scan="scanned" if text is not None else "not_scanned_pdf",
    )


# ---------------- manifest ----------------


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, AcquisitionRecord]:
    if not path.exists():
        return {}
    records: dict[str, AcquisitionRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = AcquisitionRecord.model_validate_json(line)
            records[rec.source_id] = rec
    return records


def save_manifest(
    records: dict[str, AcquisitionRecord], path: Path = DEFAULT_MANIFEST_PATH
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [records[k].model_dump_json() for k in sorted(records)]
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(path)


def upsert_record(
    record: AcquisitionRecord, path: Path = DEFAULT_MANIFEST_PATH
) -> AcquisitionRecord:
    """Insert or replace a record. A changed file resets the review to pending."""
    records = load_manifest(path)
    previous = records.get(record.source_id)
    if previous is not None and previous.sha256 == record.sha256:
        record = record.model_copy(
            update={
                "review_status": previous.review_status,
                "review_note": previous.review_note,
                "reviewed_at": previous.reviewed_at,
            }
        )
    records[record.source_id] = record
    save_manifest(records, path)
    return record


def mark_review(
    source_id: str,
    status: ReviewStatus,
    note: str,
    *,
    path: Path = DEFAULT_MANIFEST_PATH,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> AcquisitionRecord:
    """Record a human's document-level licence review."""
    if status is ReviewStatus.PENDING:
        raise ValueError("a review decision must be 'cleared' or 'excluded'")
    if not note.strip():
        raise ValueError("a review decision needs a note explaining what was checked")
    records = load_manifest(path)
    if source_id not in records:
        raise KeyError(f"'{source_id}' has not been acquired")
    updated = records[source_id].model_copy(
        update={"review_status": status, "review_note": note.strip(), "reviewed_at": now()}
    )
    records[source_id] = updated
    save_manifest(records, path)
    return updated


def require_cleared(
    registry: LicenceRegistry,
    source_id: str,
    *,
    path: Path = DEFAULT_MANIFEST_PATH,
    repo_root: Path = Path(),
) -> AcquisitionRecord:
    """Gate for every later stage: approved licence + cleared review + file unchanged."""
    registry.require_ingestible(source_id)
    record = load_manifest(path).get(source_id)
    if record is None:
        raise AcquisitionError(f"'{source_id}' has not been acquired")
    if record.review_status is not ReviewStatus.CLEARED:
        raise AcquisitionError(f"'{source_id}' document review is {record.review_status}")
    file_path = repo_root / record.stored_path
    if not file_path.exists():
        raise AcquisitionError(f"'{source_id}' stored file is missing: {record.stored_path}")
    if hashlib.sha256(file_path.read_bytes()).hexdigest() != record.sha256:
        raise AcquisitionError(f"'{source_id}' stored file does not match its recorded sha256")
    return record


def manifest_summary(records: dict[str, AcquisitionRecord]) -> str:
    return json.dumps(
        {s.value: sum(r.review_status is s for r in records.values()) for s in ReviewStatus}
    )

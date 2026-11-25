"""Acquire approved knowledge sources and record document-level licence reviews.

    python scripts/acquire_sources.py plan       # list approved sources (no network)
    python scripts/acquire_sources.py download [--only ID ...]   # download approved sources
    python scripts/acquire_sources.py status                     # manifest + review state
    python scripts/acquire_sources.py review ID --decision cleared --note "..."

Run from the repository root.
"""

from __future__ import annotations

import argparse
import sys
import time

from mitra.ingestion.acquisition import (
    AcquisitionError,
    HttpFetcher,
    ReviewStatus,
    acquire,
    load_manifest,
    manifest_summary,
    mark_review,
    upsert_record,
)
from mitra.ingestion.registry import SourceStatus, UnapprovedSourceError, load_registry
from mitra.observability.logging import configure_logging, get_logger

POLITE_DELAY_S = 2.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    dl = sub.add_parser("download")
    dl.add_argument("--only", nargs="+", metavar="ID")
    sub.add_parser("status")
    rv = sub.add_parser("review")
    rv.add_argument("source_id")
    rv.add_argument("--decision", required=True, choices=["cleared", "excluded"])
    rv.add_argument("--note", required=True)
    args = parser.parse_args(argv)

    configure_logging("INFO", json=False)
    log = get_logger()
    registry = load_registry()

    if args.command == "plan":
        for e in registry.by_status(SourceStatus.APPROVED):
            print(f"{e.id:45} {e.format:5} {e.source_url}")
        return 0

    if args.command == "status":
        manifest = load_manifest()
        for rec in manifest.values():
            print(
                f"{rec.source_id:45} {rec.review_status:9} {rec.size_bytes:>9} B  "
                f"flags={len(rec.rights_flags):<2} scan={rec.rights_scan}"
            )
        print(manifest_summary(manifest))
        return 0

    if args.command == "review":
        rec = mark_review(args.source_id, ReviewStatus(args.decision), args.note)
        print(f"{rec.source_id}: {rec.review_status}")
        return 0

    ids = args.only or [e.id for e in registry.by_status(SourceStatus.APPROVED)]
    fetcher = HttpFetcher()
    failures = 0
    for i, source_id in enumerate(ids):
        if i:
            time.sleep(POLITE_DELAY_S)
        try:
            rec = upsert_record(acquire(registry, source_id, fetcher))
            log.info(
                "acquired",
                source_id=source_id,
                size_bytes=rec.size_bytes,
                flags=len(rec.rights_flags),
                review=rec.review_status.value,
            )
        except (AcquisitionError, UnapprovedSourceError, OSError) as exc:
            failures += 1
            log.error(
                "acquisition_failed",
                source_id=source_id,
                error_type=type(exc).__name__,
                reason=str(exc)[:200],
            )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

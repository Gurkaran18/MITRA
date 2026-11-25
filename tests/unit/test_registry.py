"""Licence registry: only explicitly approved, properly evidenced sources may be ingested."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mitra.ingestion.registry import (
    OPEN_LICENCES,
    LicenceRegistry,
    SourceStatus,
    UnapprovedSourceError,
    load_registry,
)

REPO_REGISTRY = Path(__file__).resolve().parents[2] / "data" / "sources.yaml"
SHA = "a" * 64


def approved_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": "nimh-example",
        "name": "Example",
        "publisher": "NIMH",
        "source_url": "https://www.nimh.nih.gov/health/topics/example",
        "category": "CBT",
        "format": "html",
        "licence": {
            "type": "public_domain_us_gov",
            "evidence_url": "https://www.nimh.nih.gov/site-info/policies",
            "redistribution": "allowed",
            "attribution_required": True,
            "attribution_text": "Source: NIMH.",
            "commercial_use": "allowed",
        },
        "status": "approved",
        "verification": {"checked_at": "2026-11-25", "method": "Policy page read directly."},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(entry.get(key), dict):
            entry[key] = {**entry[key], **value}
        else:
            entry[key] = value
    return entry


def registry(*entries: dict[str, Any], project_use: str = "non_commercial") -> LicenceRegistry:
    return LicenceRegistry.model_validate(
        {"version": 1, "project_use": project_use, "sources": list(entries)}
    )


# ---------------- the real registry file ----------------


class TestRepositoryRegistry:
    def test_loads_and_validates(self) -> None:
        reg = load_registry(REPO_REGISTRY)
        assert len(reg.sources) > 0

    def test_has_all_three_status_groups(self) -> None:
        reg = load_registry(REPO_REGISTRY)
        for status in SourceStatus:
            assert reg.by_status(status), f"no '{status}' entries"

    def test_every_approved_source_is_ingestible(self) -> None:
        reg = load_registry(REPO_REGISTRY)
        for entry in reg.by_status(SourceStatus.APPROVED):
            assert reg.require_ingestible(entry.id) is entry
            assert entry.licence.type in OPEN_LICENCES
            assert entry.licence.evidence_url is not None

    @pytest.mark.parametrize("status", [SourceStatus.NEEDS_VERIFICATION, SourceStatus.REJECTED])
    def test_non_approved_sources_are_refused(self, status: SourceStatus) -> None:
        reg = load_registry(REPO_REGISTRY)
        for entry in reg.by_status(status):
            with pytest.raises(UnapprovedSourceError, match=status.value):
                reg.require_ingestible(entry.id)

    def test_known_restricted_sources_are_rejected(self) -> None:
        reg = load_registry(REPO_REGISTRY)
        for source_id in ("linehan-dbt-skills-handouts", "openstax-psychology-2e-therapy"):
            entry = reg.get(source_id)
            assert entry is not None
            assert entry.status is SourceStatus.REJECTED

    def test_nothing_downloaded_yet(self) -> None:
        reg = load_registry(REPO_REGISTRY)
        assert all(s.sha256 is None and s.retrieved_at is None for s in reg.sources)


# ---------------- ingestion gate ----------------


class TestRequireIngestible:
    def test_unknown_source_is_refused(self) -> None:
        with pytest.raises(UnapprovedSourceError, match="no licence registry entry"):
            registry(approved_entry()).require_ingestible("not-in-registry")

    def test_approved_source_passes(self) -> None:
        assert registry(approved_entry()).require_ingestible("nimh-example").id == "nimh-example"

    def test_checksum_mismatch_is_refused(self) -> None:
        reg = registry(approved_entry(sha256=SHA, retrieved_at="2026-11-26"))
        assert reg.require_ingestible("nimh-example", sha256=SHA)
        with pytest.raises(UnapprovedSourceError, match="checksum"):
            reg.require_ingestible("nimh-example", sha256="b" * 64)


# ---------------- validation: unsafe entries can't be approved ----------------


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"licence": {"type": "unknown"}}, "not an approved open licence"),
        ({"licence": {"type": "all_rights_reserved"}}, "not an approved open licence"),
        ({"licence": {"type": "proprietary_limited"}}, "not an approved open licence"),
        ({"licence": {"type": "crown_copyright"}}, "not an approved open licence"),
        ({"licence": {"evidence_url": None}}, "evidence_url"),
        ({"verification": {"checked_at": None, "method": "m"}}, "checked_at"),
        ({"licence": {"redistribution": "unknown"}}, "redistribution"),
        ({"licence": {"redistribution": "not_allowed"}}, "redistribution"),
        ({"licence": {"commercial_use": "unknown"}}, "commercial_use"),
        ({"licence": {"redistribution": "restricted"}}, "conditions"),
        ({"licence": {"attribution_text": None}}, "attribution_text"),
        ({"format": "app"}, "apps"),
    ],
)
def test_unsafe_entries_cannot_be_approved(overrides: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        registry(approved_entry(**overrides))


def test_free_access_alone_is_not_permission() -> None:
    """A source with a URL but no established licence must stay unapproved."""
    entry = approved_entry(
        licence={
            "type": "unknown",
            "redistribution": "unknown",
            "commercial_use": "unknown",
            "evidence_url": None,
        },
    )
    with pytest.raises(ValidationError):
        registry(entry)
    entry["status"] = "needs_verification"
    reg = registry(entry)
    with pytest.raises(UnapprovedSourceError):
        reg.require_ingestible("nimh-example")


def test_non_commercial_licence_blocked_for_commercial_project() -> None:
    nc = approved_entry(
        licence={"type": "cc_by_nc_sa_4_0", "commercial_use": "non_commercial_only"}
    )
    assert registry(nc, project_use="non_commercial")
    with pytest.raises(ValidationError, match="commercial"):
        registry(nc, project_use="commercial")


def test_rejected_requires_reason() -> None:
    with pytest.raises(ValidationError, match="rejection_reason"):
        registry(approved_entry(status="rejected"))
    assert registry(approved_entry(status="rejected", rejection_reason="Terms forbid reuse."))


def test_rejection_reason_only_on_rejected() -> None:
    with pytest.raises(ValidationError, match="rejection_reason"):
        registry(approved_entry(rejection_reason="why"))


def test_only_approved_sources_may_have_checksums() -> None:
    with pytest.raises(ValidationError, match="downloaded"):
        registry(approved_entry(status="needs_verification", sha256=SHA))


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        registry(approved_entry(), approved_entry())


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "Bad_ID"},
        {"source_url": "not-a-url"},
        {"category": "psychoanalysis"},
        {"sha256": "xyz"},
        {"unexpected_field": True},
    ],
)
def test_malformed_entries_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        registry(approved_entry(**overrides))


def test_load_registry_from_file(tmp_path: Path) -> None:
    path = tmp_path / "sources.yaml"
    data = {"version": 1, "project_use": "non_commercial", "sources": [approved_entry()]}
    path.write_text(yaml.safe_dump(data))
    assert load_registry(path).get("nimh-example") is not None


def test_tampered_file_fails_to_load(tmp_path: Path) -> None:
    raw = yaml.safe_load(REPO_REGISTRY.read_text())
    tampered = copy.deepcopy(raw)
    rejected = next(s for s in tampered["sources"] if s["status"] == "rejected")
    rejected["status"] = "approved"  # flipping a rejected source to approved must fail
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(tampered))
    with pytest.raises(ValidationError):
        load_registry(path)

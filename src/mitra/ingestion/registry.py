"""Licence registry for knowledge-base sources (ARCHITECTURE.md §4.3).

Every document must have an entry in ``data/sources.yaml`` before it may be
downloaded or ingested. Ingestion code calls :meth:`LicenceRegistry.require_ingestible`,
which refuses anything that isn't explicitly ``approved``.

Rules enforced at load time, so an unsafe registry can't even be constructed:

* ``approved`` entries need a recognised open licence, an official evidence URL,
  a verification date and explicit redistribution permission.
* Non-commercial licences are only approvable when the registry declares
  ``project_use: non_commercial``.
* ``rejected`` entries must say why.
* Free access is never treated as permission: ``unknown`` licence or
  redistribution status can't be approved.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import Field, HttpUrl, model_validator

from mitra.core.models.base import MitraModel

DEFAULT_REGISTRY_PATH = Path("data/sources.yaml")

SourceId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=80)]
Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class SourceCategory(StrEnum):
    CBT = "CBT"
    DBT = "DBT"
    MINDFULNESS = "mindfulness"
    STRESS_COPING = "stress_coping"
    GENERAL = "general"


class DocumentFormat(StrEnum):
    HTML = "html"
    PDF = "pdf"
    EPUB = "epub"
    APP = "app"


class LicenceType(StrEnum):
    PUBLIC_DOMAIN_US_GOV = "public_domain_us_gov"
    CC_BY_4_0 = "cc_by_4_0"
    CC_BY_NC_SA_3_0_IGO = "cc_by_nc_sa_3_0_igo"
    CC_BY_NC_SA_4_0 = "cc_by_nc_sa_4_0"
    CROWN_COPYRIGHT = "crown_copyright"
    ALL_RIGHTS_RESERVED = "all_rights_reserved"
    PROPRIETARY_LIMITED = "proprietary_limited"
    UNKNOWN = "unknown"


OPEN_LICENCES = frozenset(
    {
        LicenceType.PUBLIC_DOMAIN_US_GOV,
        LicenceType.CC_BY_4_0,
        LicenceType.CC_BY_NC_SA_3_0_IGO,
        LicenceType.CC_BY_NC_SA_4_0,
    }
)
NON_COMMERCIAL_LICENCES = frozenset({LicenceType.CC_BY_NC_SA_3_0_IGO, LicenceType.CC_BY_NC_SA_4_0})


class Permission(StrEnum):
    ALLOWED = "allowed"
    RESTRICTED = "restricted"  # allowed with conditions listed in `conditions`
    NOT_ALLOWED = "not_allowed"
    UNKNOWN = "unknown"


class CommercialUse(StrEnum):
    ALLOWED = "allowed"
    NON_COMMERCIAL_ONLY = "non_commercial_only"
    NOT_ALLOWED = "not_allowed"
    UNKNOWN = "unknown"


class SourceStatus(StrEnum):
    APPROVED = "approved"
    NEEDS_VERIFICATION = "needs_verification"
    REJECTED = "rejected"


class ProjectUse(StrEnum):
    NON_COMMERCIAL = "non_commercial"
    COMMERCIAL = "commercial"


class Licence(MitraModel):
    type: LicenceType
    evidence_url: HttpUrl | None = None  # official page stating the licence/policy
    redistribution: Permission
    attribution_required: bool
    attribution_text: str | None = None
    commercial_use: CommercialUse
    conditions: tuple[str, ...] = ()  # e.g. "text only; images excluded"


class Verification(MitraModel):
    checked_at: date | None = None
    method: str = Field(min_length=1)
    notes: str | None = None
    # Must be re-checked on the document's own copyright page when it is downloaded.
    document_level_check: bool = False


class SourceEntry(MitraModel):
    id: SourceId
    name: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_url: HttpUrl
    category: SourceCategory
    format: DocumentFormat
    licence: Licence
    status: SourceStatus
    verification: Verification
    rejection_reason: str | None = None
    # Filled in when the document is downloaded (Phase 1.2).
    retrieved_at: date | None = None
    sha256: Sha256 | None = None

    @model_validator(mode="after")
    def _status_rules(self) -> SourceEntry:
        lic = self.licence
        if self.status is SourceStatus.APPROVED:
            problems = []
            if lic.type not in OPEN_LICENCES:
                problems.append(f"licence '{lic.type}' is not an approved open licence")
            if lic.evidence_url is None:
                problems.append("missing licence evidence_url")
            if self.verification.checked_at is None:
                problems.append("missing verification.checked_at")
            if lic.redistribution not in (Permission.ALLOWED, Permission.RESTRICTED):
                problems.append(f"redistribution is '{lic.redistribution}'")
            if lic.commercial_use is CommercialUse.UNKNOWN:
                problems.append("commercial_use is unknown")
            if lic.redistribution is Permission.RESTRICTED and not lic.conditions:
                problems.append("restricted redistribution must list its conditions")
            if lic.attribution_required and not lic.attribution_text:
                problems.append("attribution required but attribution_text missing")
            if self.format is DocumentFormat.APP:
                problems.append("apps are not ingestible documents")
            if problems:
                raise ValueError(f"{self.id}: cannot be approved: " + "; ".join(problems))
        if self.status is SourceStatus.REJECTED and not self.rejection_reason:
            raise ValueError(f"{self.id}: rejected entries need a rejection_reason")
        if self.status is not SourceStatus.REJECTED and self.rejection_reason:
            raise ValueError(f"{self.id}: rejection_reason only allowed on rejected entries")
        if self.sha256 is not None and self.status is not SourceStatus.APPROVED:
            raise ValueError(f"{self.id}: only approved sources may have been downloaded")
        return self


class UnapprovedSourceError(Exception):
    """Raised when ingestion is attempted for a source that isn't approved."""


class LicenceRegistry(MitraModel):
    version: int = Field(ge=1)
    project_use: ProjectUse
    sources: tuple[SourceEntry, ...]

    @model_validator(mode="after")
    def _registry_rules(self) -> LicenceRegistry:
        ids = [s.id for s in self.sources]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate source ids: {dupes}")
        if self.project_use is ProjectUse.COMMERCIAL:
            nc = [
                s.id
                for s in self.sources
                if s.status is SourceStatus.APPROVED and s.licence.type in NON_COMMERCIAL_LICENCES
            ]
            if nc:
                raise ValueError(
                    f"non-commercial licences can't be approved for commercial use: {nc}"
                )
        return self

    def get(self, source_id: str) -> SourceEntry | None:
        return next((s for s in self.sources if s.id == source_id), None)

    def by_status(self, status: SourceStatus) -> tuple[SourceEntry, ...]:
        return tuple(s for s in self.sources if s.status is status)

    def require_ingestible(self, source_id: str, *, sha256: str | None = None) -> SourceEntry:
        """Return the entry if it may be ingested; otherwise raise ``UnapprovedSourceError``.

        If the registry records a checksum, the file being ingested must match it.
        """
        entry = self.get(source_id)
        if entry is None:
            raise UnapprovedSourceError(f"'{source_id}' has no licence registry entry")
        if entry.status is not SourceStatus.APPROVED:
            raise UnapprovedSourceError(f"'{source_id}' is {entry.status}, not approved")
        if entry.sha256 is not None and sha256 is not None and sha256 != entry.sha256:
            raise UnapprovedSourceError(f"'{source_id}' checksum does not match the registry")
        return entry


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> LicenceRegistry:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return LicenceRegistry.model_validate(raw)

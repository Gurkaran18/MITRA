"""Pseudonymous reviewer identities and role authorisation (docs/review_workflow.md §4.4, §5.2).

The registry (``data/reviewers.yaml``, version-controlled) holds **only** pseudonymous
reviewer IDs, role grants with UTC calendar dates, and self-attestations against the
sensitive-role criteria. No names, contact details or employment details (D17). The
mapping from ID to person lives outside the repository.

Authorisation rules:

* A grant is effective on UTC day ``d`` when ``granted_on <= d < revoked_on``
  (half-open; no ``revoked_on`` = still effective).
* ``sensitive`` includes every ``standard`` permission.
* A ``sensitive`` grant must attest all four criteria of §5.2, each exactly once.
  A ``standard`` grant carries no attestations.
* Grants of the same role for one reviewer may not overlap. Re-granting after a
  revocation is a new grant; history is never edited.
* Revoked reviewers stay in the registry so their ID is never reused (A6).
* Everything fails closed: a missing or malformed file, an unknown ID, an inactive
  grant or an insufficient role raises. There is no default role.

Not handled here (future review-record step, A3): independence of a sensitive
reviewer from the author of the rules being reviewed, and the two-reviewer rule.
Reviewer IDs give local auditability only; they do not authenticate anyone.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from mitra.core.models.base import MitraModel

DEFAULT_REVIEWERS_PATH = Path("data/reviewers.yaml")

_ID_PATTERN = r"^rev-[0-9]{2,4}$"
_ID_RE = re.compile(_ID_PATTERN)
ReviewerId = Annotated[str, Field(pattern=_ID_PATTERN)]


# Contributors to rule files (Step 4). Humans share the reviewer ID namespace so the
# independence check is a plain ID comparison; AI tools have their own namespace and
# can never be reviewers or attesters.
_CONTRIBUTOR_PATTERN = r"^(rev|ai)-[0-9]{2,4}$"
ContributorId = Annotated[str, Field(pattern=_CONTRIBUTOR_PATTERN)]


class ContributorKind(StrEnum):
    HUMAN = "human"
    AI = "ai"


class Contributor(MitraModel):
    """A pseudonymous contributor to rule files. ID and kind only; nothing personal."""

    contributor_id: ContributorId
    kind: ContributorKind

    @model_validator(mode="after")
    def _kind_matches_id(self) -> Contributor:
        expected = (
            ContributorKind.AI if self.contributor_id.startswith("ai-") else ContributorKind.HUMAN
        )
        if self.kind is not expected:
            raise ValueError("contributor kind does not match its ID prefix (rev- human, ai- AI)")
        return self


class Role(StrEnum):
    STANDARD = "standard"
    SENSITIVE = "sensitive"


# Roles that satisfy a required role (sensitive inherits standard permissions).
_SATISFIES: dict[Role, frozenset[Role]] = {
    Role.STANDARD: frozenset({Role.STANDARD, Role.SENSITIVE}),
    Role.SENSITIVE: frozenset({Role.SENSITIVE}),
}


class SensitiveCriterion(StrEnum):
    """Workflow §5.2 criteria 1-4, self-attested. No evidence is collected or stored."""

    SAFETY_RULES_READ = "safety_rules_read"
    RELEVANT_BACKGROUND = "relevant_background"
    WORKFLOW_READ = "workflow_read"
    CONSENTS_TO_SENSITIVE_MATERIAL = "consents_to_sensitive_material"


class RoleGrant(MitraModel):
    role: Role
    granted_on: date  # UTC calendar date; effective from this day (inclusive)
    revoked_on: date | None = None  # UTC calendar date; not effective from this day
    attestations: tuple[SensitiveCriterion, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> RoleGrant:
        if self.revoked_on is not None and self.revoked_on <= self.granted_on:
            raise ValueError("revoked_on must be after granted_on")
        if self.role is Role.SENSITIVE:
            if len(set(self.attestations)) != len(self.attestations):
                raise ValueError("sensitive grant repeats an attestation")
            if set(self.attestations) != set(SensitiveCriterion):
                raise ValueError("sensitive grant must attest all four criteria")
        elif self.attestations:
            raise ValueError("standard grants carry no attestations")
        return self

    def active_on(self, day: date) -> bool:
        return self.granted_on <= day and (self.revoked_on is None or day < self.revoked_on)

    def overlaps(self, other: RoleGrant) -> bool:
        a_end, b_end = self.revoked_on or date.max, other.revoked_on or date.max
        return self.granted_on < b_end and other.granted_on < a_end


class Reviewer(MitraModel):
    reviewer_id: ReviewerId
    grants: tuple[RoleGrant, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_overlap(self) -> Reviewer:
        for i, a in enumerate(self.grants):
            for b in self.grants[i + 1 :]:
                if a.role is b.role and a.overlaps(b):
                    raise ValueError(f"overlapping '{a.role}' grants")
        return self

    def roles_on(self, day: date) -> frozenset[Role]:
        return frozenset(g.role for g in self.grants if g.active_on(day))


class ReviewerRegistry(MitraModel):
    schema_version: Literal[1]
    reviewers: tuple[Reviewer, ...] = ()
    contributors: tuple[Contributor, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> ReviewerRegistry:
        ids = [r.reviewer_id for r in self.reviewers]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate reviewer_id (IDs are never reused)")
        cids = [c.contributor_id for c in self.contributors]
        if len(set(cids)) != len(cids):
            raise ValueError("duplicate contributor_id")
        return self

    def contributor(self, contributor_id: str) -> Contributor | None:
        return next((c for c in self.contributors if c.contributor_id == contributor_id), None)

    def get(self, reviewer_id: str) -> Reviewer | None:
        return next((r for r in self.reviewers if r.reviewer_id == reviewer_id), None)


class ReviewerRegistryError(ValueError):
    """The reviewer file is missing or invalid. Messages carry no file content."""


class ReviewerAuthError(PermissionError):
    """A reviewer is not authorised. Messages carry only ID, role and date."""


def _fields(exc: ValidationError) -> list[str]:
    return sorted({".".join(map(str, e["loc"])) or "registry" for e in exc.errors()})


def load_reviewers(path: Path = DEFAULT_REVIEWERS_PATH) -> ReviewerRegistry:
    """Load and validate the reviewer registry; fails closed on any problem."""
    try:
        raw = path.read_bytes()
    except OSError:
        raise ReviewerRegistryError("reviewer registry file cannot be read") from None
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError:
        raise ReviewerRegistryError("reviewer registry is not valid YAML") from None
    if not isinstance(data, dict):
        raise ReviewerRegistryError("reviewer registry must be a mapping")
    try:
        return ReviewerRegistry.model_validate(data)
    except ValidationError as exc:
        raise ReviewerRegistryError(
            f"reviewer registry failed validation at {_fields(exc)}"
        ) from None


def roles_on(registry: ReviewerRegistry, reviewer_id: str, *, on: date) -> frozenset[Role]:
    reviewer = registry.get(reviewer_id)
    return reviewer.roles_on(on) if reviewer is not None else frozenset()


def require_role(registry: ReviewerRegistry, reviewer_id: str, role: Role, *, on: date) -> Reviewer:
    """Return the reviewer if they hold ``role`` (or a role that includes it) on UTC day ``on``."""
    reviewer = registry.get(reviewer_id)
    if reviewer is None:
        raise ReviewerAuthError(f"unknown reviewer '{_safe(reviewer_id)}'")
    active = reviewer.roles_on(on)
    if not active:
        raise ReviewerAuthError(f"reviewer '{reviewer_id}' has no active role on {on}")
    if not active & _SATISFIES[role]:
        raise ReviewerAuthError(f"reviewer '{reviewer_id}' lacks role '{role}' on {on}")
    return reviewer


def _safe(value: str) -> str:
    """Echo an unknown ID only if it has the pseudonymous shape (it might be a name or email)."""
    return value if _ID_RE.fullmatch(value) else "<invalid id>"

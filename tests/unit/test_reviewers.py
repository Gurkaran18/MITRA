"""Reviewer identity and role authorisation (synthetic IDs only; no real reviewers)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from mitra.core.models.base import MitraModel
from mitra.ingestion.reviewers import (
    Reviewer,
    ReviewerAuthError,
    ReviewerRegistry,
    ReviewerRegistryError,
    Role,
    RoleGrant,
    SensitiveCriterion,
    load_reviewers,
    require_role,
    roles_on,
)

REPO = Path(__file__).resolve().parents[2]
ALL = [c.value for c in SensitiveCriterion]
D0 = date(2026, 12, 1)
D1 = date(2027, 1, 1)


def grant(
    role: str = "standard", granted: date = D0, revoked: date | None = None, **kw: Any
) -> dict[str, Any]:
    data: dict[str, Any] = {"role": role, "granted_on": granted.isoformat()}
    if revoked is not None:
        data["revoked_on"] = revoked.isoformat()
    if role == "sensitive":
        data["attestations"] = ALL
    data.update(kw)
    return data


def registry(*reviewers: dict[str, Any]) -> ReviewerRegistry:
    return ReviewerRegistry.model_validate({"schema_version": 1, "reviewers": list(reviewers)})


def reviewer(rid: str = "rev-90", *grants: dict[str, Any]) -> dict[str, Any]:
    return {"reviewer_id": rid, "grants": list(grants) or [grant()]}


def write(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "reviewers.yaml"
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data))
    return path


# ---------------- 1. models ----------------


class TestModels:
    def test_all_models_extend_mitra_model(self) -> None:
        for model in (RoleGrant, Reviewer, ReviewerRegistry):
            assert issubclass(model, MitraModel)

    @pytest.mark.parametrize(
        "data",
        [
            {"schema_version": 1, "reviewers": [], "owner": "x"},
            {"schema_version": 1, "reviewers": [{**reviewer(), "name": "Alex"}]},
            {"schema_version": 1, "reviewers": [{**reviewer(), "email": "a@b.example"}]},
            {"schema_version": 1, "reviewers": [reviewer("rev-90", {**grant(), "employer": "X"})]},
        ],
    )
    def test_extra_fields_rejected(self, data: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            ReviewerRegistry.model_validate(data)

    @pytest.mark.parametrize(
        "rid", ["rev-1", "rev-12345", "alice", "a@b.example", "REV-01", "rev_01", " rev-01x", ""]
    )
    def test_reviewer_id_pattern(self, rid: str) -> None:
        with pytest.raises(ValidationError):
            registry(reviewer(rid))

    @pytest.mark.parametrize("rid", ["rev-01", "rev-9999"])
    def test_valid_ids(self, rid: str) -> None:
        assert registry(reviewer(rid)).get(rid) is not None

    def test_frozen(self) -> None:
        reg = registry(reviewer())
        with pytest.raises(ValidationError):
            reg.reviewers[0].reviewer_id = "rev-91"  # type: ignore[misc]

    def test_reviewer_needs_a_grant(self) -> None:
        with pytest.raises(ValidationError):
            registry({"reviewer_id": "rev-90", "grants": []})

    def test_schema_version(self) -> None:
        with pytest.raises(ValidationError):
            ReviewerRegistry.model_validate({"schema_version": 2, "reviewers": []})


# ---------------- 2-3. attestations ----------------


class TestAttestations:
    def test_sensitive_with_all_four(self) -> None:
        assert set(RoleGrant.model_validate(grant("sensitive")).attestations) == set(
            SensitiveCriterion
        )

    @pytest.mark.parametrize("missing", ALL)
    def test_sensitive_missing_one(self, missing: str) -> None:
        with pytest.raises(ValidationError, match="all four"):
            RoleGrant.model_validate(
                grant("sensitive", attestations=[c for c in ALL if c != missing])
            )

    def test_sensitive_without_attestations(self) -> None:
        with pytest.raises(ValidationError, match="all four"):
            RoleGrant.model_validate(grant("sensitive", attestations=[]))

    def test_sensitive_duplicate_attestation(self) -> None:
        with pytest.raises(ValidationError, match="repeats"):
            RoleGrant.model_validate(grant("sensitive", attestations=[*ALL, ALL[0]]))

    def test_unknown_attestation(self) -> None:
        with pytest.raises(ValidationError):
            RoleGrant.model_validate(grant("sensitive", attestations=[*ALL[:3], "has_degree"]))

    @pytest.mark.parametrize("attestations", [ALL, ALL[:1]])
    def test_standard_cannot_carry_attestations(self, attestations: list[str]) -> None:
        with pytest.raises(ValidationError, match="no attestations"):
            RoleGrant.model_validate(grant("standard", attestations=attestations))

    def test_unknown_role(self) -> None:
        with pytest.raises(ValidationError):
            RoleGrant.model_validate(grant("admin"))


# ---------------- 4. hierarchy ----------------


class TestHierarchy:
    def test_sensitive_inherits_standard(self) -> None:
        reg = registry(reviewer("rev-90", grant("sensitive")))
        assert require_role(reg, "rev-90", Role.STANDARD, on=D0).reviewer_id == "rev-90"
        assert require_role(reg, "rev-90", Role.SENSITIVE, on=D0).reviewer_id == "rev-90"

    def test_standard_cannot_act_as_sensitive(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard")))
        require_role(reg, "rev-90", Role.STANDARD, on=D0)
        with pytest.raises(ReviewerAuthError, match="lacks role 'sensitive'"):
            require_role(reg, "rev-90", Role.SENSITIVE, on=D0)

    def test_both_roles_concurrently(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard"), grant("sensitive")))
        assert roles_on(reg, "rev-90", on=D0) == {Role.STANDARD, Role.SENSITIVE}


# ---------------- 5. date boundaries [granted_on, revoked_on) ----------------


class TestDateBoundaries:
    REG = registry(reviewer("rev-90", grant("sensitive", D0, D1)))

    @pytest.mark.parametrize(
        ("day", "active"),
        [
            (date(2026, 11, 30), False),  # day before grant
            (D0, True),  # grant day is inclusive
            (date(2026, 12, 31), True),  # last day before revocation
            (D1, False),  # revocation day is exclusive
            (date(2027, 6, 1), False),
        ],
    )
    def test_half_open_interval(self, day: date, active: bool) -> None:
        assert (roles_on(self.REG, "rev-90", on=day) == {Role.SENSITIVE}) is active
        if active:
            require_role(self.REG, "rev-90", Role.SENSITIVE, on=day)
        else:
            with pytest.raises(ReviewerAuthError, match="no active role"):
                require_role(self.REG, "rev-90", Role.SENSITIVE, on=day)

    def test_open_ended_grant(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard", D0)))
        require_role(reg, "rev-90", Role.STANDARD, on=date(2100, 1, 1))

    @pytest.mark.parametrize("revoked", [D0, date(2026, 11, 30)])
    def test_revocation_must_be_after_grant(self, revoked: date) -> None:
        with pytest.raises(ValidationError, match="after granted_on"):
            RoleGrant.model_validate(grant("standard", D0, revoked))

    def test_dates_must_be_calendar_dates(self) -> None:
        with pytest.raises(ValidationError):
            RoleGrant.model_validate({"role": "standard", "granted_on": "2026-12-01T10:00:00Z"})


# ---------------- 6-7. overlap and re-grant ----------------


class TestOverlapAndRegrant:
    @pytest.mark.parametrize(
        "second",
        [
            grant("standard", date(2026, 12, 15)),  # inside an open grant
            grant("standard", date(2026, 11, 1), date(2026, 12, 2)),  # overlaps the start
            grant("standard", D0, D1),  # identical start
        ],
    )
    def test_same_role_overlap_rejected(self, second: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="overlapping"):
            registry(reviewer("rev-90", grant("standard", D0), second))

    def test_closed_grants_overlapping_rejected(self) -> None:
        with pytest.raises(ValidationError, match="overlapping"):
            registry(
                reviewer(
                    "rev-90",
                    grant("standard", D0, date(2026, 12, 20)),
                    grant("standard", date(2026, 12, 19), D1),
                )
            )

    def test_regrant_after_revocation(self) -> None:
        later = date(2027, 3, 1)
        reg = registry(reviewer("rev-90", grant("sensitive", D0, D1), grant("sensitive", later)))
        assert roles_on(reg, "rev-90", on=date(2026, 12, 15)) == {Role.SENSITIVE}
        assert roles_on(reg, "rev-90", on=date(2027, 2, 1)) == frozenset()  # gap
        assert roles_on(reg, "rev-90", on=later) == {Role.SENSITIVE}
        assert len(reg.reviewers[0].grants) == 2  # history preserved

    def test_regrant_starting_on_revocation_day(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard", D0, D1), grant("standard", D1)))
        assert roles_on(reg, "rev-90", on=D1) == {Role.STANDARD}

    def test_different_roles_may_overlap(self) -> None:
        registry(reviewer("rev-90", grant("standard", D0), grant("sensitive", D0)))


# ---------------- 8-9. empty registry and fail-closed loading ----------------


class TestLoadingAndFailClosed:
    def test_empty_registry_loads_and_authorises_nobody(self, tmp_path: Path) -> None:
        reg = load_reviewers(write(tmp_path, {"schema_version": 1, "reviewers": []}))
        assert reg.reviewers == ()
        for role in Role:
            with pytest.raises(ReviewerAuthError, match="unknown reviewer"):
                require_role(reg, "rev-01", role, on=D0)

    def test_valid_file(self, tmp_path: Path) -> None:
        data = {"schema_version": 1, "reviewers": [reviewer("rev-90", grant("sensitive"))]}
        reg = load_reviewers(write(tmp_path, data))
        require_role(reg, "rev-90", Role.SENSITIVE, on=D0)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ReviewerRegistryError, match="cannot be read"):
            load_reviewers(tmp_path / "absent.yaml")

    @pytest.mark.parametrize("text", ["reviewers: [unclosed", "a: b: c", "\t- x"])
    def test_malformed_yaml(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(ReviewerRegistryError, match="not valid YAML"):
            load_reviewers(write(tmp_path, text))

    @pytest.mark.parametrize("text", ["", "- rev-01\n", "just text\n"])
    def test_not_a_mapping(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(ReviewerRegistryError, match="mapping"):
            load_reviewers(write(tmp_path, text))

    @pytest.mark.parametrize(
        "data",
        [
            {"reviewers": []},  # no schema_version
            {"schema_version": 1, "reviewers": [{"reviewer_id": "rev-90"}]},
            {"schema_version": 1, "reviewers": [reviewer("Alex Example")]},
            {"schema_version": 1, "reviewers": [reviewer(), reviewer()]},  # duplicate ID
        ],
    )
    def test_invalid_schema(self, tmp_path: Path, data: dict[str, Any]) -> None:
        with pytest.raises(ReviewerRegistryError, match="failed validation"):
            load_reviewers(write(tmp_path, data))

    def test_unknown_id(self) -> None:
        with pytest.raises(ReviewerAuthError, match="unknown reviewer 'rev-91'"):
            require_role(registry(reviewer()), "rev-91", Role.STANDARD, on=D0)

    def test_inactive_grant(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard", D0, D1)))
        with pytest.raises(ReviewerAuthError, match="no active role"):
            require_role(reg, "rev-90", Role.STANDARD, on=D1)

    def test_not_yet_effective(self) -> None:
        reg = registry(reviewer("rev-90", grant("sensitive", D1)))
        with pytest.raises(ReviewerAuthError, match="no active role"):
            require_role(reg, "rev-90", Role.SENSITIVE, on=D0)

    def test_insufficient_role(self) -> None:
        with pytest.raises(ReviewerAuthError, match="lacks role"):
            require_role(registry(reviewer()), "rev-90", Role.SENSITIVE, on=D0)

    def test_revoked_sensitive_with_active_standard(self) -> None:
        reg = registry(reviewer("rev-90", grant("standard", D0), grant("sensitive", D0, D1)))
        require_role(reg, "rev-90", Role.STANDARD, on=D1)
        with pytest.raises(ReviewerAuthError, match="lacks role"):
            require_role(reg, "rev-90", Role.SENSITIVE, on=D1)


# ---------------- 10. no personal information in errors ----------------


class TestNoPersonalInformation:
    @pytest.mark.parametrize("rid", ["Alex Example", "alex@example.org", "+1 555 0100"])
    def test_unknown_non_pseudonymous_id_not_echoed(self, rid: str) -> None:
        with pytest.raises(ReviewerAuthError) as info:
            require_role(registry(reviewer()), rid, Role.STANDARD, on=D0)
        assert rid not in str(info.value)
        assert "<invalid id>" in str(info.value)

    def test_load_errors_do_not_echo_content(self, tmp_path: Path) -> None:
        data = {
            "schema_version": 1,
            "reviewers": [{**reviewer(), "name": "Alex Example", "email": "alex@example.org"}],
        }
        with pytest.raises(ReviewerRegistryError) as info:
            load_reviewers(write(tmp_path, data))
        message = str(info.value)
        assert "Alex" not in message
        assert "example.org" not in message
        assert info.value.__cause__ is None
        assert info.value.__suppress_context__

    def test_yaml_error_does_not_echo_content(self, tmp_path: Path) -> None:
        with pytest.raises(ReviewerRegistryError) as info:
            load_reviewers(write(tmp_path, "reviewers: [Alex Example, {"))
        assert "Alex" not in str(info.value)


# ---------------- 11. IDs stay reserved ----------------


class TestReservedIds:
    def test_fully_revoked_reviewer_stays_listed_and_unauthorised(self) -> None:
        reg = registry(reviewer("rev-90", grant("sensitive", D0, D1)))
        assert reg.get("rev-90") is not None
        assert roles_on(reg, "rev-90", on=date(2030, 1, 1)) == frozenset()

    def test_revoked_id_cannot_be_reused_by_new_entry(self) -> None:
        with pytest.raises(ValidationError, match="never reused"):
            registry(
                reviewer("rev-90", grant("standard", D0, D1)),
                reviewer("rev-90", grant("standard", D1)),
            )


# ---------------- committed file ----------------


class TestCommittedRegistry:
    def test_committed_file_is_empty_and_valid(self) -> None:
        reg = load_reviewers(REPO / "data" / "reviewers.yaml")
        assert reg.schema_version == 1
        assert reg.reviewers == ()  # A1: no real or placeholder reviewer

"""Rule-author records, log/head integrity and the independence gate (synthetic IDs only)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mitra.ingestion import checkpointed_log as cl
from mitra.ingestion import rule_authorship as ra
from mitra.ingestion.audit_log import append_record, read_log
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.review_events import RevealEvent, ReviewEvent, derive_review_state
from mitra.ingestion.reviewers import (
    Contributor,
    ReviewerRegistry,
    SensitiveCriterion,
    load_reviewers,
)
from mitra.ingestion.rule_authorship import (
    AI_CONTRIBUTION_TEXT,
    AuthorshipError,
    AuthorshipEvent,
    append_authorship,
    authorship_status,
    evaluate_source,
    init_authorship,
    load_authorship,
    read_head,
    resolve_pending,
    status_for,
)

REPO = Path(__file__).resolve().parents[2]
T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
SRC = "example-source"
V1, V2 = "1" * 64, "2" * 64
ALL = [c.value for c in SensitiveCriterion]


def registry() -> ReviewerRegistry:
    sens = {"role": "sensitive", "granted_on": "2026-12-01", "attestations": ALL}
    return ReviewerRegistry.model_validate(
        {
            "schema_version": 1,
            "reviewers": [
                {"reviewer_id": "rev-01", "grants": [sens]},  # author AND sensitive reviewer
                {"reviewer_id": "rev-20", "grants": [sens]},
                {"reviewer_id": "rev-21", "grants": [sens]},
            ],
            "contributors": [
                {"contributor_id": "rev-01", "kind": "human"},
                {"contributor_id": "rev-02", "kind": "human"},
                {"contributor_id": "rev-03", "kind": "human"},
                {"contributor_id": "ai-01", "kind": "ai"},
            ],
        }
    )


REG = registry()


def ev(minute: int = 0, **over: Any) -> AuthorshipEvent:
    data: dict[str, Any] = {
        "source_id": SRC,
        "rules_sha256": V1,
        "rules_version": "1.0.0",
        "authors": ["rev-01", "ai-01"],
        "attested_by": "rev-01",
        "statement": "Synthetic attestation: drafted and approved these boundaries.",
        "ai_contribution": AI_CONTRIBUTION_TEXT,
        "attested_at": T0 + timedelta(minutes=minute),
    }
    data.update(over)
    if not any(a.startswith("ai-") for a in data["authors"]) and "ai_contribution" not in over:
        data["ai_contribution"] = None
    return AuthorshipEvent.model_validate(data)


def evaluate(*events: AuthorshipEvent) -> ra.SourceAuthorship:
    return evaluate_source(SRC, list(enumerate(events, start=1)), REG)


def section(state: str = "quarantined", rules_sha: str = V1) -> ExtractedSection:
    text = "Placeholder passage for authorship tests with enough words to be useful."
    flags = {"sensitive_terms": ["self-harm"]} if state == "quarantined" else {}
    return ExtractedSection.model_validate(
        {
            "section_id": f"{SRC}#intro",
            "source_id": SRC,
            "source_sha256": "a" * 64,
            "licence_type": "public_domain_us_gov",
            "title": "Intro",
            "text": text,
            "order": 1,
            "locator": {"kind": "html", "heading_id": "p", "heading_text": "I", "css_path": "main"},
            "citation": {
                "publisher": "Example",
                "title": "Example",
                "url": "https://www.example.gov/",
                "final_url": "https://www.example.gov/",
                "attribution": "Source: Example.",
            },
            "rules": {
                "rules_version": "1.0.0",
                "rules_sha256": rules_sha,
                "extractor_version": "1.0.0",
            },
            "text_sha256": compute_text_fingerprint(text),
            "state": state,
            "flags": flags,
        }
    )


# ---------------- contributors and record schema ----------------


class TestSchemas:
    def test_contributor_kind_must_match_prefix(self) -> None:
        Contributor.model_validate({"contributor_id": "ai-01", "kind": "ai"})
        with pytest.raises(ValidationError, match="prefix"):
            Contributor.model_validate({"contributor_id": "ai-01", "kind": "human"})
        with pytest.raises(ValidationError, match="prefix"):
            Contributor.model_validate({"contributor_id": "rev-01", "kind": "ai"})

    @pytest.mark.parametrize("cid", ["alice", "ai-1", "bot-01", "rev_01"])
    def test_contributor_id_pattern(self, cid: str) -> None:
        with pytest.raises(ValidationError):
            Contributor.model_validate({"contributor_id": cid, "kind": "human"})

    def test_contributor_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Contributor.model_validate({"contributor_id": "rev-01", "kind": "human", "name": "X"})

    def test_duplicate_contributors(self) -> None:
        with pytest.raises(ValidationError, match="duplicate contributor"):
            ReviewerRegistry.model_validate(
                {
                    "schema_version": 1,
                    "contributors": [
                        {"contributor_id": "rev-01", "kind": "human"},
                        {"contributor_id": "rev-01", "kind": "human"},
                    ],
                }
            )

    def test_ai_cannot_attest(self) -> None:
        with pytest.raises(ValidationError):
            ev(attested_by="ai-01")

    def test_ai_contribution_required_iff_ai_listed(self) -> None:
        with pytest.raises(ValidationError, match="ai_contribution"):
            ev(ai_contribution=None)
        with pytest.raises(ValidationError, match="ai_contribution"):
            ev(authors=["rev-01"], ai_contribution=AI_CONTRIBUTION_TEXT)
        with pytest.raises(ValidationError):
            ev(ai_contribution="AI is the legal author of this file.")

    @pytest.mark.parametrize(
        "over",
        [
            {"authors": []},
            {"authors": ["rev-01", "rev-01"]},
            {"justification": "Removing a mistaken author entry."},  # not a correction
            {"supersedes_seq": 0},
            {"attested_at": datetime(2026, 12, 2, 9, 0)},
            {"attested_at": datetime(2026, 12, 2, 9, 0, tzinfo=timezone(timedelta(hours=1)))},
            {"statement": "short"},
            {"rules_sha256": "x"},
            {"extra": 1},
        ],
    )
    def test_invalid_records(self, over: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            ev(**over)


# ---------------- evaluation rules (A-E) ----------------


class TestEvaluation:
    def test_first_record_self_declared(self) -> None:
        result = evaluate(ev())
        assert result.valid
        assert result.authors == {"rev-01", "ai-01"}

    def test_first_record_not_self_declared(self) -> None:
        result = evaluate(ev(authors=["rev-02"], attested_by="rev-01"))
        assert (result.valid, result.reason) == (False, "first_record_not_self_declared")

    def test_new_version_union(self) -> None:
        result = evaluate(ev(), ev(1, rules_sha256=V2, rules_version="1.0.1", authors=["rev-02"]))
        assert result.valid
        assert result.authors == {"rev-01", "ai-01", "rev-02"}

    def test_new_author_cannot_self_add(self) -> None:
        result = evaluate(ev(), ev(1, rules_sha256=V2, authors=["rev-02"], attested_by="rev-02"))
        assert result.reason == "attester_not_existing_author"

    def test_competing_records_same_version(self) -> None:
        result = evaluate(ev(), ev(1, authors=["rev-01"]))
        assert (result.valid, result.reason) == (False, "competing_record")
        assert result.authors == frozenset()

    def test_correction_adds_author(self) -> None:
        result = evaluate(ev(), ev(1, authors=["rev-01", "ai-01", "rev-02"], supersedes_seq=1))
        assert result.authors == {"rev-01", "ai-01", "rev-02"}
        assert list(result.records) == [2]  # replaced record no longer valid

    def test_correction_removes_author_with_justification(self) -> None:
        first = ev(authors=["rev-01", "rev-02"], ai_contribution=None)
        fix = ev(
            1,
            authors=["rev-01"],
            supersedes_seq=1,
            justification="rev-02 was listed by mistake; they did not edit this file.",
        )
        assert evaluate(first, fix).authors == {"rev-01"}

    def test_removal_needs_justification(self) -> None:
        first = ev(authors=["rev-01", "rev-02"], ai_contribution=None)
        assert evaluate(first, ev(1, authors=["rev-01"], supersedes_seq=1)).reason == (
            "removal_needs_justification"
        )

    def test_attester_cannot_remove_self(self) -> None:
        first = ev(authors=["rev-01", "rev-02"], ai_contribution=None)
        fix = ev(
            1,
            authors=["rev-02"],
            attested_by="rev-01",
            supersedes_seq=1,
            justification="Removing myself from this record entirely.",
        )
        assert evaluate(first, fix).reason == "attester_removes_self"

    def test_removed_author_still_counts_while_another_record_lists_them(self) -> None:
        v1 = ev(authors=["rev-01", "rev-02"], ai_contribution=None)
        v2 = ev(1, rules_sha256=V2, authors=["rev-02"], attested_by="rev-01")
        fix_v1 = ev(
            2,
            authors=["rev-01"],
            supersedes_seq=1,
            justification="rev-02 did not edit version one of the rules.",
        )
        assert "rev-02" in evaluate(v1, v2, fix_v1).authors

    def test_justification_without_removal(self) -> None:
        fix = ev(1, supersedes_seq=1, justification="Nothing removed but text given.")
        assert evaluate(ev(), fix).reason == "justification_without_removal"

    def test_competing_corrections_invalidate_source(self) -> None:
        a = ev(1, authors=["rev-01", "ai-01", "rev-02"], supersedes_seq=1)
        b = ev(2, authors=["rev-01", "ai-01", "rev-03"], supersedes_seq=1)
        result = evaluate(ev(), a, b)
        assert (result.valid, result.reason) == (False, "correction_target_not_valid")

    def test_correction_must_match_rules_hash(self) -> None:
        assert evaluate(ev(), ev(1, rules_sha256=V2, supersedes_seq=1)).reason == (
            "correction_hash_mismatch"
        )

    def test_correction_must_target_earlier_record(self) -> None:
        assert evaluate(ev(), ev(1, supersedes_seq=2)).reason == "correction_target_not_earlier"

    def test_correction_of_other_source_record(self) -> None:
        other = ev(source_id="other-source")
        result = evaluate_source(SRC, [(1, other), (2, ev(1)), (3, ev(2, supersedes_seq=1))], REG)
        assert result.reason == "correction_target_not_valid"

    def test_correction_by_non_author(self) -> None:
        fix = ev(
            1,
            authors=["rev-01"],
            ai_contribution=None,
            supersedes_seq=1,
            attested_by="rev-03",
            justification="Removing the AI contribution entry here.",
        )
        assert evaluate(ev(), fix).reason == "attester_not_existing_author"

    def test_unknown_contributor(self) -> None:
        assert evaluate(ev(authors=["rev-01", "rev-77"], ai_contribution=None)).reason == (
            "unknown_contributor"
        )

    def test_attester_must_be_registered_human_contributor(self) -> None:
        reg = ReviewerRegistry.model_validate(
            {"schema_version": 1, "contributors": [{"contributor_id": "ai-01", "kind": "ai"}]}
        )
        result = evaluate_source(SRC, [(1, ev(authors=["ai-01"]))], reg)
        assert result.reason == "attester_not_human_contributor"

    def test_out_of_order_sequence(self) -> None:
        assert evaluate_source(SRC, [(2, ev()), (1, ev(1))], REG).reason == "sequence_order"

    def test_latest_record_never_wins_a_conflict(self) -> None:
        later = ev(5, authors=["rev-01"], ai_contribution=None)
        assert not evaluate(ev(), later).valid


class TestStatusFor:
    def test_established(self) -> None:
        status = status_for(section(), [(1, ev())], REG)
        assert status.established
        assert status.authors == {"rev-01", "ai-01"}

    def test_no_record_for_current_version(self) -> None:
        status = status_for(section(rules_sha=V2), [(1, ev())], REG)
        assert (status.established, status.reason) == (False, "no_record_for_rules_version")

    def test_invalid_source(self) -> None:
        status = status_for(
            section(), [(1, ev()), (2, ev(1, authors=["rev-01"], ai_contribution=None))], REG
        )
        assert (status.established, status.authors) == (False, frozenset())

    def test_union_applies_to_current_version(self) -> None:
        events = [(1, ev()), (2, ev(1, rules_sha256=V2, authors=["rev-02"], ai_contribution=None))]
        assert status_for(section(rules_sha=V2), events, REG).authors == {
            "rev-01",
            "ai-01",
            "rev-02",
        }


# ---------------- log + head ----------------


def paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "rule_authorship.jsonl", tmp_path / "rule_authorship.head.json"


def started(tmp_path: Path, *events: AuthorshipEvent) -> tuple[Path, Path]:
    log, head = paths(tmp_path)
    init_authorship(log, head)
    for event in events:
        append_authorship(log, head, event, REG)
    return log, head


class TestLogAndHead:
    def test_init_and_round_trip(self, tmp_path: Path) -> None:
        log, head = started(
            tmp_path, ev(), ev(1, rules_sha256=V2, authors=["rev-02"], ai_contribution=None)
        )
        loaded = load_authorship(log, head)
        assert [s for s, _ in loaded] == [1, 2]
        assert read_head(head).count == 2
        assert read_head(head).pending is None

    def test_init_refuses_existing(self, tmp_path: Path) -> None:
        log, head = started(tmp_path)
        with pytest.raises(AuthorshipError, match="head_exists"):
            init_authorship(log, head)
        head.unlink()
        with pytest.raises(AuthorshipError, match="log_exists"):
            init_authorship(log, head)

    def test_missing_head_never_rebuilt(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        head.unlink()
        for call in (lambda: load_authorship(log, head), lambda: resolve_pending(log, head)):
            with pytest.raises(AuthorshipError, match="missing_head"):
                call()
        with pytest.raises(AuthorshipError, match="missing_head"):
            append_authorship(log, head, ev(1, rules_sha256=V2), REG)
        assert not head.exists()

    def test_missing_log(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        log.unlink()
        with pytest.raises(AuthorshipError, match="missing_log"):
            load_authorship(log, head)

    def test_log_appended_behind_heads_back(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        record_type, payload, when = ra.to_payload(ev(1, rules_sha256=V2))
        append_record(log, record_type, payload, recorded_at=when)  # bypasses the head
        with pytest.raises(AuthorshipError, match="head_mismatch"):
            load_authorship(log, head)

    def test_tail_record_deleted(self, tmp_path: Path) -> None:
        log, head = started(
            tmp_path, ev(), ev(1, rules_sha256=V2, authors=["rev-02"], ai_contribution=None)
        )
        log.write_bytes(b"".join(line + b"\n" for line in log.read_bytes().split(b"\n")[:1]))
        with pytest.raises(AuthorshipError, match="log_invalid"):
            load_authorship(log, head)

    def test_tampered_log(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        log.write_bytes(log.read_bytes().replace(b"rev-01", b"rev-03", 1))
        with pytest.raises(AuthorshipError, match="log_invalid"):
            load_authorship(log, head)

    @pytest.mark.parametrize("content", [b"", b"{}", b"not json", b'{"count": 0}'])
    def test_invalid_head(self, tmp_path: Path, content: bytes) -> None:
        log, head = started(tmp_path)
        head.write_bytes(content)
        with pytest.raises(AuthorshipError, match="invalid_head"):
            load_authorship(log, head)

    def test_non_canonical_head(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        data = json.loads(head.read_bytes())
        head.write_text(json.dumps(data))  # same values, different encoding
        with pytest.raises(AuthorshipError, match="invalid_head"):
            load_authorship(log, head)

    def test_head_edited_to_match_fewer_records(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        before = head.read_bytes()
        started_two = ev(1, rules_sha256=V2, authors=["rev-02"], ai_contribution=None)
        append_authorship(log, head, started_two, REG)
        head.write_bytes(before)  # head rolled back, log keeps 2 records
        with pytest.raises(AuthorshipError, match="head_mismatch"):
            load_authorship(log, head)

    def test_append_refuses_invalid_history_and_invalid_record(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        before = (log.read_bytes(), head.read_bytes())
        with pytest.raises(AuthorshipError, match="competing_record"):
            append_authorship(log, head, ev(1, authors=["rev-01"], ai_contribution=None), REG)
        with pytest.raises(AuthorshipError, match="out_of_order"):
            append_authorship(log, head, ev(-1, rules_sha256=V2), REG)
        assert (log.read_bytes(), head.read_bytes()) == before

    def test_errors_never_contain_statement_text(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        with pytest.raises(AuthorshipError) as info:
            append_authorship(log, head, ev(1, authors=["rev-01"], ai_contribution=None), REG)
        assert "Synthetic attestation" not in str(info.value)


class TestCrashRecovery:
    def test_crash_after_intent_before_append(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log, head = started(tmp_path, ev())

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise OSError("simulated crash")

        monkeypatch.setattr(cl, "append_record", boom)
        with pytest.raises(OSError, match="simulated"):
            append_authorship(log, head, ev(1, rules_sha256=V2), REG)
        monkeypatch.undo()
        assert read_head(head).pending is not None
        with pytest.raises(AuthorshipError, match="pending_write"):
            load_authorship(log, head)
        with pytest.raises(AuthorshipError, match="pending_write"):
            append_authorship(log, head, ev(2, rules_sha256=V2), REG)
        assert resolve_pending(log, head) == "cleared"
        assert len(load_authorship(log, head)) == 1

    def test_crash_after_append_before_commit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log, head = started(tmp_path, ev())
        real = cl.atomic_write
        calls = {"n": 0}

        def second_write_fails(path: Path, content: bytes) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated crash")
            real(path, content)

        monkeypatch.setattr(cl, "atomic_write", second_write_fails)
        with pytest.raises(OSError, match="simulated"):
            append_authorship(log, head, ev(1, rules_sha256=V2), REG)
        monkeypatch.undo()
        assert len(read_log(log)) == 2  # record landed
        with pytest.raises(AuthorshipError, match="pending_write"):
            load_authorship(log, head)
        assert resolve_pending(log, head) == "finalised"
        assert len(load_authorship(log, head)) == 2

    def test_resolve_refuses_unrelated_log_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log, head = started(tmp_path, ev())
        monkeypatch.setattr(
            cl, "append_record", lambda *a, **k: (_ for _ in ()).throw(OSError("simulated crash"))
        )
        with pytest.raises(OSError, match="simulated"):
            append_authorship(log, head, ev(1, rules_sha256=V2), REG)
        monkeypatch.undo()
        record_type, payload, when = ra.to_payload(
            ev(1, rules_sha256=V2, authors=["rev-01"], ai_contribution=None)
        )
        append_record(
            log, record_type, payload, recorded_at=when
        )  # a different record than intended
        with pytest.raises(AuthorshipError, match="head_mismatch"):
            resolve_pending(log, head)
        assert read_head(head).pending is not None  # still blocked

    def test_resolve_with_nothing_pending(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        with pytest.raises(AuthorshipError, match="nothing_pending"):
            resolve_pending(log, head)


# ---------------- fail-closed wrapper and independence integration ----------------


def reveal(sec: ExtractedSection, rid: str, minute: int) -> RevealEvent:
    return RevealEvent.model_validate(
        {
            "section_id": sec.section_id,
            "text_sha256": sec.text_sha256,
            "source_sha256": sec.source_sha256,
            "rules_sha256": sec.rules.rules_sha256,
            "extractor_version": sec.rules.extractor_version,
            "reviewer_id": rid,
            "revealed_at": T0 + timedelta(minutes=minute),
        }
    )


def approve(sec: ExtractedSection, rid: str, minute: int) -> ReviewEvent:
    return ReviewEvent.model_validate(
        {
            "section_id": sec.section_id,
            "text_sha256": sec.text_sha256,
            "source_sha256": sec.source_sha256,
            "rules_sha256": sec.rules.rules_sha256,
            "extractor_version": sec.rules.extractor_version,
            "reviewer_id": rid,
            "decision": "approve",
            "review_type": "sensitive",
            "reasons": ["self-harm"],
            "note": f"Independent sensitive assessment by {rid}: general guidance only.",
            "reviewed_at": T0 + timedelta(minutes=minute),
        }
    )


class TestIntegration:
    def test_wrapper_fails_closed_on_log_problems(self, tmp_path: Path) -> None:
        log, head = paths(tmp_path)
        status = authorship_status(section(), log, head, REG)
        assert (status.established, status.reason) == (False, "missing_log")
        assert list(tmp_path.iterdir()) == []  # nothing created, not even a lock file

    def test_end_to_end_non_author_approvals(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        sec = section()
        auth = authorship_status(sec, log, head, REG)
        events = [
            reveal(sec, "rev-20", 1),
            approve(sec, "rev-20", 2),
            reveal(sec, "rev-21", 3),
            approve(sec, "rev-21", 4),
        ]
        assert derive_review_state(sec, events, REG, authorship=auth).indexable

    def test_author_who_is_also_reviewer_cannot_count(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        sec = section()
        auth = authorship_status(sec, log, head, REG)
        events = [
            reveal(sec, "rev-01", 1),
            approve(sec, "rev-01", 2),
            reveal(sec, "rev-20", 3),
            approve(sec, "rev-20", 4),
        ]
        status = derive_review_state(sec, events, REG, authorship=auth)
        assert status.approvals == ("rev-20",)
        assert not status.indexable

    def test_rule_change_blocks_until_new_record(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        sec = section(rules_sha=V2)
        events = [
            reveal(sec, "rev-20", 1),
            approve(sec, "rev-20", 2),
            reveal(sec, "rev-21", 3),
            approve(sec, "rev-21", 4),
        ]
        assert not derive_review_state(
            sec, events, REG, authorship=authorship_status(sec, log, head, REG)
        ).indexable
        append_authorship(log, head, ev(9, rules_sha256=V2, rules_version="1.0.1"), REG)
        assert derive_review_state(
            sec, events, REG, authorship=authorship_status(sec, log, head, REG)
        ).indexable

    def test_later_added_author_stops_counting(self, tmp_path: Path) -> None:
        log, head = started(tmp_path, ev())
        sec = section()
        events = [
            reveal(sec, "rev-20", 1),
            approve(sec, "rev-20", 2),
            reveal(sec, "rev-21", 3),
            approve(sec, "rev-21", 4),
        ]
        reg = ReviewerRegistry.model_validate(
            {
                **REG.model_dump(mode="json"),
                "contributors": [
                    *REG.model_dump(mode="json")["contributors"],
                    {"contributor_id": "rev-20", "kind": "human"},
                ],
            }
        )
        append_authorship(
            log, head, ev(9, authors=["rev-01", "ai-01", "rev-20"], supersedes_seq=1), reg
        )
        status = derive_review_state(
            sec, events, reg, authorship=authorship_status(sec, log, head, reg)
        )
        assert status.approvals == ("rev-21",)
        assert status.state is SectionState.QUARANTINED

    def test_standard_sections_unaffected(self, tmp_path: Path) -> None:
        sec = section(state="extracted")
        event = ReviewEvent.model_validate(
            {
                **approve(sec, "rev-01", 1).model_dump(),
                "review_type": "standard",
                "reasons": [],
            }
        )
        assert derive_review_state(sec, [event], REG).indexable


def test_committed_reviewers_file_has_only_approved_contributors() -> None:
    reg = load_reviewers(REPO / "data" / "reviewers.yaml")
    assert [(c.contributor_id, c.kind.value) for c in reg.contributors] == [
        ("rev-01", "human"),
        ("ai-01", "ai"),
    ]
    assert reg.reviewers == ()  # rev-01 holds no reviewer role


def test_real_authorship_log_verifies_and_covers_six_rule_files() -> None:
    """The approved initial records: six self-declarations by rev-01 with ai-01, chain intact."""
    processed = REPO / "data" / "processed"
    events = load_authorship(
        processed / "rule_authorship.jsonl", processed / "rule_authorship.head.json"
    )
    assert [s for s, _ in events] == [1, 2, 3, 4, 5, 6]
    reg = load_reviewers(REPO / "data" / "reviewers.yaml")
    for _, event in events:
        rules_file = REPO / "data" / "extraction_rules" / f"{event.source_id}.yaml"
        assert event.rules_sha256 == hashlib.sha256(rules_file.read_bytes()).hexdigest()
        assert event.authors == ("rev-01", "ai-01")
        assert event.attested_by == "rev-01"
        assert event.supersedes_seq is None
        assert evaluate_source(event.source_id, events, reg).valid

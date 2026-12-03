"""End-to-end review CLI tests on synthetic sections, reviewers and logs (temporary repos only)."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from mitra.ingestion import audit_log
from mitra.ingestion import checkpointed_log as cl
from mitra.ingestion.document_model import ExtractedSection, compute_text_fingerprint
from mitra.ingestion.extraction_rules import ExtractionRuleSet, LoadedRules
from mitra.ingestion.review_cli import Bundle, Env, Paths, authorship_preview, run
from mitra.ingestion.reviewers import SensitiveCriterion, load_reviewers
from mitra.ingestion.rule_authorship import (
    AI_CONTRIBUTION_TEXT,
    AuthorshipEvent,
    append_authorship,
    init_authorship,
)

REPO = Path(__file__).resolve().parents[2]
SRC = "syn-source"
RULES_SHA = "b" * 64
INTRO_TEXT = "Placeholder intro passage about pacing a gentle walk across several easy short steps."
SAFE_TEXT = (
    "QUARANTINED-PLACEHOLDER passage mentioning self-harm in a placeholder sentence for tests."
)
ALL = [c.value for c in SensitiveCriterion]
T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


def make_section(rule_id: str, text: str, order: int, quarantined: bool) -> ExtractedSection:
    return ExtractedSection.model_validate(
        {
            "section_id": f"{SRC}#{rule_id}",
            "source_id": SRC,
            "source_sha256": "a" * 64,
            "licence_type": "public_domain_us_gov",
            "title": f"{rule_id.title()} heading",
            "text": text,
            "order": order,
            "locator": {
                "kind": "html",
                "heading_id": rule_id,
                "heading_text": rule_id,
                "css_path": "main",
            },
            "citation": {
                "publisher": "Placeholder Agency",
                "title": "Placeholder Page",
                "url": "https://www.example.gov/page",
                "final_url": "https://www.example.gov/page",
                "attribution": "Source: Placeholder Agency.",
            },
            "rules": {
                "rules_version": "1.0.0",
                "rules_sha256": RULES_SHA,
                "extractor_version": "1.0.0",
            },
            "text_sha256": compute_text_fingerprint(text),
            "state": "quarantined" if quarantined else "extracted",
            "flags": {"sensitive_terms": ["self-harm"]} if quarantined else {},
        }
    )


def rules() -> LoadedRules:
    rule = {
        "kind": "html_section",
        "root": "main",
        "heading": {"level": 2, "id": "x", "text": "X"},
        "title": "X",
        "basis": "placeholder basis",
        "expect": {"starts_with": "Placeholder"},
    }
    rs = ExtractionRuleSet.model_validate(
        {
            "source_id": SRC,
            "source_sha256": "a" * 64,
            "format": "html",
            "rules_version": "1.0.0",
            "review_note_sha256": "c" * 64,
            "rules": [
                {**rule, "rule_id": "intro"},
                {**rule, "rule_id": "safety", "heading": {"level": 2, "id": "y", "text": "Y"}},
            ],
            "reading_order": ["intro", "safety"],
            "excluded": [
                {
                    "description": "Crisis block",
                    "basis": "excluded by review note",
                    "marker_phrases": ["call or text 988", "Where to get help"],
                },
                {
                    "description": "Self-harm warning signs list",
                    "basis": "excluded",
                    "marker_phrases": ["WARNING-MARKER"],
                },
            ],
        }
    )
    return LoadedRules(rules=rs, file_sha256=RULES_SHA, fingerprint=rs.fingerprint())


class Harness:
    def __init__(
        self, tmp_path: Path, *, authorship: bool = True, intro_text: str = INTRO_TEXT
    ) -> None:
        self.paths = Paths(tmp_path)
        (tmp_path / "data" / "processed").mkdir(parents=True)
        sens = {"role": "sensitive", "granted_on": "2026-12-01", "attestations": ALL}
        reg = {
            "schema_version": 1,
            "reviewers": [
                {"reviewer_id": "rev-01", "grants": [sens]},
                {
                    "reviewer_id": "rev-10",
                    "grants": [{"role": "standard", "granted_on": "2026-12-01"}],
                },
                {"reviewer_id": "rev-20", "grants": [sens]},
                {"reviewer_id": "rev-21", "grants": [sens]},
                {"reviewer_id": "rev-22", "grants": [sens]},
            ],
            "contributors": [
                {"contributor_id": "rev-01", "kind": "human"},
                {"contributor_id": "ai-01", "kind": "ai"},
            ],
        }
        self.paths.reviewers.write_text(yaml.safe_dump(reg))
        cl.init_pair(self.paths.review_log, self.paths.review_head)
        init_authorship(self.paths.authorship_log, self.paths.authorship_head)
        if authorship:
            append_authorship(
                self.paths.authorship_log,
                self.paths.authorship_head,
                AuthorshipEvent(
                    source_id=SRC,
                    rules_sha256=RULES_SHA,
                    rules_version="1.0.0",
                    authors=("rev-01", "ai-01"),
                    attested_by="rev-01",
                    statement="Synthetic attestation for CLI tests only.",
                    ai_contribution=AI_CONTRIBUTION_TEXT,
                    attested_at=T0 - timedelta(days=1),
                ),
                load_reviewers(self.paths.reviewers),
            )
        self.intro_text = intro_text
        self.minute = 0

    def bundles(self, _paths: Paths) -> list[Bundle]:
        loaded = rules()
        return [
            Bundle(make_section("intro", self.intro_text, 1, False), loaded),
            Bundle(make_section("safety", SAFE_TEXT, 2, True), loaded),
        ]

    def clock(self) -> datetime:
        self.minute += 1
        return T0 + timedelta(minutes=self.minute)

    def run(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        env = Env(paths=self.paths, sections=self.bundles, clock=self.clock, out=out, err=err)
        code = run(list(argv), env)
        return code, out.getvalue(), err.getvalue()

    def ok(self, *argv: str) -> str:
        code, out, err = self.run(*argv)
        assert code == 0, err
        return out

    def fails(self, code_name: str, *argv: str) -> str:
        code, out, err = self.run(*argv)
        assert code == 1, out
        assert f"[{code_name}]" in err, err
        return err + out


NOTE = "Independent assessment: general coping guidance with no method detail."
JUST = "Re-examined after updated reviewer guidance; earlier concern resolved."
INTRO, SAFETY = f"{SRC}#intro", f"{SRC}#safety"


def sens_approve(h: Harness, reviewer: str, *extra: str, note: str = NOTE) -> tuple[int, str, str]:
    return h.run(
        "approve",
        SAFETY,
        "--reviewer",
        reviewer,
        "--note",
        f"{note} ({reviewer})",
        "--reasons",
        "self-harm",
        *extra,
    )


# ---------------- verify ----------------


class TestVerify:
    def test_ok(self, tmp_path: Path) -> None:
        out = Harness(tmp_path).ok("verify")
        assert "review log: ok (0 records" in out
        assert "authorship log: ok (1 records" in out

    @pytest.mark.parametrize(
        ("victim", "code"),
        [
            ("review_head", "missing_head"),
            ("authorship_head", "missing_head"),
            ("review_log", "missing_log"),
            ("authorship_log", "missing_log"),
        ],
    )
    def test_missing_files_fail_and_are_never_recreated(
        self, tmp_path: Path, victim: str, code: str
    ) -> None:
        h = Harness(tmp_path)
        path: Path = getattr(h.paths, victim)
        path.unlink()
        lock = path.with_name(f".{path.name}.pair.lock")
        if victim.endswith("_log"):
            lock.unlink()  # created during setup; must not come back

        def listing() -> list[str]:
            return sorted(p.name for p in path.parent.iterdir() if not p.name.endswith(".lock"))

        before = listing()
        for argv in (["verify"], ["status"], ["queue", "--reviewer", "rev-20"], ["context", INTRO]):
            h.fails(code, *argv)
        assert listing() == before
        assert not path.exists()
        if victim.endswith("_log"):  # no lock file is created for a missing log
            assert not lock.exists()

    def test_tampered_review_log(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        raw = h.paths.review_log.read_bytes()
        h.paths.review_log.write_bytes(raw.replace(b"rev-10", b"rev-20"))
        h.fails("log_invalid", "verify")
        h.fails("log_invalid", "approve", INTRO, "--reviewer", "rev-20", "--note", NOTE)

    def test_tampered_checkpoint(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.paths.authorship_head.write_text("{}")
        h.fails("invalid_head", "verify")

    def test_missing_reviewer_registry(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.paths.reviewers.unlink()
        code, _, err = h.run("verify")
        assert code == 1
        assert "cannot be read" in err


# ---------------- standard sections ----------------


class TestStandard:
    def test_approve(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        out = h.ok("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        assert "now [approved]" in out
        assert "[approved]  approvals 1/1" in h.ok("status", "--section", INTRO)

    def test_reject_then_reversal_rules(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("reject", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        h.fails("justification_required", "approve", INTRO, "--reviewer", "rev-20", "--note", NOTE)
        h.fails(
            "rejector_cannot_reverse",
            "approve",
            INTRO,
            "--reviewer",
            "rev-10",
            "--note",
            NOTE,
            "--justification",
            JUST,
        )
        out = h.ok(
            "approve",
            INTRO,
            "--reviewer",
            "rev-20",
            "--note",
            NOTE + " again",
            "--justification",
            JUST,
        )
        assert "now [approved]" in out

    def test_standard_review_rejects_reasons(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.fails(
            "invalid_input",
            "approve",
            INTRO,
            "--reviewer",
            "rev-10",
            "--note",
            NOTE,
            "--reasons",
            "self-harm",
        )

    def test_unknown_reviewer(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.fails("unauthorised", "approve", INTRO, "--reviewer", "rev-99", "--note", NOTE)


# ---------------- quarantined sections ----------------


class TestQuarantined:
    def test_reveal_requires_sensitive_role_and_never_leaks(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        text = h.fails("unauthorised", "reveal", SAFETY, "--reviewer", "rev-10")
        assert "QUARANTINED-PLACEHOLDER" not in text
        assert cl.load_pair(h.paths.review_log, h.paths.review_head) == ()

    def test_reveal_prints_text_and_records_event(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        out = h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        assert SAFE_TEXT in out
        assert "reasons to cite: self-harm" in out
        records = cl.load_pair(h.paths.review_log, h.paths.review_head)
        assert [r.record_type for r in records] == ["section_reveal"]
        assert SAFE_TEXT not in h.paths.review_log.read_text()

    def test_reveal_of_extracted_section_refused(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.fails("reveal_not_needed", "reveal", INTRO, "--reviewer", "rev-20")

    def test_two_reviewer_approval(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.fails(
            "reveal_required",
            *["approve", SAFETY, "--reviewer", "rev-20", "--note", NOTE, "--reasons", "self-harm"],
        )
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        code, out, _ = sens_approve(h, "rev-20")
        assert code == 0
        assert "awaiting second reviewer" in out
        code, _, err = sens_approve(h, "rev-20")
        assert "[same_reviewer]" in err
        h.ok("reveal", SAFETY, "--reviewer", "rev-21")
        code, out, _ = sens_approve(h, "rev-21")
        assert "now [approved]" in out
        assert "approvals 2/2" in h.ok("status", "--section", SAFETY)

    def test_inexact_reasons_refused(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        h.fails("invalid_review", "approve", SAFETY, "--reviewer", "rev-20", "--note", NOTE)
        h.fails(
            "invalid_review",
            "approve",
            SAFETY,
            "--reviewer",
            "rev-20",
            "--note",
            NOTE,
            "--reasons",
            "self-harm,suicide",
        )

    def test_author_cannot_reveal_or_approve_but_can_reject(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.fails("author_conflict", "reveal", SAFETY, "--reviewer", "rev-01")
        h.fails(
            "author_conflict",
            *["approve", SAFETY, "--reviewer", "rev-01", "--note", NOTE, "--reasons", "self-harm"],
        )
        out = h.ok(
            "reject", SAFETY, "--reviewer", "rev-01", "--note", NOTE, "--reasons", "self-harm"
        )
        assert "now [rejected]" in out

    def test_fresh_reveal_required_after_rejection(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        h.ok("reject", SAFETY, "--reviewer", "rev-22", "--note", NOTE, "--reasons", "self-harm")
        code, _, err = sens_approve(h, "rev-20", "--justification", JUST)
        assert "[reveal_required]" in err
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        code, out, _ = sens_approve(h, "rev-20", "--justification", JUST)
        assert code == 0
        assert "reversal awaiting second reviewer" in out
        h.ok("reveal", SAFETY, "--reviewer", "rev-22")
        code, _, err = sens_approve(h, "rev-22", "--justification", JUST)
        assert "[rejector_cannot_reverse]" in err
        h.ok("reveal", SAFETY, "--reviewer", "rev-21")
        code, out, _ = sens_approve(h, "rev-21", "--justification", JUST)
        assert "now [approved]" in out

    def test_unestablished_authorship_blocks(self, tmp_path: Path) -> None:
        h = Harness(tmp_path, authorship=False)
        h.fails("authorship_not_established", "reveal", SAFETY, "--reviewer", "rev-20")
        out = h.ok("queue", "--reviewer", "rev-20")
        assert SAFETY not in out
        assert "1 quarantined blocked: authorship not established" in out
        assert "not established (no_record_for_rules_version)" in h.ok(
            "status", "--section", SAFETY
        )
        h.ok("reject", SAFETY, "--reviewer", "rev-20", "--note", NOTE, "--reasons", "self-harm")


# ---------------- queue, status, context, exclusions ----------------


class TestReadOnlyViews:
    def test_queue_filters_by_eligibility(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        assert h.ok("queue", "--reviewer", "rev-10").count("->") == 1
        out = h.ok("queue", "--reviewer", "rev-20")
        assert INTRO in out
        assert SAFETY in out
        assert SAFETY not in h.ok("queue", "--reviewer", "rev-01")  # author
        h.fails("unauthorised", "queue", "--reviewer", "rev-99")

    def test_no_quarantined_text_in_read_only_views(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        for argv in (
            ["status"],
            ["queue", "--reviewer", "rev-21"],
            ["context", SAFETY],
            ["exclusions", SAFETY],
            ["verify"],
        ):
            out = h.ok(*argv)
            assert "QUARANTINED-PLACEHOLDER" not in out, argv
            assert "Placeholder intro passage" not in out, argv

    def test_context_shows_metadata_and_neighbours(self, tmp_path: Path) -> None:
        out = Harness(tmp_path).ok("context", INTRO)
        assert "next approved heading: Safety heading" in out
        assert "previous approved heading: -" in out
        assert f"rules: 1.0.0 sha {RULES_SHA}" in out

    def test_exclusions_withhold_contacts_and_sensitive_markers(self, tmp_path: Path) -> None:
        out = Harness(tmp_path).ok("exclusions", INTRO)
        assert "988" not in out
        assert "Self-harm" not in out
        assert "Where to get help" in out
        assert out.count("[withheld") == 2

    def test_stale_text_shows_ignored_events(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        h.intro_text = INTRO_TEXT + " Edited."
        assert "[pending review]  approvals 0/1  rejected_by -  ignored 1" in h.ok(
            "status", "--section", INTRO
        )


# ---------------- error handling and leakage ----------------


class TestErrors:
    def test_quoting_note_refused_without_echo(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        note = "Fine: intro passage about pacing a gentle walk across several easy short steps."
        err = h.fails("quotes_section", "approve", INTRO, "--reviewer", "rev-10", "--note", note)
        assert "gentle walk" not in err

    def test_quarantined_quoting_note(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        h.ok("reveal", SAFETY, "--reviewer", "rev-20")
        note = "Ok: passage mentioning self-harm in a placeholder sentence for tests."
        err = h.fails(
            "quotes_section",
            "approve",
            SAFETY,
            "--reviewer",
            "rev-20",
            "--note",
            note,
            "--reasons",
            "self-harm",
        )
        assert "placeholder sentence" not in err

    def test_invalid_ids_not_echoed(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        err = h.fails("unauthorised", "reveal", SAFETY, "--reviewer", "Alice Example")
        assert "Alice" not in err
        err = h.fails("unknown_section", "context", "alice@example.org")
        assert "alice" not in err

    def test_short_note_field_only(self, tmp_path: Path) -> None:
        err = Harness(tmp_path).fails(
            "invalid_input", "approve", INTRO, "--reviewer", "rev-10", "--note", "ok"
        )
        assert "note" in err

    def test_refusals_write_nothing(self, tmp_path: Path) -> None:
        h = Harness(tmp_path)
        before = (h.paths.review_log.read_bytes(), h.paths.review_head.read_bytes())
        h.run("reveal", SAFETY, "--reviewer", "rev-10")
        h.run("approve", SAFETY, "--reviewer", "rev-01", "--note", NOTE, "--reasons", "self-harm")
        h.run("approve", INTRO, "--reviewer", "rev-10", "--note", "ok")
        assert (h.paths.review_log.read_bytes(), h.paths.review_head.read_bytes()) == before


# ---------------- authorship preview ----------------


def test_authorship_preview_writes_nothing_and_covers_six_rule_files() -> None:
    processed = REPO / "data" / "processed"
    before = sorted(p.name for p in processed.iterdir())
    reviewers_before = (REPO / "data" / "reviewers.yaml").read_bytes()
    events = authorship_preview(Paths(REPO), T0)
    assert len(events) == 6
    assert {e.authors for e in events} == {("rev-01", "ai-01")}
    assert {e.attested_by for e in events} == {"rev-01"}
    out, err = io.StringIO(), io.StringIO()
    assert (
        run(["authorship-preview"], Env(paths=Paths(REPO), clock=lambda: T0, out=out, err=err)) == 0
    )
    assert "PREVIEW ONLY" in out.getvalue()
    assert sorted(p.name for p in processed.iterdir()) == before
    assert (REPO / "data" / "reviewers.yaml").read_bytes() == reviewers_before


def test_real_repo_has_no_review_log_yet() -> None:
    processed = REPO / "data" / "processed"
    assert not (processed / "section_reviews.jsonl").exists()
    assert not (processed / "section_reviews.head.json").exists()
    assert not (processed / ".section_reviews.jsonl.pair.lock").exists()


# ---------------- explicit recovery ----------------


def _interrupt(monkeypatch: pytest.MonkeyPatch, *, after_append: bool) -> None:
    """Simulate a crash during the next checkpointed append."""
    if after_append:
        real = cl.atomic_write
        calls = {"n": 0}

        def fail_commit(path: Path, content: bytes) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated crash")
            real(path, content)

        monkeypatch.setattr(cl, "atomic_write", fail_commit)
    else:

        def fail_append(*_a: object, **_k: object) -> audit_log.AuditRecord:
            raise OSError("simulated crash")

        monkeypatch.setattr(cl, "append_record", fail_append)


class TestRecover:
    @pytest.mark.parametrize(
        ("after_append", "outcome", "count"), [(False, "cleared", 0), (True, "finalised", 1)]
    )
    def test_review_log_recovery(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        after_append: bool,
        outcome: str,
        count: int,
    ) -> None:
        h = Harness(tmp_path)
        _interrupt(monkeypatch, after_append=after_append)
        with pytest.raises(OSError, match="simulated"):
            h.run("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        monkeypatch.undo()
        h.fails("pending_write", "verify")
        h.fails("pending_write", "approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        assert f"review log: {outcome}; now {count} records" in h.ok("recover", "--log", "review")
        h.ok("verify")
        h.fails("nothing_pending", "recover", "--log", "review")

    def test_authorship_log_recovery(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        h = Harness(tmp_path, authorship=False)
        _interrupt(monkeypatch, after_append=True)
        with pytest.raises(OSError, match="simulated"):
            append_authorship(
                h.paths.authorship_log,
                h.paths.authorship_head,
                AuthorshipEvent(
                    source_id=SRC,
                    rules_sha256=RULES_SHA,
                    rules_version="1.0.0",
                    authors=("rev-01", "ai-01"),
                    attested_by="rev-01",
                    statement="Synthetic attestation for recovery tests.",
                    ai_contribution=AI_CONTRIBUTION_TEXT,
                    attested_at=T0,
                ),
                load_reviewers(h.paths.reviewers),
            )
        monkeypatch.undo()
        h.fails("pending_write", "verify")
        assert "authorship log: finalised; now 1 records" in h.ok("recover", "--log", "authorship")
        h.ok("verify")

    def test_unrelated_state_stays_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h = Harness(tmp_path)
        _interrupt(monkeypatch, after_append=False)
        with pytest.raises(OSError, match="simulated"):
            h.run("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        monkeypatch.undo()
        # a different record lands in the log behind the head's back
        audit_log.append_record(
            h.paths.review_log, "section_review_other", {}, recorded_at=T0 + timedelta(hours=1)
        )
        before = (h.paths.review_log.read_bytes(), h.paths.review_head.read_bytes())
        h.fails("head_mismatch", "recover", "--log", "review")
        assert (h.paths.review_log.read_bytes(), h.paths.review_head.read_bytes()) == before
        h.fails("pending_write", "verify")

    @pytest.mark.parametrize(
        ("victim", "code"), [("review_head", "missing_head"), ("review_log", "missing_log")]
    )
    def test_missing_files_not_recreated(self, tmp_path: Path, victim: str, code: str) -> None:
        h = Harness(tmp_path)
        path: Path = getattr(h.paths, victim)
        path.unlink()
        h.fails(code, "recover", "--log", "review")
        assert not path.exists()

    @pytest.mark.parametrize("content", ["{}", "not json", '{"count": 0}'])
    def test_tampered_checkpoint(self, tmp_path: Path, content: str) -> None:
        h = Harness(tmp_path)
        h.paths.review_head.write_text(content)
        h.fails("invalid_head", "recover", "--log", "review")
        assert h.paths.review_head.read_text() == content

    def test_tampered_log_with_pending(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h = Harness(tmp_path)
        h.ok("approve", INTRO, "--reviewer", "rev-10", "--note", NOTE)
        _interrupt(monkeypatch, after_append=False)
        with pytest.raises(OSError, match="simulated"):
            h.run("reject", INTRO, "--reviewer", "rev-20", "--note", NOTE)
        monkeypatch.undo()
        h.paths.review_log.write_bytes(
            h.paths.review_log.read_bytes().replace(b"rev-10", b"rev-21")
        )
        # chain still links (single record) but its hash matches neither head nor intent
        h.fails("head_mismatch", "recover", "--log", "review")
        h.fails("pending_write", "verify")

    def test_bad_log_choice(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            Harness(tmp_path).run("recover", "--log", "everything")

"""Operational review CLI (Phase 1.3.4; docs/review_workflow.md rev. 2).

Usage: ``python -m mitra.ingestion.review_cli <command> [options]``

Commands (all verify the reviewer registry, the review log + head and the
authorship log + head before doing anything; any problem exits with code 1):

  verify                                  integrity check of all logs and checkpoints
  status   [--section ID]                 states, approval counts, rejections, ignored events
  queue    --reviewer rev-NN              sections this reviewer may act on now
  context  SECTION                        approved metadata and neighbouring approved headings
  exclusions SECTION                      excluded parts: description/basis, safe markers only
  reveal   SECTION --reviewer rev-NN      show quarantined text (sensitive role) + reveal event
  approve  SECTION --reviewer rev-NN --note "…" [--reasons a,b] [--justification "…"]
  reject   SECTION --reviewer rev-NN --note "…" [--reasons a,b]
  authorship-preview                      print proposed initial authorship records; writes nothing
  recover  --log review|authorship        explicitly resolve an interrupted log/head write

Security properties (all enforced by the reused modules, not re-implemented here):
validation of events, roles, bindings, two-reviewer rule, fresh reveals, author
independence and the 8-word safeguard lives in ``review_events``; roles in
``reviewers``; authorship in ``rule_authorship``; integrity in ``checkpointed_log``.
Reviewer IDs are pseudonymous and do not prove identity. Nothing here creates a
reviewer, contributor, log or checkpoint. Section text is printed only by
``reveal`` (quarantined, authorised) and never logged.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from mitra.ingestion import checkpointed_log as cl
from mitra.ingestion.acquisition import AcquisitionError, require_cleared
from mitra.ingestion.audit_log import AuditLogError, AuditRecord
from mitra.ingestion.document_model import ExtractedSection, SectionState
from mitra.ingestion.extraction_rules import LoadedRules, load_rules
from mitra.ingestion.extractors import ExtractionError, extract_epub, extract_html, extract_pdf
from mitra.ingestion.registry import DocumentFormat, load_registry
from mitra.ingestion.review import required_reasons
from mitra.ingestion.review_events import (
    Event,
    EventError,
    RevealEvent,
    ReviewEvent,
    ReviewStatus,
    derive_review_state,
    events_from_log,
    to_payload,
    validate_new_event,
)
from mitra.ingestion.reviewers import (
    ReviewerAuthError,
    ReviewerRegistry,
    ReviewerRegistryError,
    Role,
    load_reviewers,
    roles_on,
)
from mitra.ingestion.rule_authorship import (
    AI_CONTRIBUTION_TEXT,
    AuthorshipEvent,
    AuthorshipStatus,
    load_authorship,
    status_for,
)
from mitra.ingestion.scanners import forbidden_hits, sensitive_terms

_SECTION_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*#[a-z0-9]+(?:-[a-z0-9]+)*$")
OWNER_ID = "rev-01"  # project owner's pseudonymous ID; not proof of identity
AI_ID = "ai-01"


class CliError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


# ---------------- environment ----------------


@dataclass(frozen=True)
class Paths:
    repo: Path

    @property
    def reviewers(self) -> Path:
        return self.repo / "data" / "reviewers.yaml"

    @property
    def review_log(self) -> Path:
        return self.repo / "data" / "processed" / "section_reviews.jsonl"

    @property
    def review_head(self) -> Path:
        return self.repo / "data" / "processed" / "section_reviews.head.json"

    @property
    def authorship_log(self) -> Path:
        return self.repo / "data" / "processed" / "rule_authorship.jsonl"

    @property
    def authorship_head(self) -> Path:
        return self.repo / "data" / "processed" / "rule_authorship.head.json"

    @property
    def rules_dir(self) -> Path:
        return self.repo / "data" / "extraction_rules"


@dataclass(frozen=True)
class Bundle:
    """One extracted section with the rule set that produced it (kept in memory only)."""

    section: ExtractedSection
    rules: LoadedRules


SectionProvider = Callable[[Paths], list[Bundle]]
Clock = Callable[[], datetime]


def extract_cleared_sections(paths: Paths) -> list[Bundle]:
    """Re-extract every cleared source that has rules, in memory. Writes nothing."""
    registry = load_registry(paths.repo / "data" / "sources.yaml")
    manifest = paths.repo / "data" / "processed" / "acquisition_manifest.jsonl"
    extractors = {
        DocumentFormat.HTML: extract_html,
        DocumentFormat.PDF: extract_pdf,
        DocumentFormat.EPUB: extract_epub,
    }
    bundles: list[Bundle] = []
    for rules_file in sorted(paths.rules_dir.glob("*.yaml")):
        loaded = load_rules(rules_file)
        entry = registry.get(loaded.rules.source_id)
        if entry is None:
            raise CliError("unknown_source", f"rules for unregistered source {rules_file.stem}")
        record = require_cleared(registry, entry.id, path=manifest, repo_root=paths.repo)
        sections = extractors[entry.format](
            source=entry, record=record, file_path=paths.repo / record.stored_path, loaded=loaded
        )
        bundles.extend(Bundle(s, loaded) for s in sections)
    return bundles


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class Env:
    paths: Paths
    sections: SectionProvider = extract_cleared_sections
    clock: Clock = _utcnow
    out: TextIO = field(default_factory=lambda: sys.stdout)
    err: TextIO = field(default_factory=lambda: sys.stderr)


@dataclass
class State:
    registry: ReviewerRegistry
    review_records: tuple[AuditRecord, ...]
    events: list[Event]
    authorship: list[tuple[int, AuthorshipEvent]]
    bundles: list[Bundle]

    def bundle(self, section_id: str) -> Bundle:
        for b in self.bundles:
            if b.section.section_id == section_id:
                return b
        shown = section_id if _SECTION_ID.fullmatch(section_id) else "<invalid id>"
        raise CliError("unknown_section", f"no extracted section '{shown}'")

    def authorship_for(self, section: ExtractedSection) -> AuthorshipStatus:
        return status_for(section, self.authorship, self.registry)

    def status(self, section: ExtractedSection) -> ReviewStatus:
        return derive_review_state(
            section, self.events, self.registry, authorship=self.authorship_for(section)
        )


def load_state(env: Env) -> State:
    """Verify everything a command depends on. Fails closed; never repairs or creates."""
    registry = load_reviewers(env.paths.reviewers)
    records = cl.load_pair(env.paths.review_log, env.paths.review_head)
    events = events_from_log(records)
    authorship = load_authorship(env.paths.authorship_log, env.paths.authorship_head)
    return State(registry, records, events, authorship, env.sections(env.paths))


# ---------------- output helpers ----------------


def _print(env: Env, *lines: str) -> None:
    for line in lines:
        print(line, file=env.out)


def _safe(value: str) -> str:
    """Hide reviewer-authored metadata that looks like a crisis contact or sensitive passage."""
    if forbidden_hits(value) or sensitive_terms(value):
        return "[withheld: contact or sensitive marker]"
    return value


def _require_role(state: State, reviewer: str, role: Role, now: datetime) -> None:
    held = roles_on(state.registry, reviewer, on=now.date())
    if not held or (role is Role.SENSITIVE and Role.SENSITIVE not in held):
        shown = reviewer if re.fullmatch(r"rev-[0-9]{2,4}", reviewer) else "<invalid id>"
        raise ReviewerAuthError(f"reviewer '{shown}' lacks role '{role}' on {now.date()}")


# ---------------- commands ----------------


def cmd_verify(env: Env, _args: argparse.Namespace) -> int:
    registry = load_reviewers(env.paths.reviewers)
    review = cl.verify_pair(env.paths.review_log, env.paths.review_head)
    events_from_log(cl.load_pair(env.paths.review_log, env.paths.review_head))
    authorship = cl.verify_pair(env.paths.authorship_log, env.paths.authorship_head)
    load_authorship(env.paths.authorship_log, env.paths.authorship_head)
    _print(
        env,
        f"reviewers: ok ({len(registry.reviewers)} reviewers, "
        f"{len(registry.contributors)} contributors)",
        f"review log: ok ({review.count} records, head {review.last_sha256[:12]})",
        f"authorship log: ok ({authorship.count} records, head {authorship.last_sha256[:12]})",
    )
    return 0


def cmd_status(env: Env, args: argparse.Namespace) -> int:
    state = load_state(env)
    bundles = [state.bundle(args.section)] if args.section else state.bundles
    counts: dict[str, int] = {}
    for b in bundles:
        s, st = b.section, state.status(b.section)
        auth = state.authorship_for(s)
        counts[st.label] = counts.get(st.label, 0) + 1
        authorship = (
            "n/a"
            if s.state is not SectionState.QUARANTINED
            else ("established" if auth.established else f"not established ({auth.reason})")
        )
        _print(
            env,
            f"{s.section_id}  [{st.label}]  approvals {len(st.approvals)}/{st.approvals_needed}"
            f"  rejected_by {','.join(st.rejected_by) or '-'}  ignored {st.ignored}"
            f"  authorship {authorship}",
        )
    _print(env, "summary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


def _action(state: State, b: Bundle, reviewer: str, now: datetime) -> str | None:
    s, st = b.section, state.status(b.section)
    held = roles_on(state.registry, reviewer, on=now.date())
    if st.indexable or not held:
        return None
    reversing = st.state is SectionState.REJECTED
    if reversing and reviewer in st.rejected_by:
        return None
    if s.state is SectionState.EXTRACTED:
        return "standard reversal (justification)" if reversing else "standard review"
    if Role.SENSITIVE not in held:
        return None
    auth = state.authorship_for(s)
    if not auth.established or reviewer in auth.authors or reviewer in st.approvals:
        return None
    return (
        "sensitive reversal (reveal, justification)" if reversing else "sensitive review (reveal)"
    )


def cmd_queue(env: Env, args: argparse.Namespace) -> int:
    state = load_state(env)
    now = env.clock()
    _require_role(state, args.reviewer, Role.STANDARD, now)
    shown = blocked = 0
    for b in state.bundles:
        action = _action(state, b, args.reviewer, now)
        if action is not None:
            shown += 1
            st = state.status(b.section)
            _print(env, f"{b.section.section_id}  [{st.label}]  -> {action}")
        elif (
            b.section.state is SectionState.QUARANTINED
            and not state.authorship_for(b.section).established
        ):
            blocked += 1
    _print(env, f"{shown} actionable; {blocked} quarantined blocked: authorship not established")
    return 0


def _neighbours(state: State, b: Bundle) -> tuple[str, str]:
    same = [x for x in state.bundles if x.section.source_id == b.section.source_id]
    same.sort(key=lambda x: x.section.order)
    i = same.index(b)
    prev = same[i - 1].section.title if i > 0 else "-"
    nxt = same[i + 1].section.title if i + 1 < len(same) else "-"
    return prev, nxt


def cmd_context(env: Env, args: argparse.Namespace) -> int:
    state = load_state(env)
    b = state.bundle(args.section)
    s, c = b.section, b.section.citation
    prev, nxt = _neighbours(state, b)
    loc = s.locator.model_dump(mode="json")
    _print(
        env,
        f"section: {s.section_id}",
        f"title: {s.title}",
        f"state: {state.status(s).label}",
        f"source: {s.source_id} ({s.licence_type})",
        f"citation: {c.publisher} | {c.title} | identifier {c.identifier or '-'} | "
        f"published {c.published_date or 'unknown'}",
        f"url: {c.url}",
        f"final_url: {c.final_url}",
        "locator: " + ", ".join(f"{k}={v}" for k, v in sorted(loc.items())),
        f"bindings: text {s.text_sha256} source {s.source_sha256}",
        f"rules: {s.rules.rules_version} sha {s.rules.rules_sha256} "
        f"extractor {s.rules.extractor_version}",
        f"links moved to provenance: {len(s.links)} "
        f"(removed sentences: {sum(link.removed_sentence for link in s.links)})",
        f"previous approved heading: {prev}",
        f"next approved heading: {nxt}",
        "text: not shown (use reveal for quarantined sections; extracted text is reviewed locally)"
        if s.state is SectionState.QUARANTINED
        else "text: not shown by context",
    )
    return 0


def cmd_exclusions(env: Env, args: argparse.Namespace) -> int:
    state = load_state(env)
    b = state.bundle(args.section)
    excluded = b.rules.rules.excluded
    _print(env, f"source: {b.section.source_id}  excluded parts: {len(excluded)}")
    for i, ex in enumerate(excluded, start=1):
        markers = ", ".join(_safe(m) for m in ex.marker_phrases)
        where = f" page {ex.page}" if ex.page is not None else ""
        _print(
            env,
            f"#{i}{where}: {_safe(ex.description)}",
            f"    basis: {_safe(ex.basis)}",
            f"    markers: {markers}",
        )
    _print(env, "excluded text is never displayed")
    return 0


def _append(env: Env, state: State, section: ExtractedSection, event: Event) -> AuditRecord:
    auth = state.authorship_for(section)

    def check(records: tuple[AuditRecord, ...], _seq: int) -> None:
        validate_new_event(
            section, event, events_from_log(records), state.registry, authorship=auth
        )

    record_type, payload, when = to_payload(event)
    return cl.append_pair(
        env.paths.review_log, env.paths.review_head, record_type, payload, when, check
    )


def _bindings(section: ExtractedSection, reviewer: str) -> dict[str, str]:
    return {
        "section_id": section.section_id,
        "text_sha256": section.text_sha256,
        "source_sha256": section.source_sha256,
        "rules_sha256": section.rules.rules_sha256,
        "extractor_version": section.rules.extractor_version,
        "reviewer_id": reviewer,
    }


def cmd_reveal(env: Env, args: argparse.Namespace) -> int:
    state = load_state(env)
    section = state.bundle(args.section).section
    now = env.clock()
    _require_role(state, args.reviewer, Role.SENSITIVE, now)
    event = RevealEvent.model_validate({**_bindings(section, args.reviewer), "revealed_at": now})
    record = _append(env, state, section, event)  # validated (quarantined, authorship, author)
    _print(
        env,
        f"reveal recorded (seq {record.seq}) for {section.section_id}; "
        f"reasons to cite: {','.join(sorted(required_reasons(section)))}",
        "----- section text (do not copy into notes) -----",
        section.text,
        "----- end -----",
    )
    return 0


def _review(env: Env, args: argparse.Namespace, decision: str) -> int:
    state = load_state(env)
    section = state.bundle(args.section).section
    now = env.clock()
    sensitive = section.state is SectionState.QUARANTINED
    _require_role(state, args.reviewer, Role.SENSITIVE if sensitive else Role.STANDARD, now)
    reasons = tuple(r.strip() for r in args.reasons.split(",")) if args.reasons else ()
    event = ReviewEvent.model_validate(
        {
            **_bindings(section, args.reviewer),
            "decision": decision,
            "review_type": "sensitive" if sensitive else "standard",
            "reasons": reasons,
            "note": args.note,
            "justification": getattr(args, "justification", None),
            "reviewed_at": now,
        }
    )
    record = _append(env, state, section, event)
    after = derive_review_state(
        section,
        events_from_log(cl.load_pair(env.paths.review_log, env.paths.review_head)),
        state.registry,
        authorship=state.authorship_for(section),
    )
    _print(
        env, f"{decision} recorded (seq {record.seq}) for {section.section_id}; now [{after.label}]"
    )
    return 0


def cmd_approve(env: Env, args: argparse.Namespace) -> int:
    return _review(env, args, "approve")


def cmd_reject(env: Env, args: argparse.Namespace) -> int:
    return _review(env, args, "reject")


# ---------------- authorship preview (writes nothing) ----------------

PREVIEW_STATEMENT = (
    "rev-01 directed, shaped and approved this rule file's section boundaries, exclusions "
    "and removals; ai-01 drafted the file under rev-01's direction."
)


def authorship_preview(paths: Paths, now: datetime) -> list[AuthorshipEvent]:
    """Build (in memory only) the proposed first authorship record for each rule file."""
    events = []
    for rules_file in sorted(paths.rules_dir.glob("*.yaml")):
        loaded = load_rules(rules_file)
        events.append(
            AuthorshipEvent(
                source_id=loaded.rules.source_id,
                rules_sha256=hashlib.sha256(rules_file.read_bytes()).hexdigest(),
                rules_version=loaded.rules.rules_version,
                authors=(OWNER_ID, AI_ID),
                attested_by=OWNER_ID,
                statement=PREVIEW_STATEMENT,
                ai_contribution=AI_CONTRIBUTION_TEXT,
                attested_at=now,
            )
        )
    return events


def cmd_authorship_preview(env: Env, _args: argparse.Namespace) -> int:
    events = authorship_preview(env.paths, env.clock())
    _print(env, "PREVIEW ONLY - nothing has been written. Requires explicit approval.", "")
    _print(
        env,
        "Prerequisite (also not written): data/reviewers.yaml contributors:",
        f"  - {{contributor_id: {OWNER_ID}, kind: human}}",
        f"  - {{contributor_id: {AI_ID}, kind: ai}}",
        "",
    )
    for i, e in enumerate(events, start=1):
        _print(
            env,
            f"[{i}] source_id: {e.source_id}",
            f"    rules_version: {e.rules_version}",
            f"    rules_sha256: {e.rules_sha256}",
            f"    authors: {', '.join(e.authors)}   attested_by: {e.attested_by}",
            f"    statement: {e.statement}",
            f"    ai_contribution: {e.ai_contribution}",
            "",
        )
    return 0


# ---------------- explicit recovery ----------------


def cmd_recover(env: Env, args: argparse.Namespace) -> int:
    """Resolve an interrupted write. Never runs automatically.

    ``checkpointed_log.resolve_pending`` finalises only if the log equals the
    pending intent exactly, clears the intent only if the log still equals the
    committed head exactly, and refuses everything else (missing files, invalid
    or tampered head, unrelated log state).
    """
    log, head = (
        (env.paths.review_log, env.paths.review_head)
        if args.log == "review"
        else (env.paths.authorship_log, env.paths.authorship_head)
    )
    outcome = cl.resolve_pending(log, head)
    after = cl.verify_pair(log, head)
    _print(
        env, f"{args.log} log: {outcome}; now {after.count} records, head {after.last_sha256[:12]}"
    )
    return 0


# ---------------- entry point ----------------

_COMMANDS: dict[str, Callable[[Env, argparse.Namespace], int]] = {
    "verify": cmd_verify,
    "status": cmd_status,
    "queue": cmd_queue,
    "context": cmd_context,
    "exclusions": cmd_exclusions,
    "reveal": cmd_reveal,
    "approve": cmd_approve,
    "reject": cmd_reject,
    "authorship-preview": cmd_authorship_preview,
    "recover": cmd_recover,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="review_cli", description="MITRA section review")
    parser.add_argument("--repo", type=Path, default=Path(), help="repository root")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("status")
    p.add_argument("--section")
    p = sub.add_parser("queue")
    p.add_argument("--reviewer", required=True)
    for name in ("context", "exclusions"):
        sub.add_parser(name).add_argument("section")
    p = sub.add_parser("reveal")
    p.add_argument("section")
    p.add_argument("--reviewer", required=True)
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("section")
        p.add_argument("--reviewer", required=True)
        p.add_argument("--note", required=True)
        p.add_argument("--reasons", default="")
        if name == "approve":
            p.add_argument("--justification")
    sub.add_parser("authorship-preview")
    p = sub.add_parser("recover")
    p.add_argument("--log", required=True, choices=["review", "authorship"])
    return parser


_HANDLED = (
    CliError,
    cl.CheckpointError,
    AuditLogError,
    EventError,
    ReviewerRegistryError,
    ExtractionError,
)


def run(argv: Sequence[str], env: Env | None = None) -> int:
    args = build_parser().parse_args(list(argv))
    env = env or Env(paths=Paths(args.repo))
    try:
        return _COMMANDS[args.command](env, args)
    except _HANDLED as exc:
        print(f"error {exc}", file=env.err)
        return 1
    except ReviewerAuthError as exc:
        print(f"error [unauthorised] {exc}", file=env.err)
        return 1
    except AcquisitionError:
        print("error [source_not_cleared] a source failed the clearance gate", file=env.err)
        return 1
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "input" for e in exc.errors()})
        print(f"error [invalid_input] fields {fields}", file=env.err)
        return 1


def main() -> None:  # pragma: no cover
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":  # pragma: no cover
    main()

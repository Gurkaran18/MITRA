"""SYNTHETIC demo/test corpus: sections, reviewers, reviews and authorship (in memory only).

Development, tests and the clearly labelled demo mode (``MITRA_DEMO_MODE``) only; refused in
production. Everything here is clearly synthetic: source IDs start
with "synthetic-", reviewer IDs are rev-9x, and review/authorship events exist only
in memory. None of it touches the real reviewer registry, logs or corpus.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from mitra.eval.retrieval import EvalCase
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.review_events import Event, RevealEvent, ReviewEvent
from mitra.ingestion.reviewers import ReviewerRegistry, SensitiveCriterion
from mitra.ingestion.rule_authorship import AI_CONTRIBUTION_TEXT, AuthorshipEvent

FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "retrieval" / "synthetic_eval.yaml"
)
T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
RULES_SHA = "9" * 64
ALL = [c.value for c in SensitiveCriterion]


def registry() -> ReviewerRegistry:
    sens = {"role": "sensitive", "granted_on": "2026-12-01", "attestations": ALL}
    return ReviewerRegistry.model_validate(
        {
            "schema_version": 1,
            "reviewers": [
                {
                    "reviewer_id": "rev-91",
                    "grants": [{"role": "standard", "granted_on": "2026-12-01"}],
                },
                {"reviewer_id": "rev-92", "grants": [sens]},
                {"reviewer_id": "rev-93", "grants": [sens]},
            ],
            "contributors": [
                {"contributor_id": "rev-90", "kind": "human"},
                {"contributor_id": "ai-01", "kind": "ai"},
            ],
        }
    )


def make_section(
    section_id: str,
    title: str,
    text: str,
    *,
    order: int = 1,
    quarantined: bool = False,
    licence: str = "public_domain_us_gov",
    date: str | None = "2024-02",
) -> ExtractedSection:
    source, _, _rule = section_id.partition("#")
    return ExtractedSection.model_validate(
        {
            "section_id": section_id,
            "source_id": source,
            "source_sha256": "8" * 64,
            "licence_type": licence,
            "title": title,
            "text": text,
            "order": order,
            "locator": {
                "kind": "html",
                "heading_id": _rule,
                "heading_text": title,
                "css_path": "main",
            },
            "citation": {
                "publisher": f"{source} (synthetic publisher)",
                "title": f"{source} synthetic page",
                "published_date": date,
                "url": f"https://www.{source}.example/page",
                "final_url": f"https://www.{source}.example/page",
                "attribution": "Source: synthetic fixture.",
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


def load_fixture() -> tuple[list[ExtractedSection], list[EvalCase]]:
    data: dict[str, Any] = yaml.safe_load(FIXTURE.read_text())
    sections = [
        make_section(s["id"], s["title"], s["text"], order=i)
        for i, s in enumerate(data["sections"], start=1)
    ]
    cases = [
        EvalCase(case_id=q["id"], query=q["query"], relevant_sections=tuple(q["relevant"]))
        for q in data["queries"]
    ]
    return sections, cases


def authorship(sections: list[ExtractedSection]) -> list[tuple[int, AuthorshipEvent]]:
    sources = sorted({s.source_id for s in sections})
    return [
        (
            i,
            AuthorshipEvent(
                source_id=src,
                rules_sha256=RULES_SHA,
                rules_version="1.0.0",
                authors=("rev-90", "ai-01"),
                attested_by="rev-90",
                statement="Synthetic attestation for RAG tests only.",
                ai_contribution=AI_CONTRIBUTION_TEXT,
                attested_at=T0 - timedelta(days=1),
            ),
        )
        for i, src in enumerate(sources, start=1)
    ]


_counter = [0]


def _bind(s: ExtractedSection, reviewer: str) -> dict[str, Any]:
    return {
        "section_id": s.section_id,
        "text_sha256": s.text_sha256,
        "source_sha256": s.source_sha256,
        "rules_sha256": s.rules.rules_sha256,
        "extractor_version": s.rules.extractor_version,
        "reviewer_id": reviewer,
    }


def approvals(sections: list[ExtractedSection]) -> list[Event]:
    """Synthetic in-memory approvals: one standard review, or two sensitive reviews + reveals."""
    events: list[Event] = []
    minute = 0
    for s in sections:
        if s.state is SectionState.QUARANTINED:
            for reviewer in ("rev-92", "rev-93"):
                minute += 1
                events.append(
                    RevealEvent.model_validate(
                        {**_bind(s, reviewer), "revealed_at": T0 + timedelta(minutes=minute)}
                    )
                )
                minute += 1
                events.append(_approve(s, reviewer, minute, sensitive=True))
        else:
            minute += 1
            events.append(_approve(s, "rev-91", minute, sensitive=False))
    return events


def _approve(s: ExtractedSection, reviewer: str, minute: int, *, sensitive: bool) -> ReviewEvent:
    _counter[0] += 1
    return ReviewEvent.model_validate(
        {
            **_bind(s, reviewer),
            "decision": "approve",
            "review_type": "sensitive" if sensitive else "standard",
            "reasons": ["self-harm"] if sensitive else [],
            "note": f"Synthetic approval {_counter[0]} for retrieval tests only.",
            "reviewed_at": T0 + timedelta(minutes=minute),
        }
    )

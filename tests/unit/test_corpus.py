"""Corpus preparation on synthetic sections, reviewers, reviews and authorship (no approvals)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mitra.ingestion import review
from mitra.ingestion.corpus import (
    ACTIVE_PARAMS,
    CURRENT_PARAMS,
    LEGACY_PARAMS,
    PROPOSED_PARAMS,
    assess_overlap,
    build_corpus,
    chunk_text,
    find_duplicate_groups,
    normalise_text,
    overlap_candidates,
    similarity,
    write_corpus,
)
from mitra.ingestion.document_model import ExtractedSection, SectionState, compute_text_fingerprint
from mitra.ingestion.review_events import Event, RevealEvent, ReviewEvent
from mitra.ingestion.reviewers import ReviewerRegistry, SensitiveCriterion
from mitra.ingestion.rule_authorship import AI_CONTRIBUTION_TEXT, AuthorshipEvent

T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
ALL = [c.value for c in SensitiveCriterion]
RULES_A, RULES_B = "a" * 64, "b" * 64
NBSP, EMSP, COMBINING_ACUTE, E_ACUTE, BREADCRUMB = (
    chr(0xA0),
    chr(0x2003),
    chr(0x301),
    chr(0xE9),
    chr(0x203A),
)

SHARED = (
    "Placeholder practice guidance explains that slow breathing with a steady count can help "
    "a person settle before sleep and that short daily sessions are easier to keep up over time, "
    "especially when they happen at the same hour, in a quiet room, with the phone set aside "
    "and a simple reminder written down the evening before."
)


def registry() -> ReviewerRegistry:
    sens = {"role": "sensitive", "granted_on": "2026-12-01", "attestations": ALL}
    return ReviewerRegistry.model_validate(
        {
            "schema_version": 1,
            "reviewers": [
                {"reviewer_id": "rev-01", "grants": [sens]},
                {
                    "reviewer_id": "rev-10",
                    "grants": [{"role": "standard", "granted_on": "2026-12-01"}],
                },
                {"reviewer_id": "rev-20", "grants": [sens]},
                {"reviewer_id": "rev-21", "grants": [sens]},
            ],
            "contributors": [
                {"contributor_id": "rev-01", "kind": "human"},
                {"contributor_id": "ai-01", "kind": "ai"},
            ],
        }
    )


REG = registry()


def section(
    source: str,
    rule: str,
    text: str,
    *,
    order: int = 1,
    quarantined: bool = False,
    date: str | None = "2024-02",
    rules_sha: str = RULES_A,
) -> ExtractedSection:
    return ExtractedSection.model_validate(
        {
            "section_id": f"{source}#{rule}",
            "source_id": source,
            "source_sha256": "c" * 64,
            "licence_type": "public_domain_us_gov",
            "title": f"{rule} title",
            "text": text,
            "order": order,
            "locator": {
                "kind": "html",
                "heading_id": rule,
                "heading_text": rule,
                "css_path": "main",
            },
            "citation": {
                "publisher": f"{source} publisher",
                "title": f"{source} page",
                "published_date": date,
                "url": f"https://www.{source}.example/page",
                "final_url": f"https://www.{source}.example/page",
                "attribution": "Source: placeholder.",
            },
            "rules": {
                "rules_version": "1.0.0",
                "rules_sha256": rules_sha,
                "extractor_version": "1.0.0",
            },
            "text_sha256": compute_text_fingerprint(text),
            "state": "quarantined" if quarantined else "extracted",
            "flags": {"sensitive_terms": ["self-harm"]} if quarantined else {},
        }
    )


def authorship(*sources_and_shas: tuple[str, str]) -> list[tuple[int, AuthorshipEvent]]:
    return [
        (
            i,
            AuthorshipEvent(
                source_id=src,
                rules_sha256=sha,
                rules_version="1.0.0",
                authors=("rev-01", "ai-01"),
                attested_by="rev-01",
                statement="Synthetic attestation for corpus tests.",
                ai_contribution=AI_CONTRIBUTION_TEXT,
                attested_at=T0 - timedelta(days=1),
            ),
        )
        for i, (src, sha) in enumerate(sources_and_shas, start=1)
    ]


_n = 0


def _bind(s: ExtractedSection, rid: str) -> dict[str, Any]:
    return {
        "section_id": s.section_id,
        "text_sha256": s.text_sha256,
        "source_sha256": s.source_sha256,
        "rules_sha256": s.rules.rules_sha256,
        "extractor_version": s.rules.extractor_version,
        "reviewer_id": rid,
    }


def approve(s: ExtractedSection, rid: str, minute: int) -> ReviewEvent:
    global _n
    _n += 1
    sensitive = s.state is SectionState.QUARANTINED
    return ReviewEvent.model_validate(
        {
            **_bind(s, rid),
            "decision": "approve",
            "review_type": "sensitive" if sensitive else "standard",
            "reasons": ["self-harm"] if sensitive else [],
            "note": f"Independent synthetic assessment number {_n} for corpus tests.",
            "reviewed_at": T0 + timedelta(minutes=minute),
        }
    )


def reveal(s: ExtractedSection, rid: str, minute: int) -> RevealEvent:
    return RevealEvent.model_validate(
        {**_bind(s, rid), "revealed_at": T0 + timedelta(minutes=minute)}
    )


def two_sensitive(s: ExtractedSection, start: int = 0) -> list[Event]:
    return [
        reveal(s, "rev-20", start),
        approve(s, "rev-20", start + 1),
        reveal(s, "rev-21", start + 2),
        approve(s, "rev-21", start + 3),
    ]


# ---------------- normalisation ----------------


class TestNormalise:
    def test_idempotent_and_content_preserving(self) -> None:
        raw = (
            "Line"
            + NBSP
            + "one  with   spaces \n\n  - Bullet"
            + EMSP
            + "two\nCafe"
            + COMBINING_ACUTE
        )
        once = normalise_text(raw)
        assert once == "Line one with spaces\n- Bullet two\nCaf" + E_ACUTE
        assert normalise_text(once) == once


# ---------------- duplicates ----------------


class TestDuplicates:
    def test_near_duplicates_across_sources_grouped(self) -> None:
        a = section("src-a", "intro", SHARED + " Extra closing words here.", date="2022-06")
        b = section("src-b", "intro", SHARED, date=None)
        containment, _ = similarity(a.text, b.text)
        assert containment >= 0.6
        (group,) = find_duplicate_groups([a, b])
        assert group.members == (a.section_id, b.section_id)
        assert group.canonical == a.section_id  # dated beats undated
        assert set(group.citations) == {a.section_id, b.section_id}

    def test_canonical_falls_back_to_longer_then_id(self) -> None:
        a = section("src-a", "intro", SHARED)
        b = section("src-b", "intro", SHARED + " A few more words appended at the end.")
        assert find_duplicate_groups([a, b])[0].canonical == b.section_id
        c = section("src-c", "intro", SHARED)
        assert find_duplicate_groups([c, a])[0].canonical == a.section_id

    def test_same_source_never_grouped(self) -> None:
        assert (
            find_duplicate_groups(
                [section("src-a", "x", SHARED), section("src-a", "y", SHARED, order=2)]
            )
            == []
        )

    def test_unrelated_not_grouped(self) -> None:
        other = section(
            "src-b",
            "x",
            "Completely different placeholder content about cooking pasta and rice dishes.",
        )
        assert find_duplicate_groups([section("src-a", "x", SHARED), other]) == []

    def test_deterministic(self) -> None:
        a, b = section("src-a", "intro", SHARED), section("src-b", "intro", SHARED)
        assert find_duplicate_groups([a, b]) == find_duplicate_groups([b, a])


# ---------------- chunking ----------------


class TestChunking:
    def test_whole_lines_packed(self) -> None:
        text = "\n".join(f"- item {i} " + "word " * 8 for i in range(10))
        chunks = chunk_text(text, max_words=25)
        assert all(len(c.split()) <= 25 for c in chunks)
        assert "\n".join(chunks) == normalise_text(text)  # nothing lost or reordered

    def test_label_line_never_ends_a_chunk(self) -> None:
        text = "Intro " + "word " * 15 + "\nStress:\n- " + "item " * 10
        chunks = chunk_text(text, max_words=20)
        assert not any(c.split("\n")[-1].endswith(":") for c in chunks[:-1])
        assert chunks[-1].startswith("Stress:")

    def test_long_line_split_at_sentences(self) -> None:
        line = " ".join(f"Sentence number {i} has five words." for i in range(12))
        chunks = chunk_text(line, max_words=20)
        assert all(len(c.split()) <= 20 for c in chunks)
        assert all(c.endswith(".") for c in chunks)

    def test_single_long_sentence_hard_split(self) -> None:
        chunks = chunk_text("word " * 50, max_words=20)
        assert [len(c.split()) for c in chunks] == [20, 20, 10]


# ---------------- indexability gate ----------------


def corpus(
    sections: list[ExtractedSection], events: list[Event], auth: Any = None, **kw: Any
) -> Any:
    auth = (
        auth
        if auth is not None
        else authorship(*{(s.source_id, s.rules.rules_sha256) for s in sections})
    )
    return build_corpus(sections, events, REG, sorted(auth, key=lambda p: p[0]), **kw)


class TestGate:
    def test_nothing_indexable_without_reviews(self) -> None:
        secs = [
            section("src-a", "x", SHARED),
            section("src-a", "q", SHARED + " q", order=2, quarantined=True),
        ]
        r = corpus(secs, [])
        assert r.chunks == ()
        assert [e.reason for e in r.manifest.sections] == [
            "pending review",
            "pending sensitive review",
        ]

    def test_standard_approval_indexes(self) -> None:
        s = section("src-a", "x", SHARED)
        r = corpus([s], [approve(s, "rev-10", 0)])
        assert r.manifest.counts["indexable_chunks"] == len(r.chunks) == 1
        assert r.chunks[0].chunk_id == f"{s.section_id}/c000"

    def test_quarantined_needs_two_non_author_approvals(self) -> None:
        q = section("src-a", "q", SHARED, quarantined=True)
        assert corpus([q], two_sensitive(q)[:2]).chunks == ()
        assert len(corpus([q], two_sensitive(q)).chunks) == 1

    def test_quarantined_blocked_without_authorship(self) -> None:
        q = section("src-a", "q", SHARED, quarantined=True)
        r = corpus([q], two_sensitive(q), auth=[])
        assert r.chunks == ()
        assert not r.manifest.sections[0].authorship_established

    def test_author_approvals_do_not_count(self) -> None:
        q = section("src-a", "q", SHARED, quarantined=True)
        events: list[Event] = [
            reveal(q, "rev-01", 0),
            approve(q, "rev-01", 1),
            reveal(q, "rev-20", 2),
            approve(q, "rev-20", 3),
        ]
        assert corpus([q], events).chunks == ()

    def test_stale_approval_not_indexed(self) -> None:
        s = section("src-a", "x", SHARED)
        event = approve(s, "rev-10", 0)
        edited = section("src-a", "x", SHARED + " edited")
        assert corpus([edited], [event]).chunks == ()

    def test_legacy_derive_state_is_never_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def forbidden(*_a: object, **_k: object) -> None:
            raise AssertionError("review.derive_state must not be used by the corpus gate")

        monkeypatch.setattr(review, "derive_state", forbidden)
        monkeypatch.setattr(review, "is_indexable", forbidden)
        s = section("src-a", "x", SHARED)
        assert len(corpus([s], [approve(s, "rev-10", 0)]).chunks) == 1


class TestGroupGate:
    def pair(self) -> tuple[ExtractedSection, ExtractedSection]:
        a = section(
            "src-a", "intro", SHARED + " Closing words for the canonical copy.", date="2022-06"
        )
        b = section("src-b", "intro", SHARED, date=None, rules_sha=RULES_B)
        return a, b

    def test_group_blocked_until_every_member_approved(self) -> None:
        a, b = self.pair()
        r = corpus([a, b], [approve(a, "rev-10", 0)])
        assert r.chunks == ()
        reasons = {e.section_id: e.reason for e in r.manifest.sections}
        assert reasons == {
            a.section_id: "blocked by duplicate group",
            b.section_id: "pending review",
        }

    def test_only_canonical_chunked_with_all_citations(self) -> None:
        a, b = self.pair()
        r = corpus([a, b], [approve(a, "rev-10", 0), approve(b, "rev-20", 1)])
        assert {c.section_id for c in r.chunks} == {a.section_id}
        assert [m.section_id for m in r.chunks[0].also_cited_in] == [b.section_id]
        assert r.chunks[0].also_cited_in[0].citation == b.citation
        reasons = {e.section_id: e.reason for e in r.manifest.sections}
        assert reasons[b.section_id] == "non-canonical duplicate"

    def test_quarantined_member_never_grouped_and_never_leaks(self) -> None:
        a = section("src-a", "intro", SHARED + " Closing words.", date="2022-06")
        q = section("src-b", "intro", SHARED, quarantined=True, rules_sha=RULES_B)
        r = corpus([a, q], [approve(a, "rev-10", 0)])
        assert r.manifest.duplicate_groups == ()
        (cand,) = r.manifest.overlap_candidates
        assert (cand.section_a, cand.section_b, cand.reason) == (
            a.section_id,
            q.section_id,
            "safety_flagged",
        )
        assert {c.section_id for c in r.chunks} == {a.section_id}  # approved section only
        assert q.section_id not in {m.section_id for c in r.chunks for m in c.also_cited_in}

    def test_legacy_params_still_selectable(self) -> None:
        a = section("src-a", "intro", SHARED + " Closing words.", date="2022-06")
        q = section("src-b", "intro", SHARED, quarantined=True, rules_sha=RULES_B)
        r = corpus([a, q], [approve(a, "rev-10", 0)], params=LEGACY_PARAMS)
        assert len(r.manifest.duplicate_groups) == 1  # legacy groups flagged content
        assert r.chunks == ()  # ...and the unapproved member then blocks the group
        assert r.manifest.dedup_method.startswith("shingle5")


# ---------------- chunk metadata, determinism, manifest ----------------


class TestChunksAndManifest:
    def test_metadata_and_citation_preserved(self) -> None:
        s = section("src-a", "x", SHARED)
        (chunk,) = corpus([s], [approve(s, "rev-10", 0)]).chunks
        assert chunk.citation == s.citation
        assert chunk.locator == s.locator
        assert chunk.section_text_sha256 == s.text_sha256
        assert (chunk.rules_sha256, chunk.extractor_version) == (RULES_A, "1.0.0")
        assert chunk.context_header == "src-a page " + BREADCRUMB + " x title"
        assert (chunk.index, chunk.count) == (0, 1)

    def test_multi_chunk_section_ids(self) -> None:
        text = "\n".join(f"- point {i} " + ("filler " * 10).strip() for i in range(8))
        s = section("src-a", "x", text)
        chunks = corpus([s], [approve(s, "rev-10", 0)], max_words=30).chunks
        assert [c.chunk_id for c in chunks] == [
            f"{s.section_id}/c{i:03d}" for i in range(len(chunks))
        ]
        assert {c.count for c in chunks} == {len(chunks)}
        assert len({c.chunk_sha256 for c in chunks}) == len(chunks)

    def test_deterministic_build(self) -> None:
        s = section("src-a", "x", SHARED)
        events: list[Event] = [approve(s, "rev-10", 0)]
        assert corpus([s], events) == corpus([s], events)

    def test_fingerprint_changes_with_approval(self) -> None:
        s = section("src-a", "x", SHARED)
        before = corpus([s], []).manifest.corpus_fingerprint
        after = corpus([s], [approve(s, "rev-10", 0)]).manifest.corpus_fingerprint
        assert before != after

    def test_manifest_has_no_text(self) -> None:
        s = section("src-a", "x", SHARED)
        r = corpus([s], [approve(s, "rev-10", 0)])
        dumped = json.dumps(r.manifest.model_dump(mode="json"))
        assert "slow breathing" not in dumped

    def test_write_corpus(self, tmp_path: Path) -> None:
        s = section("src-a", "x", SHARED)
        r = corpus([s], [approve(s, "rev-10", 0)])
        write_corpus(r, tmp_path / "corpus")
        rows = (tmp_path / "corpus" / "chunks.jsonl").read_text().splitlines()
        assert [json.loads(x)["chunk_id"] for x in rows] == [c.chunk_id for c in r.chunks]
        manifest = json.loads((tmp_path / "corpus" / "manifest.json").read_text())
        assert manifest["counts"]["indexable_chunks"] == 1
        assert "slow breathing" not in (tmp_path / "corpus" / "manifest.json").read_text()

    def test_input_validation(self) -> None:
        s = section("src-a", "x", SHARED)
        with pytest.raises(ValueError, match="duplicate section_id"):
            build_corpus([s, s], [], REG, [])
        with pytest.raises(ValueError, match="max_words"):
            build_corpus([s], [], REG, [], max_words=5)


# ---------------- duplicate-threshold calibration (proposed params; not in use) ----------------

BASE = (
    "Placeholder guidance describes how a calm routine of slow breathing, gentle stretching and "
    "a regular bedtime can help many people feel more settled during busy weeks at work or school, "
    "and suggests starting with five minutes each morning before adding longer sessions later on."
)
DISTINCT_SAME_TOPIC = (
    "Placeholder article about breathing exercises compares box breathing with paced breathing, "
    "explains how researchers measured heart rate in small trials, and notes that the evidence "
    "is still limited, so readers should treat any single study with caution and curiosity."
)


THIRD_TOPIC = (
    "Placeholder note on journaling suggests writing three short lines each evening about what "
    "went well, what felt hard and one small plan for tomorrow, then reading the week back on "
    "Sunday to notice patterns without judging them too harshly or expecting quick change."
)


class TestCalibration:
    def test_genuine_duplicate_grouped(self) -> None:
        a = section("src-a", "x", BASE + " It ends with a short closing remark.", date="2022-06")
        b = section("src-b", "x", BASE, date=None)
        result = assess_overlap(a, b, PROPOSED_PARAMS)
        assert result.relation == "duplicate"
        (group,) = find_duplicate_groups([a, b], PROPOSED_PARAMS)
        assert group.canonical == a.section_id
        assert "shingle4" in group.method

    def test_partial_overlap_is_candidate_not_group(self) -> None:
        half = " ".join(BASE.split()[:28])
        other = half + " " + DISTINCT_SAME_TOPIC
        a, b = section("src-a", "x", other), section("src-b", "x", BASE)
        result = assess_overlap(a, b, PROPOSED_PARAMS)
        assert result.relation == "overlap_candidate"
        assert result.reason == "partial_overlap"
        assert 0.5 <= result.containment < 0.8
        assert find_duplicate_groups([a, b], PROPOSED_PARAMS) == []
        assert [(x, y) for x, y, _ in overlap_candidates([a, b], PROPOSED_PARAMS)] == [
            (a.section_id, b.section_id)
        ]

    def test_same_topic_distinct_content(self) -> None:
        a, b = section("src-a", "x", BASE), section("src-b", "x", DISTINCT_SAME_TOPIC)
        for params in (CURRENT_PARAMS, PROPOSED_PARAMS):
            assert assess_overlap(a, b, params).relation == "distinct"

    def test_short_sections_never_grouped(self) -> None:
        short = "Placeholder tip: breathe slowly and count to four before you answer."
        a, b = section("src-a", "x", short), section("src-b", "x", short)
        result = assess_overlap(a, b, PROPOSED_PARAMS)
        assert (result.relation, result.reason) == ("overlap_candidate", "too_short")
        assert find_duplicate_groups([a, b], PROPOSED_PARAMS) == []
        # the current (in-use) params would group these identical short texts
        assert len(find_duplicate_groups([a, b], CURRENT_PARAMS)) == 1

    @pytest.mark.parametrize("which", ["a", "b", "both"])
    def test_safety_flagged_content_never_merged(self, which: str) -> None:
        a = section("src-a", "x", BASE + " Closing words.", quarantined=which in {"a", "both"})
        b = section("src-b", "x", BASE, quarantined=which in {"b", "both"}, rules_sha=RULES_B)
        result = assess_overlap(a, b, PROPOSED_PARAMS)
        assert (result.relation, result.reason) == ("overlap_candidate", "safety_flagged")
        assert find_duplicate_groups([a, b], PROPOSED_PARAMS) == []

    def test_review_note_flag_also_blocks_merge(self) -> None:
        a = section("src-a", "x", BASE + " Closing words.")
        b = ExtractedSection.model_validate(
            {
                **section("src-b", "x", BASE).model_dump(),
                "state": "quarantined",
                "flags": {"review_note": True},
            }
        )
        assert assess_overlap(a, b, PROPOSED_PARAMS).reason == "safety_flagged"

    def test_groups_preserve_every_citation(self) -> None:
        texts = [BASE + " Closing words one.", BASE + " Closing words two.", BASE]
        secs = [
            section(f"src-{c}", "x", t, date=d)
            for c, t, d in zip("abc", texts, ["2022-06", None, None], strict=True)
        ]
        (group,) = find_duplicate_groups(secs, PROPOSED_PARAMS)
        assert set(group.members) == {s.section_id for s in secs}
        assert group.citations == {s.section_id: s.citation for s in secs}
        events: list[Event] = [approve(s, "rev-10", i) for i, s in enumerate(secs)]
        auth = authorship(*{(s.source_id, s.rules.rules_sha256) for s in secs})
        # build_corpus uses CURRENT params; check citations via the group itself and the gate
        r = build_corpus(secs, events, REG, sorted(auth, key=lambda p: p[0]))
        cited = {m.section_id for c in r.chunks for m in c.also_cited_in} | {
            c.section_id for c in r.chunks
        }
        assert cited == {s.section_id for s in secs}

    def test_same_source_never_compared(self) -> None:
        a, b = section("src-a", "x", BASE), section("src-a", "y", BASE, order=2)
        assert assess_overlap(a, b, PROPOSED_PARAMS).reason == "same_source"

    def test_current_params_unchanged(self) -> None:
        assert (
            CURRENT_PARAMS.shingle,
            CURRENT_PARAMS.containment_min,
            CURRENT_PARAMS.jaccard_min,
        ) == (5, 0.6, 0.5)
        assert not CURRENT_PARAMS.exclude_flagged
        assert CURRENT_PARAMS.candidate_min is None


# ---------------- active configuration and text preservation ----------------


def _chunked_text(result: Any, section_id: str) -> str:
    return "\n".join(c.text for c in result.chunks if c.section_id == section_id)


class TestActiveConfiguration:
    def test_proposed_params_are_the_default(self) -> None:
        assert ACTIVE_PARAMS is PROPOSED_PARAMS
        s = section("src-a", "x", SHARED)
        assert corpus([s], []).manifest.dedup_method == PROPOSED_PARAMS.method

    def test_candidates_in_manifest_are_never_merged_or_removed(self) -> None:
        half = " ".join(BASE.split()[:28])
        a = section("src-a", "x", half + " " + DISTINCT_SAME_TOPIC)
        b = section("src-b", "x", BASE, rules_sha=RULES_B)
        r = corpus([a, b], [approve(a, "rev-10", 0), approve(b, "rev-20", 1)])
        (cand,) = r.manifest.overlap_candidates
        assert cand.reason == "partial_overlap"
        assert 0.5 <= cand.containment < 0.8
        assert 0 <= cand.jaccard < 0.5
        assert r.manifest.duplicate_groups == ()
        assert r.manifest.counts["overlap_candidates"] == 1
        for s in (a, b):  # both sections fully indexed, each with its own citation
            assert _chunked_text(r, s.section_id) == normalise_text(s.text)
            assert {c.citation for c in r.chunks if c.section_id == s.section_id} == {s.citation}

    def test_no_text_lost_across_mixed_corpus(self) -> None:
        """Every approved, non-grouped section is indexed in full; nothing is silently dropped."""
        half = " ".join(BASE.split()[:28])
        short = "Placeholder tip: breathe slowly and count to four before you answer."
        secs = [
            section("src-a", "base", BASE, date="2022-06"),
            section("src-b", "partial", half + " " + DISTINCT_SAME_TOPIC, rules_sha=RULES_B),
            section(
                "src-c",
                "topic",
                THIRD_TOPIC,
                rules_sha="d" * 64,
            ),
            section("src-d", "short1", short, rules_sha="e" * 64),
            section("src-e", "short2", short, rules_sha="f" * 64),
        ]
        events: list[Event] = [approve(s, "rev-10", i) for i, s in enumerate(secs)]
        r = corpus(secs, events)
        assert r.manifest.duplicate_groups == ()
        for s in secs:
            assert _chunked_text(r, s.section_id) == normalise_text(s.text), s.section_id
        reasons = sorted(c.reason for c in r.manifest.overlap_candidates)
        assert "too_short" in reasons
        assert "partial_overlap" in reasons

    def test_genuine_group_keeps_all_citations_and_canonical_text(self) -> None:
        a = section("src-a", "x", BASE + " It ends with a short closing remark.", date="2022-06")
        b = section("src-b", "x", BASE, date=None, rules_sha=RULES_B)
        r = corpus([a, b], [approve(a, "rev-10", 0), approve(b, "rev-20", 1)])
        (group,) = r.manifest.duplicate_groups
        assert group.citations == {a.section_id: a.citation, b.section_id: b.citation}
        assert _chunked_text(r, a.section_id) == normalise_text(a.text)
        # the non-canonical text is (almost) entirely contained in the canonical text
        containment, _ = similarity(b.text, a.text, PROPOSED_PARAMS.shingle)
        assert containment >= PROPOSED_PARAMS.containment_min
        assert {m.section_id for c in r.chunks for m in c.also_cited_in} == {b.section_id}
        assert all(c.also_cited_in[0].citation == b.citation for c in r.chunks)
        entry = {e.section_id: e for e in r.manifest.sections}[b.section_id]
        assert (entry.reason, entry.duplicate_group) == ("non-canonical duplicate", group.id)

    def test_flagged_sections_never_grouped_even_when_identical(self) -> None:
        q1 = section("src-a", "q", BASE, quarantined=True)
        q2 = section("src-b", "q", BASE, quarantined=True, rules_sha=RULES_B)
        r = corpus([q1, q2], two_sensitive(q1) + two_sensitive(q2, start=10))
        assert r.manifest.duplicate_groups == ()
        assert [c.reason for c in r.manifest.overlap_candidates] == ["safety_flagged"]
        for s in (q1, q2):  # both approved by two non-authors: each indexed in full
            assert _chunked_text(r, s.section_id) == normalise_text(s.text)

    def test_candidates_change_the_fingerprint(self) -> None:
        a = section("src-a", "x", BASE)
        b = section("src-b", "x", BASE, quarantined=True, rules_sha=RULES_B)
        alone = corpus([a], []).manifest.corpus_fingerprint
        with_candidate = corpus([a, b], []).manifest.corpus_fingerprint
        assert alone != with_candidate

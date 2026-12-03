"""RAG retrieval engine tests. All data is SYNTHETIC (see synthetic_rag.py); no network, no keys."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, ClassVar

import pytest
import synthetic_rag as sr
from pydantic import ValidationError

from mitra.eval.retrieval import EvalCase, evaluate, ndcg_at_k, recall_at_k, reciprocal_rank
from mitra.ingestion import review
from mitra.ingestion.document_model import ExtractedSection
from mitra.ingestion.review_events import ReviewEvent
from mitra.rag import retriever as retriever_module
from mitra.rag.config import RetrievalConfig
from mitra.rag.embeddings import EmbeddingError, HashingEmbedder, embed_in_batches
from mitra.rag.fusion import reciprocal_rank_fusion
from mitra.rag.index import IndexEligibilityError, RetrievalIndex, build_index
from mitra.rag.rerank import LexicalOverlapReranker, RerankError, safe_rerank
from mitra.rag.retriever import USAGE_NOTE, HybridRetriever, RagResult, RetrievalFilters
from mitra.rag.sparse import BM25Index
from mitra.rag.tokenize import tokenize
from mitra.rag.vector_store import InMemoryVectorStore

EMB = HashingEmbedder()
REG = sr.registry()


def make_index(
    sections: list[ExtractedSection] | None = None,
    *,
    approve: Sequence[ExtractedSection] | None = None,
    config: RetrievalConfig | None = None,
) -> RetrievalIndex:
    secs = sections if sections is not None else sr.load_fixture()[0]
    approved = list(approve) if approve is not None else secs
    return build_index(
        secs,
        sr.approvals(approved),
        REG,
        sr.authorship(secs),
        embedder=EMB,
        label="synthetic",
        config=config,
    )


def retriever(index: RetrievalIndex | None = None, reranker: Any = None) -> HybridRetriever:
    return HybridRetriever(
        index if index is not None else make_index(), EMB, reranker or LexicalOverlapReranker()
    )


# ---------------- tokenizer, embeddings ----------------


class TestTokenizeAndEmbed:
    def test_tokenizer_reproducible(self) -> None:
        text = "The person" + chr(0x2019) + "s TIPP skills, don't Stop!"
        assert tokenize(text) == ["person", "tipp", "skills", "don't", "stop"]
        assert tokenize(text) == tokenize(text)

    def test_hashing_embedder_deterministic_and_normalised(self) -> None:
        a, b = EMB.embed(["slow breathing exercise", "slow breathing exercise"])
        assert a == b
        assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0)
        assert EMB.model_id == "hashing-v1-tok1-d512"

    def test_empty_text_gives_zero_vector(self) -> None:
        (vec,) = EMB.embed(["the and of"])
        assert set(vec) == {0.0}

    def test_batching_and_validation(self) -> None:
        vecs = embed_in_batches(EMB, [f"text {i}" for i in range(10)], batch_size=3)
        assert len(vecs) == 10

        class Broken:
            model_id, dim = "broken", 4

            def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
                return [(float("nan"),) * 4 for _ in texts]

        class Short(Broken):
            def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
                return [(0.0,) * 3 for _ in texts]

        class Raises(Broken):
            def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
                raise ConnectionError("secret text in provider error")

        with pytest.raises(EmbeddingError, match="non-finite"):
            embed_in_batches(Broken(), ["x"])
        with pytest.raises(EmbeddingError, match="dimension"):
            embed_in_batches(Short(), ["x"])
        with pytest.raises(EmbeddingError) as info:
            embed_in_batches(Raises(), ["x"])
        assert "secret" not in str(info.value)
        with pytest.raises(ValueError, match="batch_size"):
            embed_in_batches(EMB, ["x"], batch_size=0)


# ---------------- BM25 and dense independently ----------------


class TestBM25:
    DOCS: ClassVar[list[tuple[str, list[str]]]] = [
        ("d1", tokenize("box breathing count four hold four")),
        ("d2", tokenize("sleep routine dark cool bedroom")),
        ("d3", tokenize("breathing walking mindful steps breath")),
    ]

    def test_ranking_and_idf(self) -> None:
        index = BM25Index(self.DOCS, k1=1.5, b=0.75)
        hits = index.search(tokenize("box breathing"), 10)
        assert [h[0] for h in hits] == ["d1", "d3"]  # "box" is rare, so d1 wins
        assert hits[0][1] > hits[1][1] > 0

    def test_no_match_and_allowed(self) -> None:
        index = BM25Index(self.DOCS, k1=1.5, b=0.75)
        assert index.search(tokenize("pizza"), 10) == []
        assert [h[0] for h in index.search(tokenize("breathing"), 10, {"d3"})] == ["d3"]

    def test_deterministic_ties_and_duplicates(self) -> None:
        index = BM25Index([("b", ["x"]), ("a", ["x"])], k1=1.5, b=0.75)
        assert [h[0] for h in index.search(["x"], 10)] == ["a", "b"]
        with pytest.raises(ValueError, match="duplicate"):
            BM25Index([("a", ["x"]), ("a", ["y"])], k1=1.5, b=0.75)

    def test_empty_index(self) -> None:
        assert BM25Index([], k1=1.5, b=0.75).search(["x"], 5) == []


class TestDense:
    def test_cosine_ranking_and_filter(self) -> None:
        store = InMemoryVectorStore(3)
        store.upsert([("a", (1.0, 0.0, 0.0)), ("b", (0.7, 0.7, 0.0)), ("c", (0.0, 0.0, 1.0))])
        hits = store.query((1.0, 0.1, 0.0), 3)
        assert [h[0] for h in hits] == ["a", "b", "c"]
        assert [h[0] for h in store.query((1.0, 0.0, 0.0), 3, {"c"})] == ["c"]

    def test_dimension_checks(self) -> None:
        store = InMemoryVectorStore(3)
        with pytest.raises(ValueError, match="dimension"):
            store.upsert([("a", (1.0, 0.0))])
        with pytest.raises(ValueError, match="dimension"):
            store.query((1.0,), 1)

    def test_paraphrase_closer_than_unrelated(self) -> None:
        a, b, c = EMB.embed(
            ["paced breathing exercise", "breathing exercises with a pace", "tax deadline"]
        )
        dot = lambda x, y: sum(p * q for p, q in zip(x, y, strict=True))  # noqa: E731
        assert dot(a, b) > dot(a, c)


# ---------------- RRF ----------------


class TestFusion:
    def test_rrf_formula(self) -> None:
        fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
        assert math.isclose(fused["a"], 1 / 61)
        assert math.isclose(fused["b"], 1 / 62 + 1 / 61)
        assert math.isclose(fused["c"], 1 / 62)

    def test_rrf_order_and_ties(self) -> None:
        assert [i for i, _ in reciprocal_rank_fusion([["a", "b"], ["b", "a"]])] == ["a", "b"]
        assert [i for i, _ in reciprocal_rank_fusion([["b", "c"], ["c", "b"]])] == ["b", "c"]

    def test_rrf_validation(self) -> None:
        with pytest.raises(ValueError, match="k must"):
            reciprocal_rank_fusion([["a"]], k=0)
        with pytest.raises(ValueError, match="duplicate"):
            reciprocal_rank_fusion([["a", "a"]])
        assert reciprocal_rank_fusion([]) == []


# ---------------- reranker ----------------


class TestReranker:
    def test_lexical_scores(self) -> None:
        scores = LexicalOverlapReranker().score(
            "box breathing", ["box breathing here", "breathing only", "none"]
        )
        assert scores == [1.0, 0.5, 0.0]

    def test_reranker_orders_results(self) -> None:
        class Reverse:
            model_id = "reverse"

            def score(self, query: str, passages: Sequence[str]) -> list[float]:
                return [0.4 + 0.5 * i / max(len(passages), 1) for i in range(len(passages))]

        result = retriever(reranker=Reverse()).retrieve("breathing", top_k=3)
        scores = [h.rerank_score or 0 for h in result.hits]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize(
        "bad",
        [
            lambda q, p: (_ for _ in ()).throw(RuntimeError("boom")),
            lambda q, p: [0.5],
            lambda q, p: [2.0] * len(p),
            lambda q, p: [float("nan")] * len(p),
        ],
    )
    def test_failure_falls_back_to_fused_order(self, bad: Any) -> None:
        class Bad:
            model_id = "bad"

            def score(self, query: str, passages: Sequence[str]) -> list[float]:
                result: list[float] = bad(query, passages)
                return result

        with pytest.raises(RerankError):
            safe_rerank(Bad(), "q", ["a", "b"])
        result = retriever(reranker=Bad()).retrieve("box breathing four", top_k=3)
        assert result.reranker_fallback
        assert result.hits[0].section_id == "synthetic-wellness#box-breathing"
        assert all(h.rerank_score is None and h.bm25_score for h in result.hits)

    def test_fallback_still_abstains_without_lexical_match(self) -> None:
        class Raises:
            model_id = "raises"

            def score(self, query: str, passages: Sequence[str]) -> list[float]:
                raise RuntimeError("x")

        result = retriever(reranker=Raises()).retrieve("best toppings for homemade pizza")
        assert result.abstained


# ---------------- retriever: hybrid, filters, thresholds ----------------


class TestRetriever:
    def test_hybrid_end_to_end(self) -> None:
        result = retriever().retrieve("tense and release muscles to relax")
        assert not result.abstained
        assert result.hits[0].section_id == "synthetic-skills#muscle-relaxation"
        top = result.hits[0]
        assert top.bm25_score is not None
        assert top.dense_score is not None
        assert top.rrf_score > 0
        assert result.usage_note == USAGE_NOTE

    def test_deterministic(self) -> None:
        r = retriever()
        assert r.retrieve("grounding when overwhelmed") == r.retrieve("grounding when overwhelmed")

    def test_top_k(self) -> None:
        result = retriever().retrieve("breathing walking sleep", top_k=2)
        assert len(result.hits) <= 2
        with pytest.raises(ValueError, match="top_k"):
            retriever().retrieve("breathing", top_k=0)

    def test_metadata_filters(self) -> None:
        r = retriever()
        only = r.retrieve("breathing", filters=RetrievalFilters(source_ids=("synthetic-activity",)))
        assert {h.source_id for h in only.hits} == {"synthetic-activity"}
        excluded = r.retrieve(
            "box breathing", filters=RetrievalFilters(exclude_source_ids=("synthetic-wellness",))
        )
        assert "synthetic-wellness" not in {h.source_id for h in excluded.hits}
        none = r.retrieve("breathing", filters=RetrievalFilters(licence_types=("cc_by_4_0",)))
        assert (none.abstained, none.abstain_reason) == (True, "filtered_out")
        sect = r.retrieve(
            "breathing", filters=RetrievalFilters(section_ids=("synthetic-wellness#box-breathing",))
        )
        assert [h.section_id for h in sect.hits] == ["synthetic-wellness#box-breathing"]

    @pytest.mark.parametrize(
        ("query", "reason"),
        [
            ("best toppings for homemade pizza", {"below_threshold", "no_candidates"}),
            ("the and of", {"empty_query"}),
            ("", {"empty_query"}),
            ("x" * 2001, {"invalid_query"}),
        ],
    )
    def test_abstention(self, query: str, reason: set[str]) -> None:
        result = retriever().retrieve(query)
        assert result.abstained
        assert result.hits == ()
        assert result.abstain_reason in reason

    def test_stricter_threshold_abstains(self) -> None:
        strict = RetrievalConfig(min_rerank_score=1.0)
        result = retriever(make_index(config=strict)).retrieve(
            "tips for falling asleep and a bedtime routine"
        )
        assert result.abstained

    def test_embedder_mismatch_refused(self) -> None:
        with pytest.raises(ValueError, match="embedder"):
            HybridRetriever(make_index(), HashingEmbedder(dim=256), LexicalOverlapReranker())

    def test_query_text_never_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        records: list[tuple[str, dict[str, Any]]] = []

        class Recorder:
            def info(self, event: str, **kw: Any) -> None:
                records.append((event, kw))

        monkeypatch.setattr(retriever_module, "log", Recorder())
        retriever().retrieve("I feel overwhelmed and need grounding")
        assert [e for e, _ in records] == ["rag_retrieval"]
        assert "overwhelmed" not in repr(records)
        assert set(records[0][1]) == {
            "hits",
            "abstained",
            "reason",
            "reranker_fallback",
            "dense_status",
        }

    def test_result_model_invariants(self) -> None:
        base: dict[str, Any] = {
            "index_label": "synthetic",
            "index_fingerprint": "f",
            "config_fingerprint": "c",
            "embedder_id": "e",
            "reranker_id": "r",
        }
        with pytest.raises(ValidationError, match="abstain"):
            RagResult(abstained=False, **base)
        with pytest.raises(ValidationError, match="abstain_reason"):
            RagResult(abstained=True, **base)


# ---------------- citations and provenance ----------------


class TestCitations:
    def test_every_hit_carries_its_chunk_provenance(self) -> None:
        index = make_index()
        result = retriever(index).retrieve("CBT worksheet for automatic thoughts", top_k=5)
        assert result.hits
        for hit in result.hits:
            chunk = index.chunks[hit.chunk_id]
            assert hit.citation == chunk.citation
            assert hit.locator == chunk.locator
            assert hit.section_id == chunk.section_id
            assert hit.source_id == chunk.source_id
            assert hit.chunk_sha256 == chunk.chunk_sha256
            assert hit.section_text_sha256 == chunk.section_text_sha256
            assert hit.text == chunk.text
            assert hit.citation.attribution

    def test_overlap_candidates_keep_independent_citations(self) -> None:
        base = sr.load_fixture()[0][0]  # box breathing
        half = " ".join(base.text.split()[:30])
        other = sr.make_section(
            "synthetic-other#paced",
            "Paced breathing",
            half + " A different closing paragraph about counting slowly and resting the shoulders "
            "while sitting in a supportive chair near a window for several quiet minutes.",
            date=None,
        )
        index = make_index([base, other])
        assert index.manifest.duplicate_groups == ()
        assert [c.reason for c in index.manifest.overlap_candidates] == ["partial_overlap"]
        result = retriever(index).retrieve("breathe in for four and hold", top_k=5)
        cited = {h.section_id: h.citation for h in result.hits}
        assert cited == {base.section_id: base.citation, other.section_id: other.citation}
        assert all(h.also_cited_in == () for h in result.hits)


# ---------------- eligibility gate ----------------


class TestEligibility:
    def test_unapproved_sections_never_indexed(self) -> None:
        secs = sr.load_fixture()[0]
        index = make_index(secs, approve=secs[:3])
        assert {c.section_id for c in index.chunks.values()} == {s.section_id for s in secs[:3]}
        result = retriever(index).retrieve("DBT opposite action skill")
        assert all(h.section_id in {s.section_id for s in secs[:3]} for h in result.hits)

    def test_no_reviews_means_empty_index_and_abstention(self) -> None:
        index = make_index(approve=[])
        assert len(index) == 0
        assert retriever(index).retrieve("box breathing").abstain_reason == "empty_index"

    def test_quarantined_needs_two_sensitive_approvals(self) -> None:
        q = sr.make_section(
            "synthetic-q#safety",
            "Safety",
            "Synthetic quarantined placeholder about steady breathing practice and rest.",
            quarantined=True,
        )
        one = build_index(
            [q], sr.approvals([q])[:2], REG, sr.authorship([q]), embedder=EMB, label="synthetic"
        )
        assert len(one) == 0
        both = build_index(
            [q], sr.approvals([q]), REG, sr.authorship([q]), embedder=EMB, label="synthetic"
        )
        assert len(both) == 1
        none = build_index([q], sr.approvals([q]), REG, [], embedder=EMB, label="synthetic")
        assert len(none) == 0  # authorship not established

    def test_rejected_section_not_indexed(self) -> None:
        secs = sr.load_fixture()[0][:1]
        events = sr.approvals(secs)
        approval = events[0]
        assert isinstance(approval, ReviewEvent)
        reject = ReviewEvent.model_validate(
            {
                **approval.model_dump(),
                "reviewer_id": "rev-92",
                "decision": "reject",
                "note": "Synthetic rejection for retrieval tests only.",
                "reviewed_at": approval.reviewed_at + timedelta(minutes=5),
            }
        )
        index = build_index(
            secs, [*events, reject], REG, sr.authorship(secs), embedder=EMB, label="synthetic"
        )
        assert len(index) == 0

    def test_real_and_synthetic_never_mixed(self) -> None:
        secs = sr.load_fixture()[0]
        with pytest.raises(IndexEligibilityError, match="synthetic_in_real"):
            build_index(
                secs, sr.approvals(secs), REG, sr.authorship(secs), embedder=EMB, label="real"
            )
        real_like = sr.make_section("nimh-real#x", "X", "Placeholder text about calm breathing.")
        with pytest.raises(IndexEligibilityError, match="real_in_synthetic"):
            build_index([real_like], [], REG, [], embedder=EMB, label="synthetic")

    def test_crisis_contact_never_enters_index(self) -> None:
        crisis = sr.make_section(
            "synthetic-crisis#x",
            "Help",
            "If you are struggling, call or text 988 for support any time.",
        )
        with pytest.raises(IndexEligibilityError, match="forbidden_content"):
            build_index(
                [crisis],
                sr.approvals([crisis]),
                REG,
                sr.authorship([crisis]),
                embedder=EMB,
                label="synthetic",
            )

    def test_legacy_review_functions_never_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def forbidden(*_a: object, **_k: object) -> None:
            raise AssertionError("legacy review gate used")

        monkeypatch.setattr(review, "derive_state", forbidden)
        monkeypatch.setattr(review, "is_indexable", forbidden)
        assert len(make_index()) == 13


# ---------------- evaluation ----------------


class TestEvaluation:
    def test_metric_functions(self) -> None:
        assert recall_at_k(["a", "b", "c"], ["c", "d"], 2) == 0.0
        assert recall_at_k(["a", "b", "c"], ["c", "d"], 3) == 0.5
        assert reciprocal_rank(["x", "a"], ["a"]) == 0.5
        assert reciprocal_rank(["x"], ["a"]) == 0.0
        assert math.isclose(ndcg_at_k(["a", "x"], ["a"], 5), 1.0)
        assert math.isclose(ndcg_at_k(["x", "a"], ["a"], 5), 1 / math.log2(3))

    def test_synthetic_eval_report(self) -> None:
        """Offline baseline (hashing + lexical): direct queries found, unanswerables abstained."""
        _, cases = sr.load_fixture()
        direct = [c for c in cases if c.case_id.startswith(("q", "u"))]
        report = evaluate(retriever(), direct, k=5)
        assert report.recall_at_k >= 0.9
        assert report.mrr >= 0.85
        assert report.ndcg_at_k >= 0.85
        assert report.unanswerable_abstention_rate == 1.0
        full = evaluate(retriever(), cases, k=5)
        assert full.unanswerable_abstention_rate == 1.0  # never forces a match
        assert len(full.cases) == 34

    def test_eval_on_empty_index(self) -> None:
        report = evaluate(
            retriever(make_index(approve=[])),
            [EvalCase(case_id="a", query="breathing", relevant_sections=("s",))],
        )
        assert (report.recall_at_k, report.answerable_abstention_rate) == (0.0, 1.0)

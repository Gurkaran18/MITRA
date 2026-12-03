# Retrieval calibration readiness

**Current state:**

* The real approved index is **empty**: no section has passed legitimate human review.
* Every retrieval number so far comes from 13 synthetic sections. The current thresholds came
  from keyword-style synthetic queries: dense acceptance 0.62, cross-encoder acceptance 0.10
  (sigmoid), dense floor 0.30.
* Conversational expansion helps recall but trades off correct abstention (`docs/safety_closure.md`
  §3).
* **No threshold may be tuned on synthetic data to claim production performance.**

## Prerequisites before calibrating thresholds

1. **Human-reviewed real corpus.**
   * Sections approved through the existing review workflow (`docs/review_workflow.md`), with
     licence, extraction and authorship records intact.
   * Enough breadth to matter: at least 100 approved sections across the planned skill areas.
     Report coverage gaps.
   * Distractor content must be present (related but non-answering sections), because real
     corpora have near-misses.
2. **Labelled query set over that corpus,** written externally per
   `independent_evaluation_protocol.md`:
   * At least 200 queries; at least 30% are unanswerable from the corpus, including near-topic
     and medical or diagnostic ones.
   * Section-level relevance labels, graded as *answers*, *partially* or *not*, from two
     labellers with κ reported.
   * Split into development (for calibration) and holdout (reported once).
3. **Conversational diversity.**
   * Long first-person messages, slang, typos, multi-topic and multi-turn excerpts.
   * Third-person and factual questions.
   * Requests that share vocabulary but have a different intent ("write a cover letter").
   * Record which queries would be expanded by `rag/query_rewrite.py`, and evaluate both with and
     without expansion.
4. **Citation correctness labels.** For answerable queries, check that the cited chunk *supports*
   the composed claim, not just that it is relevant (see `entailment_feasibility.md`). Check that
   locators point at the right place in the source document.
5. **Metrics and trade-off reporting.**
   * Recall@K and MRR on answerable queries.
   * **False-answer rate on unanswerable queries** (the key safety metric).
   * False-abstain rate.
   * All with 95% intervals, shown as an operating curve across candidate thresholds rather than a
     single point.
   * The project chooses the operating point **[J]**, ideally capping the false-answer rate first.
6. **Confidence calibration.**
   * Cross-encoder and dense scores are not probabilities. They aren't even comparable across
     query types: expansion lifts cross-encoder scores (`safety_closure.md` §3).
   * Calibrate separately for raw and expanded queries, or calibrate on the final retrieval
     decision.
   * Report reliability diagrams or ECE.
   * Keep *ranking* and *abstention* decisions separate. Today the same cross-encoder score does
     both.
7. **Frozen procedure.**
   * Freeze the model revisions (already pinned) and the corpus fingerprint.
   * Record calibration results in a baseline manifest (`scripts/baseline_manifest.py`).
   * Re-run whenever the corpus changes.

## What stays out of scope until then

* Changing `dense_accept_score`, `min_dense_score` or the cross-encoder threshold.
* Claiming any real-corpus Recall@K.
* Replacing the reranker. A conversational or question-trained reranker could be evaluated
  alongside, under the same protocol, after approval.

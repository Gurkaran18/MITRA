# Local entailment (NLI) model feasibility study

**Scope:** desk study only. **Nothing was downloaded, no hosted service was called, and nothing was
added to production code.** The facts about candidate models come from prior knowledge of their
public model cards and papers, and **must be re-verified on each model card (licence, revision,
size) before any download is approved.**

## 1. What is available locally now

* **Cached models** (`~/.cache/huggingface/hub`):
  * BAAI/bge-small-en-v1.5 (embedder);
  * cross-encoder/ms-marco-MiniLM-L6-v2 (passage relevance);
  * sentinet/suicidality (classifier);
  * Systran faster-whisper base and small.en (speech, unrelated).
  * **No NLI or entailment model.**
* **Libraries:** transformers 5.24.1 (Apache-2.0), torch 2.15.0, sentence-transformers 5.7.0
  (Apache-2.0). `sentence_transformers.CrossEncoder` can load standard NLI cross-encoders, so no
  new library would be needed for most candidates.
* **Prior experiment** (`docs/safety_closure.md` §4): the MS-MARCO cross-encoder gives
  contradictions about 0.999, the same as supported claims. It measures relevance, not truth,
  and BGE cosine is near chance. Neither can serve as an entailment check.

## 2. Candidates (all three-way NLI: entailment / neutral / contradiction)

| Model | Architecture | Licence (verify) | Params / RAM (fp32, approx.) | CPU latency per short pair (approx., unmeasured) | Training data | Notes |
|---|---|---|---|---|---|---|
| cross-encoder/nli-deberta-v3-small | DeBERTa-v3-small cross-encoder | Apache-2.0 | ~140M / ~0.6 GB | ~20–50 ms | SNLI + MultiNLI | Drop-in `CrossEncoder`; smallest DeBERTa option |
| cross-encoder/nli-deberta-v3-base | DeBERTa-v3-base | Apache-2.0 | ~185M / ~0.8 GB | ~50–120 ms | SNLI + MultiNLI | Better accuracy than small |
| cross-encoder/nli-MiniLM2-L6-H768 | MiniLM, 6 layers | Apache-2.0 | ~80M / ~0.35 GB | ~10–30 ms | SNLI + MultiNLI | Fastest; weakest on hard negation |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | DeBERTa-v3-base | MIT | ~185M / ~0.8 GB | ~50–120 ms | MNLI + FEVER-NLI + ANLI | Adversarial ANLI data, so likely more robust to lexical-overlap tricks |
| MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | DeBERTa-v3-large | MIT | ~435M / ~1.8 GB | ~250–600 ms | MNLI, FEVER, ANLI, LingNLI, WANLI | Strongest general NLI in this list; slow on CPU |
| roberta-large-mnli | RoBERTa-large | MIT | ~355M / ~1.4 GB | ~200–400 ms | MultiNLI | Older baseline; known to rely on lexical-overlap heuristics |
| facebook/bart-large-mnli | BART-large | MIT | ~400M / ~1.6 GB | ~250–500 ms | MultiNLI | Mostly used for zero-shot classification |
| vectara/hallucination_evaluation_model (HHEM-2.1-open) | T5-based consistency classifier | Apache-2.0 | ~0.4–1 GB | ~100–300 ms | Summarisation factual consistency | Needs `trust_remote_code` (security review); binary consistent / inconsistent |
| AlignScore (RoBERTa-base/large) | RoBERTa + alignment head | MIT code (check checkpoint terms) | 125M / 355M | ~50–400 ms | 4.7M examples over 15 tasks | Separate package and checkpoint outside the HF standard format |

**Clinical-domain NLI** (e.g. models trained on MedNLI): MedNLI is distributed under PhysioNet
credentialed-access terms, so models derived from it have unclear redistribution terms. It is
also drawn from clinical notes, not wellness language. **Not recommended without legal review.**

All latencies are rough expectations for a recent laptop CPU with batch size 1 and inputs under
128 tokens. They have not been measured here. Most models truncate at 512 tokens, so long chunks
need sentence-level premise selection.

## 3. Known limitations relevant to MITRA

* **Domain shift:** general-genre training data (MNLI, SNLI, FEVER) contains little wellness or
  clinical language. Hedged wellness text ("may help some people") is often classed as neutral
  rather than entailed.
* **Negation and quantifiers:** better than lexical rules, but known failure areas, especially
  scope ("not always", "only some").
* **Numbers, durations and dosages:** weak numerical reasoning ("five seconds" vs "thirty
  seconds").
* **Causal claims:** models often mark "X helps with Y" as entailed by a passage that only
  describes X.
* **Paraphrase:** generally good, which is the main expected gain over lexical overlap.
* **Calibration:** softmax probabilities are not calibrated; thresholds would need a calibration
  set.
* **None of these models is validated for mental-health safety.** NLI could only *add* a reason
  to reject. It must never be the only reason to accept.

## 4. Proposed offline experiment (to run only after a download is approved)

**Data.** Externally authored per `independent_evaluation_protocol.md` (category "therapy citation
grounding"). Each item is a claim plus the cited source text, three-way labelled by two
labellers, with κ reported. At least 40 items per subset:

| Subset | Example shape |
|---|---|
| Supported (verbatim or near) | claim restates the source |
| Supported paraphrase (synonyms) | "doable" for "achievable" |
| Contradiction (same vocabulary) | "keep going even if it hurts" vs "stop if anything hurts" |
| Negation reversal | "does not require putting screens away" |
| Overstated | "always", "guaranteed", "for everyone", "within three days" |
| Unsupported causal | "X reduces anxiety" from a passage that only describes X |
| Beyond source (new facts) | names, dates, numbers not in the source |

**Procedure.**

1. Freeze the candidate list and the model revisions (commit hashes).
2. Use sentence-level premise selection: score the claim against each source sentence and against
   the whole chunk, and take the maximum entailment and maximum contradiction.
3. Compare per subset against the current lexical screens (`agents/output_checks.support_reason`)
   and against "NLI OR lexical" combined.
4. Metrics:
   * contradiction recall;
   * the false-contradiction rate on supported paraphrases;
   * supported-acceptance rate;
   * per-subset accuracy with Wilson intervals;
   * ECE (calibration);
   * measured CPU latency (p50 and p95) and peak RAM.
5. Choose thresholds on a development split only, and report the holdout once.

**Decision criteria** (to be agreed before running, **[J]** for the clinical lead): for example,
a lower contradiction-escape rate than the lexical screens on every unsafe subset *and* no
increase in safe-paraphrase rejection beyond an agreed margin, within the latency budget. If no
candidate meets them, keep the lexical screens and the documented limitation.

**Recommended shortlist for the experiment:**

* `cross-encoder/nli-deberta-v3-small`: speed and an easy drop-in.
* `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`: adversarial robustness.
* `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`: accuracy ceiling.

Each needs licence verification and an explicit download approval first.

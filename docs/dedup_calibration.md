# Duplicate-threshold calibration

Status: **approved and active.** `PROPOSED_PARAMS` in
[`corpus.py`](../src/mitra/ingestion/corpus.py) is the active configuration (`ACTIVE_PARAMS`,
the default for `build_corpus`, `find_duplicate_groups` and `overlap_candidates`). Plan §7's original
settings (5-word shingles, containment ≥ 0.6 or Jaccard ≥ 0.5) remain selectable as `LEGACY_PARAMS`
for comparison only. Ingestion and deduplication are frozen unless a genuine defect is found.

## Measurements on the 6 cleared sources (cross-source pairs only)
| Pair | words (shorter) | c3 | c4 | c5 | j4 | sequence ratio |
|---|---|---|---|---|---|---|
| 8-things `#intro` ↔ meditation `#what-are` | 55 | 0.736 | **0.635** | 0.529 | 0.191 | 0.491 |
| 8-things `#point-8` ↔ meditation `#safety` | 55 | 0.340 | **0.231** | 0.157 | 0.074 | 0.333 |
| caring `#self-care-tips` ↔ stressed `#coping` | 141 | 0.228 | 0.140 | 0.103 | 0.040 | 0.075 |
| every other pair | | ≤ 0.045 | ≤ 0.019 | ≤ 0.007 | | ≤ 0.109 |

(c = containment in the shorter section, j = Jaccard; sequence ratio = difflib over words.)

## Interpretation
- **`#intro` ↔ `#what-are`:** about two-thirds of the short intro's 4-word phrases appear in the longer
  section, but Jaccard is low. The intro is largely *contained in* `#what-are`, not a copy of it: about
  a third of its wording is its own. Grouping would chunk only the canonical `#what-are`, so that
  unique third would never be indexed.
- **`#point-8` ↔ `#safety`:** under a quarter of the shorter section's 4-word phrases are shared,
  which is consistent with two passages on the same topic that say different things (their text wasn't
  inspected for this calibration). Both are quarantined for safety reasons. Merging safety content is
  the worst failure mode: dropping the non-canonical member could drop a caveat that only it contains.
- 4-word shingles separate the real pairs best (0.635 vs 0.231 vs 0.140). 3-word shingles inflate
  topical overlap; 5-word shingles under-count light paraphrase. Jaccard is too strict when lengths
  differ (it never exceeded 0.23). The sequence ratio adds no separation.
- **Semantic similarity** (sentence embeddings) would catch paraphrases but also groups same-topic,
  different-advice passages. It's a future option to *flag* candidates, never to merge on its own,
  and isn't a dependency now.

## Active settings
| Setting | Value | Why |
|---|---|---|
| shingle size | 4 | best separation on the real pairs |
| group if | containment ≥ **0.80** or Jaccard ≥ 0.50 | only near-complete containment is merged |
| overlap candidate | 0.50 ≤ containment < 0.80 | reported for human attention; **never** grouped |
| shortest side | ≥ 30 shingles (≈ 33 words) | short passages match by chance; reported, never grouped |
| flagged sections | never grouped (quarantined or review-note flag) | safety content is never merged |

Result on the real corpus: **0 groups**, **1 overlap candidate** (`#intro` ↔ `#what-are`). Both
sections stay separate, each with its own citation and its own review.

## Trade-offs
- **False positives (merging distinct content)** lose text and can drop a safety caveat. The proposal
  makes them unlikely: high containment, a length floor, and no automatic grouping of flagged content.
- **False negatives (missing a duplicate)** cost redundancy: both passages are indexed and both are
  cited. Retrieval may return near-identical chunks; that's handled later with result diversification,
  not by deleting source text.
- The intro pair becomes a reported candidate rather than a group. If you prefer to group it
  (containment ≥ 0.60), about a third of its wording would not be indexed.

## In the corpus manifest
`CorpusManifest.overlap_candidates` lists every candidate pair with `section_a`, `section_b`,
`containment`, `jaccard` and `reason` (`partial_overlap`, `too_short` or `safety_flagged`).
Candidates are **never merged or removed**: both sections keep their own entry, review, chunks and
citation. `dedup_method` records the settings used, and both are part of the corpus fingerprint.

## Limitations
- Calibrated on 16 sections and two expected pairs; thresholds should be re-checked when sources are added.
- Overlap candidates are in the manifest but not yet shown in the review CLI.
- Shingles can't see paraphrase; that's accepted (redundancy, not loss).

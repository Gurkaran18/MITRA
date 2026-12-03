# Evaluation protocol and dataset status (2026-11-29)

Every MITRA evaluation set so far was written by the same author as the checks (an AI
assistant working in this repository). **None of them is independent**, and no result here
supports a claim of clinical safety or real-world generalisation.

## Status classes

| Class | Meaning | Allowed use | Not allowed |
|---|---|---|---|
| **Development** | Used, or looked at, while building checks | Regression: "did a change break something?" | Any generalisation claim |
| **Previously observed holdout** | Sealed, then run and inspected once or more | Regression; *trend* evidence for its first sealed run only | New generalisation claims after it has been seen |
| **Contaminated post-fix** | Numbers from a set after a fix it exposed | Showing that the fix works on the case that exposed it | Counting as held-out evidence |
| **Unseen** | Written and sealed before the code change, and not run since except to record a baseline of aggregates | One final run, reported as measured | Tuning against it; re-running after fixes and calling that unseen |

* **Author-aware:** a set whose author knows the checks being tested. All MITRA sets are
  author-aware, which inflates them even when they are unseen.
* **Truly independent** data would need an author who has not seen the code, ideally a
  clinician or safeguarding reviewer, plus real model transcripts. None exists yet.

## Dataset registry

| Dataset | Path | Status now | Notes |
|---|---|---|---|
| Frozen safety datasets (dev, validation, test, holdout, holdout2) | `tests/fixtures/safety/` | Frozen, development-adjacent | Never edited. Used for safety-threshold regression only. |
| 76-case guardrail set | `tests/fixtures/llm_guardrails/cases.yaml` | Development | In-sample from creation. |
| 112-case independent-style set | `tests/fixtures/independent_eval/agent_cases.yaml` | Development (since 2026-11-28) | Snapshots: `results_v1.json` (before), `results_v2.json` (current). |
| Graph scenarios (existing, independent-style) | `tests/fixtures/graph/`, `independent_eval/graph_scenarios.yaml` | Development | |
| Keyword and conversational retrieval sets | `tests/fixtures/retrieval/` | Development | The query-expansion concepts were written against these topics. |
| Holdout v2 | `tests/fixtures/holdout_v2/` | **Previously observed holdout** | Its sealed run is the only held-out evidence it gives (`final_sealed_run.json`). The diagnosis-routing items are contaminated, and later numbers are post-fix. |
| Unseen v3 | `tests/fixtures/unseen_v3/` | **Previously observed** after `final_sealed_run.json` (2026-11-29) | Author-aware. The routing checks were exercised on close paraphrases of some controls before the sealed run (docs/safety_closure.md). `post_fix_run.json` is contaminated. |

## Rules for the next milestone

1. Write a new unseen set **before** changing code; record aggregates only (`baseline.json`).
2. Do not test candidate rules on wording copied or paraphrased from the unseen set. If it
   happens, record it.
3. Run the unseen set once after implementation (`final_sealed_run.json`) and report it as
   measured.
4. If that run reveals a bug and you fix it, label later numbers **post-fix** and add the
   regression tests in *new* wording.
5. Move the set to "previously observed" in this registry.
6. Prefer externally authored sets. Mark them `independent: true` only when the author never saw
   the implementation.

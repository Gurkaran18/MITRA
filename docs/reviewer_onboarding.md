# Onboarding independent human reviewers

This describes the legitimate path from today's state (no reviewers, no review log) to the first
approved section. Nothing here has been done yet. No step may be automated or performed by an AI
contributor, and developers must not create reviewers, review events or approvals on anyone's behalf.

Related: [review_workflow.md](review_workflow.md) (rules), [review_queue.md](review_queue.md)
(what needs review), [safety_template_review.md](safety_template_review.md) (template review — a
separate task with its own reviewer).

## Roles and constraints
| Role | Can review | Criteria (self-attested, `data/reviewers.yaml`) |
|---|---|---|
| `standard` | the 11 extracted sections | none beyond being a human with a pseudonymous ID |
| `sensitive` | everything, including the 5 quarantined sections (reveal, sensitive approve/reject) | all four attestations: `safety_rules_read`, `relevant_background`, `workflow_read`, `consents_to_sensitive_material` |

- Quarantined sections need **two different sensitive reviewers**, neither an effective rule author.
  All six rule files list `rev-01` and `ai-01` as authors, so **two people other than the project
  owner** are required.
- Reviewer IDs are pseudonymous (`rev-NN`), never reused, and do not prove identity. Git authorship
  is supplementary evidence only.

## Steps
1. **Recruit** at least two independent sensitive reviewers (and optionally standard reviewers).
   Agree scope, time, how they will run the CLI locally, and that notes must not quote source text.
2. **Assign pseudonymous IDs** (e.g. `rev-02`, `rev-03`). Keep the ID-to-person mapping **outside the
   repository**, restricted to the owner, retained for the corpus's life plus 12 months (D6, D18).
3. **Collect attestations** directly from each sensitive reviewer for the four criteria. Store only
   the ID, role, dates and attestations — no names, employers or certificates (D17).
4. **Grant roles by commit** in `data/reviewers.yaml` (project owner): add a `reviewers` entry with
   `grants: [{role, granted_on, attestations}]` (UTC dates). The loader rejects missing attestations,
   overlapping grants and personal fields. The commit is the audit record of the grant.
5. **Create the review log once, explicitly** (project owner, with approval): the CLI has no `init`
   command by design. Run in Python:
   `from mitra.ingestion import checkpointed_log as cl; cl.init_pair(Path("data/processed/section_reviews.jsonl"), Path("data/processed/section_reviews.head.json"))`.
   Commit both files. They are never recreated automatically; `review_cli recover` handles only
   interrupted writes.
6. **Verify**: `python -m mitra.ingestion.review_cli verify` must report all logs OK.
7. **Review** (each reviewer, on their own machine, with their own ID):
   - `queue --reviewer rev-NN` to see what they may act on;
   - `context SECTION` / `exclusions SECTION` for metadata;
   - standard: `approve|reject SECTION --reviewer rev-NN --note "…"`;
   - sensitive: `reveal SECTION --reviewer rev-NN`, then
     `approve|reject SECTION --reviewer rev-NN --note "…" --reasons <exact reasons>`.
   Every write appends a hash-chained record and updates the head checkpoint; commit them.
8. **Index**: approved sections become indexable automatically at the next service start
   (`build_real_service` reads the verified review log). Quarantined sections need both approvals.

## Gaps to close before onboarding
- The safety templates are unreviewed (separate reviewer task).
- `review_cli` re-extracts all sources per command (slow but correct).
- There is no reviewer-facing documentation beyond this file and `review_workflow.md`; a short
  plain-language guide for non-technical reviewers is recommended.

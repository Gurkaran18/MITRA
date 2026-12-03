# Human-review workflow (Phase 1.3.3)

Status: **design approved (revision 2, final), not implemented.** Only what already exists in
[`mitra.ingestion.review`](../src/mitra/ingestion/review.py) is implemented. This document refines
§4 of the approved [extraction plan](extraction_plan.md) and does not change it. Items that need
schema or code changes are listed in §9 and are implemented only after a separate approval.

Related: [extraction_plan.md §4](extraction_plan.md) ·
[`document_model.py`](../src/mitra/ingestion/document_model.py) ·
[`review.py`](../src/mitra/ingestion/review.py) ·
[`acquisition.py`](../src/mitra/ingestion/acquisition.py) (`require_cleared()` gate).

### Decisions applied (revision 2)
| # | Decision |
|---|---|
| D1 | Pseudonymous reviewer IDs; Git authorship is supplementary evidence; local IDs do **not** authenticate anyone |
| D2 | Quarantined sections need **two independent sensitive reviewers** before indexing |
| D3 | Explicit qualification and authorization criteria for the `sensitive` role |
| D4 | 8-consecutive-word quotation check on notes: a **leakage safeguard**, not a legal threshold |
| D5 | A rejection can be reversed only by a new append-only record with a justification |
| D6 | Reviewer identity mapping is kept separately, restricted, with a retention policy |
| D7 | Every audit record carries a reviewer ID and is hash-chained |
| D8 | Reveal events are recorded (reviewer ID, section ID, UTC timestamp) |
| D9 | The CLI **refuses** standard approval **and** standard rejection of quarantined sections |
| D10 | `queue`, `--reveal`, `--exclusions` and `--context` are part of the interface |
| D11 | Local auditability is distinct from cryptographic identity verification |
| D12 | No second reviewer available ⇒ the section stays quarantined **indefinitely** and cannot be indexed |
| D13 | Signed Git commits are **not required** for this project |
| D14 | A rejection can be reversed only by a reviewer **different** from the one who rejected |
| D15 | Sensitive approvals require **independent assessment**, not countersigning |
| D16 | One valid sensitive rejection blocks indexing until a valid reversal completes |
| D17 | Reviewer qualification records minimise personal information |
| D18 | The 12-month retention is an initial project policy, not a legal requirement |

---

## 1. Review lifecycle

### 1.1 Three different things, never mixed
| Concept | Values | Set by | Stored where |
|---|---|---|---|
| **Extraction state** | `extracted`, `quarantined` | the extractor only | inside the extracted section (git-ignored) |
| **Review decision** | `approve`, `reject`, with `review_type` `standard` / `sensitive` | a human only | append-only review records |
| **Derived state / indexability** | `extracted`, `quarantined`, `index_approved`, `rejected` | computed, never stored | nowhere: recomputed every time |

`ReviewDecision` is a different type from `SectionState`, and `ExtractedSection` refuses
`index_approved` / `rejected`. **"Pending review", "awaiting second reviewer" and "stale" are
display labels, not states.**

### 1.2 Lifecycle
```
 extracted ── standard approve (1 reviewer) ─────────────────────────────▶ index_approved
   ("pending review")                                                          │
   └───────── reject ──────────────────────────────────▶ rejected ◀── later reject (revocation)
                                                           │
                                                           └── later approve + justification (D5)

 quarantined ── sensitive approve #1 ──▶ quarantined ("awaiting second reviewer")
   ("pending sensitive review")             │
                                            └── sensitive approve #2, different reviewer ──▶ index_approved
   └── sensitive reject (any one sensitive reviewer) ─────────────────▶ rejected

 any state ── text / source / rules / extractor binding changes ──▶ extraction state
              (display: "stale – re-review required"); old records stay in history
```

### 1.3 Derivation rules
Implemented today in `review.py`:
- Only records valid for the **current** bindings count (§3.3). Invalid records are ignored, never deleted.
- The latest valid record decides; on an identical `reviewed_at`, **reject beats approve**.
- A quarantined section needs a `sensitive` record whose `reasons` exactly equal the current flags.

Added by this design (*to implement*, §9):
- **Two-reviewer rule (D2):** for a quarantined section, the derived state is `index_approved` only
  if, after the latest valid reject (if any), there are valid sensitive approvals from **two
  different reviewer IDs**, both with the exact reasons. One approval leaves it `quarantined`.
- **Rejection blocks (D16):** one valid sensitive reject newer than the approvals makes the section
  `rejected`, and it stays non-indexable until a valid reversal (§3.4) completes.
- **Reversal (D5, D14):** a rejected section returns to approval only through new records written
  after the reject, each with a justification, by reviewers **other than the one who rejected**. For
  quarantined sections that means two fresh sensitive approvals from two different reviewers;
  earlier approvals do not revive.
- **Unavailable second reviewer (D12):** there is no timeout, fallback or override. Until a second
  qualified, independent reviewer approves, the section stays `quarantined` **indefinitely** and is
  not indexable. `status` shows it as "awaiting second reviewer".

---

## 2. Reviewer interface (local terminal, one section at a time)

Plan §1.3's CLI (`scripts/extract_sources.py`) gains these subcommands (D10). All output goes to
the local terminal only, never to logs or files.

| Command | Writes? | Purpose |
|---|---|---|
| `status` | no | Progress table (§7.3). IDs, states, counts. **No text.** |
| `queue [--sensitive]` | no | Ordered list of sections needing *this* reviewer's action (§7.1). **No text.** |
| `show <section_id>` | no | Header, provenance, bindings, history; text for non-quarantined sections |
| `show <section_id> --reveal` | **reveal event** | Text of a quarantined section; sensitive role only (§2.2) |
| `show <section_id> --exclusions` | no | Excluded parts of the source: description, basis, marker phrases |
| `show <section_id> --context` | no | Neighbouring headings and, for PDF, page and excluded-region boxes |
| `review <section_id> --reviewer <id> --decision approve\|reject --note "…" [--sensitive --reasons a,b] [--justification "…"]` | **review record** | One decision |

### 2.1 What `show` displays (in this order)
1. **Header:** section ID, title, derived state and display label, why (flags, stale binding,
   awaiting second reviewer).
2. **Source:** source ID, registry name, publisher, licence type and conditions, registry status,
   manifest review status and its date.
3. **Citation:** publisher, title, identifier, published date (or "unknown"), source URL, final URL,
   attribution.
4. **Locator:** HTML heading id/text/CSS path; PDF page, region IDs and boxes; ePub file, heading,
   paragraph index.
5. **Bindings:** `text_sha256`, `source_sha256`, `rules_sha256`, rules version, `extractor_version`.
6. **Transformations:** removed sentences (count and kept URL), link destinations moved to provenance.
7. **Rule basis:** the review-note phrase the rule implements.
8. **Text** (and structured columns), except for quarantined sections (§2.2).
9. **History:** every record for the section: date, reviewer ID, decision, type, valid or stale
   (and which binding), plus reveal events. Notes are shown; they never contain source text.

### 2.2 Quarantined sections: `--reveal`
- Without `--reveal`, items 1–7 and 9 are shown and the text is withheld with a notice listing the
  flagged terms (needed for `--reasons`), never the sentences around them.
- `--reveal` is refused unless `--reviewer` is listed with the `sensitive` role.
- Each reveal **appends a reveal event** (D8): `reviewer_id`, `section_id`, `text_sha256`,
  `revealed_at` (UTC), chained like review records. No text is stored.
- A sensitive approval is refused unless the same reviewer has a reveal event for the same
  `section_id` and `text_sha256`. This proves the tool displayed the text to that ID, not that a
  person read it (§4.3).
- Text goes straight to stdout; reviewers are told terminal scrollback is theirs to clear.
- `status` and `queue` never print text or flagged context for any section.

### 2.3 `--exclusions` and `--context`
- `--exclusions` lists the rule set's excluded parts: description, basis and the short
  reviewer-authored marker phrases — never the excluded text.
- `--context` prints the previous and next heading at the same level and, for PDF, the page and
  excluded-region boxes. It never prints excluded paragraphs, crisis blocks or treatment content.
- Full context means opening the git-ignored raw file locally; `show` prints its path and locator.

---

## 3. Review decisions

### 3.1 Decision kinds
| Kind | Allowed on | Requirements |
|---|---|---|
| Standard approve | `extracted` | `standard` or `sensitive` role; note |
| Standard reject | `extracted` | `standard` or `sensitive` role; note |
| Sensitive approve | `quarantined` | `sensitive` role; note; exact `--reasons`; prior reveal event; counts once toward the two-reviewer rule |
| Sensitive reject | `quarantined` | `sensitive` role; note; exact `--reasons` |
| Standard approve **or** reject on `quarantined` | — | **refused by the CLI** (D9). Nothing is written. (`check_review()` already ignores such records; the CLI makes the refusal visible instead of writing a record that silently doesn't count.) |

No "approve all", no default decision, nothing inferred from fingerprints or rule files.

### 3.2 Notes and reasons
- **Note:** mandatory, 10–2000 characters (enforced). A sensitive approval must say why the passage
  is safe to retrieve.
- **Quotation check (D4):** the CLI refuses a note or justification that contains any run of
  **8 or more consecutive words** from the section text (after the same normalisation as extraction,
  case-insensitive). This is a **leakage safeguard** to keep source text out of committed records. It
  is **not** a legal or copyright threshold, and passing it says nothing about fair use.
- **Reasons:** for quarantined sections, exactly `required_reasons(section)`: `review_note` for a
  review-note flag plus each scanner term. Missing, extra, misspelled or duplicated reasons
  invalidate the record (implemented).

### 3.3 Bindings (implemented)
| Field | Compared with | Mismatch means |
|---|---|---|
| `section_id` | section ID | record is for another section |
| `text_sha256` | current text (+ structured) fingerprint | text changed |
| `source_sha256` | current source file hash | source changed |
| `rules_sha256` | current rule-file bytes | rules edited |
| `extractor_version` | current extractor version, exact | extractor changed |

Stale detection: every `status`, `queue`, `show` and corpus build re-checks all records with
`check_review()`. A section whose approvals are all invalid shows **stale – re-review required**
with the binding that changed. Nothing is rewritten.

### 3.4 Reversing a rejection (D5)
- A rejection is never edited or deleted. To reverse it, a reviewer writes a **new approve record**
  with `--justification` (mandatory, 10–2000 characters, quotation-checked) explaining what was
  re-examined and why the earlier rejection no longer applies.
- **Different reviewer (D14):** the reviewer ID that issued the rejection may not write any record
  that counts toward its reversal. The CLI refuses it.
- The reversal is a **new record**; nothing is edited. For quarantined sections, **two fresh
  sensitive approvals** from two different reviewers (neither of them the rejecting reviewer) are
  required again, each with its own reveal event, reasons, note and justification.
- Until the reversal is complete the rejection keeps blocking indexing (D16).
- The original reject stays in history and is shown as superseded.

---

### 2.4 Implemented CLI (Phase 1.3.4)
The design above is implemented as `python -m mitra.ingestion.review_cli` with these commands:
`verify`, `status [--section ID]`, `queue --reviewer ID`, `context SECTION`, `exclusions SECTION`,
`reveal SECTION --reviewer ID`, `approve SECTION --reviewer ID --note … [--reasons a,b]
[--justification …]`, `reject SECTION --reviewer ID --note … [--reasons a,b]`,
`authorship-preview` and `recover --log review|authorship`. Differences from the design above:
`show` is split into `context`, `exclusions` and `reveal`; the review type follows the section's
state (quarantined ⇒ sensitive), and reasons must still be typed explicitly.

### 2.5 Recovering an interrupted write (`recover`)
Both logs (`section_reviews.jsonl`, `rule_authorship.jsonl`) are paired with a committed head
checkpoint. Each append first writes a **pending intent** (the exact next record count and hash)
into the head, then appends, then commits the head. If the process stops in between, every
command refuses with `pending_write` until a person runs:

```
python -m mitra.ingestion.review_cli recover --log review        # or --log authorship
```

- **Never automatic.** No other command resolves a pending intent.
- **Exact states only.** If the log matches the pending intent exactly, the head is finalised
  (`finalised`). If the log still matches the committed head exactly, the intent is dropped
  (`cleared`). The log is verified (chain, sequence, canonical form) before either.
- **Everything else stays blocked:** an unrelated or edited record (`head_mismatch`), a broken
  chain (`log_invalid`), a missing log (`missing_log`) or head (`missing_head`), or an invalid or
  non-canonical head (`invalid_head`). Nothing is repaired or recreated, and no file (not even a
  lock file) is created for a missing log.
- **Limitations.** Recovery can't tell *why* a write was interrupted, and it can't detect a
  coordinated edit of both log and head (Git history is the only other witness). A blocked state
  needs a person to inspect the files; there is no tool to rewrite or truncate a log.

## 4. Auditability

### 4.1 Audit records
| Record | File (append-only, committed, metadata only) | Fields |
|---|---|---|
| Review | `data/processed/section_reviews.jsonl` | `section_id`, `text_sha256`, `source_sha256`, `rules_sha256`, `extractor_version`, `decision`, `review_type`, `reasons`, `note`, `justification` (reversals), `reviewer_id`, `reviewed_at` (UTC), `prev_record_sha256` |
| Reveal | `data/processed/section_reviews.jsonl` (same chain, `record_type: reveal`) | `section_id`, `text_sha256`, `reviewer_id`, `revealed_at` (UTC), `prev_record_sha256` |

One file and one chain for both record types, so ordering between reveals and approvals is provable.

### 4.2 Requirements (D7)
- **Reviewer ID:** required on every record; must be listed in the reviewer list at write time.
- **UTC timestamps:** written by the CLI with `Z`; naive timestamps are rejected.
- **Hash chain:** `prev_record_sha256` is the SHA-256 of the previous line's exact bytes (64 zeros
  for the first). Loading verifies the whole chain; a break (edited, deleted, reordered or inserted
  line) stops `status`, `review`, `show --reveal` and the corpus build until resolved by a person.
- **No silent overwrite:** every decision is a new line; the CLI never rewrites the file.
- **No text in logs:** log events carry IDs, decision, type, reviewer ID, short hashes and counts.
  Notes, justifications and section text are never logged.

### 4.3 What this proves and what it doesn't (D1, D11)
| Property | Local auditability (this design) | Cryptographic identity verification (not in scope) |
|---|---|---|
| Which reviewer ID made a decision | ✅ recorded | ✅ |
| That the person *is* who the ID says | ❌ an ID is typed, not authenticated | ✅ needs signatures or an auth service |
| History not edited afterwards | ✅ hash chain + Git history detect edits | ✅ |
| History not rewritten wholesale by someone with write access | ❌ a full rewrite of chain and Git history is possible | ✅ signed commits / external timestamping |
| Text was shown before approval | ✅ reveal event | ✅ |
| A human actually read the text | ❌ | ❌ |

**Git authorship** of the commit that adds records is supplementary evidence only; it is
configurable locally and also does not authenticate. **Signed Git commits are not required for this
project (D13).** The project accepts local auditability as sufficient and does not claim
cryptographic identity verification anywhere.

### 4.4 Reviewer identity mapping (D6)
- Records, the reviewer list and Git contain **only pseudonymous IDs** (`rev-01`), never names or emails.
- The mapping from ID to person lives **outside the repository**, in a restricted location
  accessible only to the project owner (e.g. an encrypted file or password manager entry).
- **Retention (D18):** kept while the review records it explains are in use (the corpus is live or
  reproducible), plus 12 months, then deleted. This is an **initial project policy, not a legal
  requirement**, and may be revised by a documented decision. When a reviewer leaves, their ID is
  retired, never reused, and their records stay.
- **Minimal personal information (D17):** reviewer and qualification records hold only the
  pseudonymous ID, role assignments with dates, and the reviewer's attestations against the criteria
  in §5.2. No names, contact details, employers, job titles, certificates or other employment
  details are stored, in or out of the repository, beyond the single ID-to-person mapping.

---

## 5. Safety and permissions

### 5.1 Hard rules
1. **No automatic approval.** Only a `review` command typed by a person writes an approval.
2. **No indexing before valid approval.** The Phase 2 corpus builder accepts a section only if
   `is_indexable()` is true (including the two-reviewer rule) and, for grouped sections,
   `is_group_indexable()` is true.
3. **No ordinary review of quarantined content** (D9).
4. **Review never overrides gates.** `review` and the corpus builder call `require_cleared()` and
   check registry `status: approved`. Licence conditions are shown and can't be waived by a note.
5. **Crisis contacts never come from the corpus**; forbidden content already fails extraction.

### 5.2 Roles and authorization (D3)
Roles are listed in `data/reviewers.yaml` (*proposed file, not created*), changed only by a commit.

| Role | May do |
|---|---|
| `standard` | approve or reject `extracted` sections |
| `sensitive` | everything `standard` can, plus `--reveal`, sensitive approve and sensitive reject |

**Sensitive-role criteria** (all required, recorded by the project owner when granting the role):
1. Has read MITRA's safety rules: wellness tool, not clinical; crisis contacts only from
   human-reviewed templates; no RAG-sourced crisis content.
2. Has relevant background or training in mental-health, wellness or safety content review
   (e.g. mental-health first aid, clinical or counselling training, or supervised content-moderation
   experience with self-harm material).
3. Has read this workflow and the extraction plan's quarantine reasons (C2, review-note flags).
4. Consents to reading sensitive material and knows they can stop at any time.
5. Is not an effective author of the rule version being reviewed (independence; see 5.3 and 5.4).
   This is checked per section, not when the role is granted.

The owner grants and revokes the role by commit; the grant records the date and the reviewer's
**attestation** to each criterion, using the pseudonymous ID only. Evidence of training is not
collected or stored (D17); the attestation is the record.

### 5.3 Independence of the two sensitive reviewers (D2)
- Two **different reviewer IDs**, both with the `sensitive` role at write time.
- **Independent assessment (D15):** each reviewer reads the revealed text and forms their own
  judgement. The second approval is **not a countersignature** of the first: the second reviewer's
  `show` does not display the first reviewer's note until they have written their own decision, and
  each needs its own reveal event and its own note. A note identical to the other approval's is
  refused.
- A single person must not hold two IDs. This can't be enforced technically (§4.3); it is a
  documented rule the owner attests to when granting roles.
- **No second reviewer available (D12):** the section remains `quarantined` indefinitely, is never
  indexed and stays visible in `status` as "awaiting second reviewer". There is no override.

---

### 5.4 Rule-author independence (B1, Step 4)
- Applies to **quarantined sections only** (B5). Standard sections keep their existing path.
- **Neither** counted sensitive approver may be an effective author of the applicable rule version.
  Authors may not reveal or approve the section; a sensitive **rejection** by an author is allowed,
  because blocking is always safe.
- Authorship is **attested, never inferred**: records in a separate hash-chained log
  (`data/processed/rule_authorship.jsonl`) with a mandatory committed head checkpoint
  (`rule_authorship.head.json`). Git authorship and file metadata are not used.
- Contributors are listed in `data/reviewers.yaml` under `contributors` (ID and kind only). Humans use
  their `rev-NN` ID; AI tools use `ai-NN`, are recorded as an **AI contribution, not a claim of legal
  authorship**, and can never attest or review.
- Effective authors are the union across all valid records for the source and every rule version.
  The first record is self-declared by a listed human; later additions need an existing human author;
  removals need a different existing human author and a justification; corrections replace exactly
  one valid record for the same rules hash.
- Competing or ambiguous records, a stale rules hash, a broken chain, a missing or mismatched head, or
  an interrupted write leave authorship **not established**: sensitive reveals and approvals are
  refused and the section can't become indexable. Nothing is resolved by picking the latest record.
- Current status: `data/reviewers.yaml` lists the contributors `rev-01` (human, project owner, no
  reviewer role) and `ai-01` (AI). No authorship records, logs or head checkpoints exist yet; they are
  created only on explicit approval (B4). Until then no quarantined section can be approved.

## 6. Testing requirements (for implementation)

| Area | Tests |
|---|---|
| Invalid decisions | unknown decision or type; `index_approved` as a decision |
| Notes, reasons, justification | missing/short/blank note; note or justification quoting 8+ consecutive words; missing, incomplete, extra, misspelled or duplicated reasons; reversal without justification |
| Stale bindings | each of text, source, rules, extractor version changed → stale label, extraction state, not indexable |
| Re-review | after a version or rule change, fresh records for the new bindings clear it; old ones shown stale |
| Authorization | unknown reviewer ID; `standard` reviewer using `--reveal`, sensitive approve or sensitive reject; role revoked before write |
| Quarantine refusal | standard approve and standard reject on a quarantined section are refused and write nothing |
| Two-reviewer rule | one sensitive approval → still quarantined; same ID twice → still quarantined; two IDs → approved; newer reject → rejected; stale first approval + valid second → still quarantined; identical notes refused |
| Reveal events | approval without reveal refused; reveal for older `text_sha256` doesn't count; reveal records no text |
| Reversal | reject then new approve(s) with justification → approved; rejecting reviewer's records don't count toward reversal; quarantined reversal needs two fresh sensitive approvals; old approvals don't revive; rejection blocks until reversal completes |
| Independence | second reviewer can't see first note before deciding; identical notes refused |
| Audit integrity | append-only; edited/deleted/reordered/inserted line breaks the chain and blocks writes and corpus build; reject-wins tie-break |
| Indexing gate | none of the 16 real sections indexable with an empty log; uncleared source → approvals ignored; group blocked while any member unapproved |
| Leakage | no text, notes or flagged sentences in captured logs or errors; `status`/`queue` output has no text |

Real-document tests stay gated by `require_cleared()` and use in-memory records only.

---

## 7. Operational workflow

### 7.1 Presenting the 16 sections
`queue` orders by source, then reading order; standard work first:

| Batch | Sections | Reviews needed |
|---|---|---|
| 1 | 11 extracted (#1, #3–8, #11, #13–15) | 1 standard each |
| 2 | 5 quarantined (#2, #9, #10, #12, #16) | 2 independent sensitive each |

`queue --reviewer rev-02 --sensitive` hides sections that `rev-02` has already approved, so the
second reviewer sees only what still needs a different ID. No batch approval exists.

### 7.2 The five quarantined sections
| Section | Required reasons |
|---|---|
| `nimh-psychotherapies#elements` | `self-harm`, `suicide` |
| `nimh-borderline-personality-disorder#dbt` | `self-destructive` |
| `nimh-borderline-personality-disorder#cbt` | `self-harming`, `suicidal` |
| `nccih-meditation-and-mindfulness#safety` | `review_note` |
| `nccih-8-things-meditation-mindfulness#point-8` | `review_note` |

Each needs: `show` (no text) → `show --reveal` → `review --sensitive --reasons …` by reviewer A,
then the same by a different reviewer B.

### 7.3 Progress reporting
```
16 sections · 0 approved · 0 rejected · 11 pending standard · 5 pending sensitive (0 awaiting 2nd) · 0 stale
chain: ok (0 records)
source                                  approved  rejected  pending  awaiting-2nd  stale
nimh-psychotherapies                        0         0        3          0          0
…
```
Per-section rows: ID, derived state, label, valid approvals (n/2 for quarantined), last decision
date, reviewer IDs, stale reason. No text.

---

## 8. Summary of design decisions
1. Display labels, not new states, for pending / awaiting second reviewer / stale.
2. Quarantined text only via `--reveal` by a sensitive reviewer, with a recorded reveal event.
3. Two independent sensitive approvals for quarantined sections; no override when unavailable.
4. Append-only, hash-chained records with pseudonymous reviewer IDs; mapping kept outside the repo.
5. Notes and justifications can't quote 8+ consecutive words (leakage safeguard).
6. Rejections reversed only by new records with justification, by a different reviewer; one
   sensitive rejection blocks until then.
7. Review never bypasses licence, clearance or hash gates.
8. Reviewer records hold IDs, roles and attestations only; no signed commits required.

## 9. Contract changes needed before implementation (separate approval)
| # | Change | Where |
|---|---|---|
| S1 | Add required `reviewer_id` (pseudonymous pattern, e.g. `^rev-[0-9]{2,4}$`) | `SectionReview` |
| S2 | Add `prev_record_sha256`; add `record_type` (`review` / `reveal`) and a `RevealEvent` model | `review.py` |
| S3 | Add optional `justification`, required when the record reverses a reject | `SectionReview` |
| S4 | Two-reviewer rule in `derive_state` for quarantined sections | `review.py` |
| S5 | `reviewers.yaml` schema and loader (IDs, roles, grant dates, confirmed criteria) | new |
| S6 | CLI subcommands and refusals of §2–3 | `scripts/extract_sources.py` |

## 10. Remaining design conflicts and open questions
- **K1 – ARCHITECTURE.md §4.2 holds no review contract.** It describes online retrieval. The review
  record contract lives in `extraction_plan.md` §4.2, whose field list is outdated. A proposed
  ARCHITECTURE.md change is drafted separately (offline-indexing gate in §4.1); amending the plan's
  §4.2 text needs its own approval.
- **K2 – Two-reviewer rule vs. plan §4.2**, which says the builder accepts sections whose *latest*
  decision is approve. For quarantined sections this design is stricter (two approvals). Stricter is
  compatible, but the plan wording should be aligned when you approve it.
- **K3 – Rejection precedence with two reviewers:** one sensitive reject outranks any number of
  earlier approvals. Intended (fail closed), but means one reviewer can block.
- **K4 – Hiding the first note (D15)** from the second reviewer is a CLI display rule; it can't stop
  someone reading the committed JSONL directly. It supports, but can't guarantee, independence.

Resolved: Q1 (signed commits not required, D13), Q2 (reversal by a different reviewer, D14),
Q6 (12 months as initial policy, D18). No open questions remain in this design.

# Real-corpus review queue (generated 2026-11-26)

Generated in memory from the six cleared sources and the verified authorship log; nothing was
written or approved. **Current state: 0 approved, 0 rejected, no review log, no reviewers with roles.**
Regenerate with `python -m mitra.ingestion.review_cli status` once a review log exists.

## 11 standard sections (state `extracted`)
| Section | Role needed | Approvals needed | Excluded reviewers |
|---|---|---|---|
| `nccih-8-things-meditation-mindfulness#intro` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nccih-meditation-and-mindfulness#what-are` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nccih-meditation-and-mindfulness#how-it-works` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nccih-meditation-and-mindfulness#tips` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-caring-for-your-mental-health#overview` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-caring-for-your-mental-health#self-care-tips` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-psychotherapies#what-is` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-psychotherapies#choosing-therapist` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-so-stressed-out-fact-sheet#stress-or-anxiety` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-so-stressed-out-fact-sheet#stress-vs-anxiety` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |
| `nimh-so-stressed-out-fact-sheet#coping` | standard (or sensitive) | 1 | none (independence rule applies to quarantined sections only) |

## 5 quarantined sections (state `quarantined`)
| Section | Exact reasons the reviewer must cite | Role needed | Approvals needed | Effective rule authors (may **not** reveal or approve; may reject) | Authorship established |
|---|---|---|---|---|---|
| `nccih-8-things-meditation-mindfulness#point-8` | review_note | sensitive | 2 (different reviewers) | ai-01, rev-01 | yes |
| `nccih-meditation-and-mindfulness#safety` | review_note | sensitive | 2 (different reviewers) | ai-01, rev-01 | yes |
| `nimh-borderline-personality-disorder#dbt` | self-destructive | sensitive | 2 (different reviewers) | ai-01, rev-01 | yes |
| `nimh-borderline-personality-disorder#cbt` | self-harming, suicidal | sensitive | 2 (different reviewers) | ai-01, rev-01 | yes |
| `nimh-psychotherapies#elements` | self-harm, suicide | sensitive | 2 (different reviewers) | ai-01, rev-01 | yes |

## Rules that apply
- Each sensitive approval needs a prior **reveal** by the same reviewer of the same text, its own
  note (≤ 8 consecutive words quoted from the section are refused), and the exact reasons above.
- The two approvals must come from **different** reviewer IDs, neither of them an effective rule
  author (`rev-01`, `ai-01`; an AI contributor can never review). A sensitive rejection by anyone,
  including an author, blocks the section until a justified reversal by other reviewers.
- `rev-01` (project owner) is a contributor with **no reviewer role**. If granted the standard role,
  `rev-01` could review the 11 standard sections, but never approve the 5 quarantined ones.
- Approvals bind to the current text, source, rule-file hash and extractor version; any change
  makes them stale.

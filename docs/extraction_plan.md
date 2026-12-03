# Extraction Plan (Phase 1.3)

**Status:** specification, revision 3 (Phase 1.3.1), 2026-11-25. Nothing has been extracted.

Revision 3 resolves conflicts C1 (printed URL in the PDF) and C2 (BPD quarantine count). Expected quarantine count: **5 sections**. All revision-2 decisions are unchanged.

Revision 2 applies the decisions on Q1–Q7 and seven additional requirements. Every structural fact below was checked against the six acquired files (HTML DOM, ePub XHTML, PDF characters with coordinates). The scanners and the pdfplumber region rules were **dry-run on the real files in a throwaway scratch environment**, not in the project. Results are quoted where relevant.

Related: [ARCHITECTURE.md §7](../ARCHITECTURE.md) · [knowledge_sources.md](knowledge_sources.md) · [`mitra.ingestion.acquisition`](../src/mitra/ingestion/acquisition.py) (`require_cleared()` gate).

### Decisions applied (revisions 2–3)
| # | Decision |
|---|---|
| Q1 | NIMH `#part_10800` "What are options for digital health care?" is **excluded** (not explicitly approved) |
| Q2 | Keep approved passage boundaries. Passages mentioning suicide or self-harm are **quarantined** for a separate human review and never enter the retrieval corpus automatically. BPD scope stays exactly two paragraphs. |
| Q3 | The PDF "Stress vs. Anxiety" comparison is extracted on its own, separate from the excluded "So, how do you know when to seek help?" heading, with exact boundaries and fail-closed anchor checks |
| Q4 | The comparison is kept as **structured, labelled columns** (Stress / Both / Anxiety); tests check column assignment |
| Q5 | **pdfplumber (MIT)**, validated on the real PDF (§3.3); limitations documented |
| Q6 | `nccih-8-things` publication date = **null**; retrieval date stored separately |
| Q7 | Link **wording** kept; link **destinations** removed from corpus text and kept in provenance metadata |
| C1 (rev. 3) | Exclude **only** the exact PDF sentence containing `www.nimh.nih.gov/anxietydisorders` from #6; keep the URL in `provenance.links`; keep all surrounding approved text |
| C2 (rev. 3) | **Both** BPD paragraphs are quarantined (#9 contains "self-destructive behaviors"; #10 contains "suicidal or self-harming behaviors"). The boundary is unchanged; neither paragraph is rejected or deleted, and each needs a separate sensitive-content review before indexing approval. |

---

## 1. Architecture

### 1.1 Principles
1. **Allow-list, default deny.** Only structural units named in a source's rule file are emitted.
2. **Fail closed.** Any of the following fails the **whole source**, with zero sections emitted:
   - a missing anchor or selector, or a changed structure;
   - an unexpected element count;
   - a hash mismatch;
   - an ambiguous PDF region;
   - a forbidden-content hit;
   - normalised text that violates a rule.

   There is no partial output, best-effort mode or "extract everything" fallback.
3. **Nothing becomes indexable without a human.** Extraction only ever produces `extracted` or `quarantined` sections. Moving a section to `index_approved` is a separate, logged human action (§4).
4. **Fingerprints detect change; they never grant approval** (§4.3).

### 1.2 Pipeline
```
for each cleared source:
  1  require_cleared(registry, id)                      # licence approved + review cleared + file SHA-256 matches
  2  rules = load(data/extraction_rules/<id>.yaml)
     assert rules.source_sha256 == manifest.sha256      # rules bound to the reviewed bytes
  3  StructuralDocument = format_extractor(file)        # HTML / ePub / PDF; no filtering yet
  4  candidates = apply_allow_list(rules)               # each rule must match exactly as declared
  5  validate(candidates)                               # anchors, counts, starts/ends_with, PDF straddle = 0
  6  normalise → transformations declared in rules only (e.g. link-destination removal)
  7  forbidden_scan(text)    → any hit ⇒ source FAILS
     sensitive_scan(text)    → any hit ⇒ state = quarantined
  8  assign state: quarantined if review-note flag or sensitive hit, else extracted
  9  dedup across sources → DuplicateGroups (nothing deleted)
 10  write data/processed/documents/<id>.json (git-ignored)
     append data/processed/extraction_manifest.jsonl (committed, metadata only)
```

### 1.3 Modules (proposed; not created yet)
| Module | Responsibility |
|---|---|
| `ingestion/document_model.py` | Pydantic: `ExtractionRuleSet`, `ExtractedSection`, `Locator`, `Citation`, `SectionState`, `ReviewEvent`, `DuplicateGroup` |
| `ingestion/extractors/html.py` | HTML/XHTML → ordered element tree. Never reads `script`, `style`, `noscript`, `iframe`, `img`, `svg`, `figure` or `figcaption`. Heading-bounded sections. |
| `ingestion/extractors/epub.py` | `zipfile` + spine from `content.opf` → HTML extractor with file-level locators |
| `ingestion/extractors/pdf.py` | pdfplumber `within_bbox` per declared region, with a straddle check; no image or vector access |
| `ingestion/rules.py` | Load and validate rule YAML; apply rules |
| `ingestion/validators.py` | Forbidden and sensitive scanners; anchor and count checks |
| `ingestion/normalize.py` | NFC, entities, whitespace, PDF line-join and de-hyphenation, bullets, declared link handling |
| `ingestion/dedup.py` | Shingle-based near-duplicate grouping |
| `ingestion/review.py` | Section state machine and the append-only review log |
| `scripts/extract_sources.py` | `extract`, `status`, `show <section_id>` (local terminal only), `review <section_id> --decision … --note …` |

### 1.4 Dependencies (none installed yet)
| Need | Choice | Licence |
|---|---|---|
| HTML/XHTML | `beautifulsoup4` with stdlib `html.parser` | MIT |
| ePub | stdlib `zipfile` + the HTML extractor | — |
| PDF | **`pdfplumber`** (on `pdfminer.six`) | MIT / MIT |

PyMuPDF (AGPL-3.0) is not used. It appeared only in a scratch environment during the first inspection.

---

## 2. Six-source matrix, 16 sections

| # | Section ID | Source / locator | Initial state | Why |
|---|---|---|---|---|
| 1 | `nimh-psychotherapies#what-is` | `h2#part_2490` (+ H3) | extracted | |
| 2 | `nimh-psychotherapies#elements` | `h2#part_2493` | **quarantined** | **Scanner:** "self-harm", "suicide" (safety-plan bullet) |
| 3 | `nimh-psychotherapies#choosing-therapist` | `h2#part_2494` | extracted | |
| 4 | `nimh-caring#overview` | `h2#part_8444` | extracted | |
| 5 | `nimh-caring#self-care-tips` | `h2#part_8445` (8 `li`) | extracted | |
| 6 | `nimh-stressed#stress-or-anxiety` | PDF p1 A1+A2, minus the URL sentence (C1) | extracted | |
| 7 | `nimh-stressed#stress-vs-anxiety` | PDF p1 B0–B3 (structured) | extracted | |
| 8 | `nimh-stressed#coping` | PDF p2 C (7 bullets) | extracted | |
| 9 | `nimh-bpd#dbt` | `ch001.xhtml` Psychotherapy p[3] | **quarantined** | **Scanner:** "self-destructive behaviors" (C2) |
| 10 | `nimh-bpd#cbt` | `ch001.xhtml` Psychotherapy p[4] | **quarantined** | **Scanner:** "suicidal or self-harming behaviors" (C2) |
| 11 | `nccih-meditation#what-are` | `h2#what-are-meditation-and-mindfulness` | extracted | |
| 12 | `nccih-meditation#safety` | `h2#are-meditation-and-mindfulness-practices-safe` (+ `h4#more`) | **quarantined** | **Review note:** "flag it for human review" |
| 13 | `nccih-meditation#how-it-works` | `h2#how-do-meditation-and-mindfulness-work` | extracted | |
| 14 | `nccih-meditation#tips` | `h2#tips-to-consider` (3 `li`) | extracted | |
| 15 | `nccih-8-things#intro` | `main div.fullwidth p[1]` | extracted | |
| 16 | `nccih-8-things#point-8` | `ol.tipsol > li[8]` | **quarantined** | **Review note:** "flagging it for human review" |

**Count confirmed: 16 sections, 11 `extracted` and 5 `quarantined`.**

| Type | Count | Sections |
|---|---|---|
| Source-review-note flags (required by the human clearance notes) | 2 | #12 `nccih-meditation#safety`, #16 `nccih-8-things#point-8` |
| Scanner-generated flags (sensitive-topic scan, confirmed by dry run) | 3 | #2 `nimh-psychotherapies#elements`, #9 `nimh-bpd#dbt`, #10 `nimh-bpd#cbt` |
| **Total quarantined** | **5** | Each needs a separate `sensitive` review before indexing approval |

Quarantine applies to the **whole approved passage**. Passage boundaries aren't split to separate a single bullet or sentence (Q2).

---

## 3. Exact structural boundaries

**Shared:** an HTML section starts at the named heading and ends just before the next heading of the same or higher level in document order, inside `<main>`. Heading text is read after stripping the inline `<style>` (present in NCCIH `h2`s). Hashed CSS classes (`css-…`) are never used as locators.

### 3.1 `nimh-psychotherapies` (HTML; SHA-256 `376997e83ecd…`)
Structure: `main#main-content > article#main_content_inner`, sections are `section.box_section` containing `h2#part_NNNN`.

| Locator | Heading (exact) | Decision |
|---|---|---|
| `h1.splashBanner__title` | Psychotherapies | metadata (title) |
| `h2#part_2490` (+ H3 "Psychotherapy and other treatment options") | What is psychotherapy? | ✅ #1 |
| `h2#part_2493` (1 `ul`) | What are the elements of psychotherapy? | ✅ #2 (quarantined) |
| `h2#part_2494` | What should I look for in a therapist? | ✅ #3 |
| `h2#part_10802` | How can I find a therapist? | ❌ directory/referral (review note) |
| `h2#part_10800` | What are options for digital health care? | ❌ **Q1: not explicitly approved** |
| `h2#part_10801` (H3s incl. Health hotlines) | How can I learn more about mental health care? | ❌ hotlines (review note) + link lists |
| `section.box`; "Last Reviewed: February 2024" | — | metadata (rights notice, date) |
| header, nav, `aside`, footer, every `img` | — | ❌ never read |

**Inline links (Q7):** for example "NIMH has information on mental health medications", "Information on providers' credentials…". The anchor wording is kept as plain text, and each `href` goes to `provenance.links[]`.

### 3.2 `nimh-caring-for-your-mental-health` (HTML; `b6986f9ebfef…`)
| Locator | Heading | Decision |
|---|---|---|
| `h1.splashBanner__title` | Caring for Your Mental Health | metadata. The Spanish notice that follows is ❌ excluded. |
| `h2#part_8444` | Overview | ✅ #4 |
| `h2#part_8445`, exactly 1 `ul` with exactly **8** `li` | How can I take care of my mental health? | ✅ #5: intro, 8 tips and the closing paragraph. The final paragraph starting "Learn more about" is ❌ dropped by a declared rule (navigation). |
| `h2#part_8446` / `#part_8447` / `#part_8630` (2 iframes) / `#part_8485` (3 images) / `#part_8450` | seek help / find help / Featured videos / Featured fact sheets / Learn more | ❌ all |
| `section.box`; "Last Reviewed: April 2026" | — | metadata |

### 3.3 `nimh-so-stressed-out-fact-sheet` (PDF, 2 pp, 612×792 pt; `017b39f139fa…`)
**The PDF's internal block order is not the reading order**, so selection uses declared regions only. Coordinates are in points, origin top-left (pdfplumber `top`/`bottom`).

| Region | Page | Box (x0, top, x1, bottom) | Fail-closed checks (dry-run result) | Use |
|---|---|---|---|---|
| A1 | 1 | 20, 272, 300, 462 | starts with heading "Is it stress or anxiety?" ✔ | #6, part 1 |
| A2 | 1 | 308, 300, 592, 412 | starts "If that anxiety doesn’t go away" ✔ | #6, part 2, **minus the C1 sentence** |
| *excluded* seek-help heading | 1 | 308, 415, 592, 462 | "So, how do you know when to seek help?" must be present **here and absent from every kept region** | ❌ |
| B0 | 1 | 20, 484, 180, 512 | text == "Stress vs. Anxiety" ✔ | #7 title |
| B1 (column **Stress**) | 1 | 20, 538, 205, 740 | first token "Stress"; exactly **3** "•" ✔ | #7 `columns.stress` |
| B2 (column **Both**) | 1 | 236, 525, 380, 730 | starts "Both Stress and Anxiety"; exactly **6** "•" ✔ | #7 `columns.both` |
| B3 (column **Anxiety**) | 1 | 452, 538, 594, 740 | first token "Anxiety"; exactly **3** "•" ✔; the stored split at y≈647/650 joins correctly ✔ | #7 `columns.anxiety` |
| C | 2 | 20, 168, 296, 522 | heading "Coping With Stress and Anxiety"; exactly **7** "•" ✔ | #8 |
| *excluded* | 1 | title, byline and tagline; | — | ❌ |
| *excluded* | 2 | "It’s important to manage your stress." + risk criteria; "Recognize When You Need More Help"; 988 box; "More Resources"; footer (raster logo at 26, 712, 176, 758) | — | ❌ |

**Ambiguity rule:** every kept region must have **zero straddling characters**, meaning characters only partly inside the box (`len(page.crop(bbox).chars) - len(page.within_bbox(bbox).chars) == 0`). The dry run measured **0 for all regions**. A non-zero count means the region is ambiguous and the source fails. Regions must not overlap one another.

**C1, printed URL (resolved, rev. 3).** A2 ends with the sentence "More information about anxiety disorders is available at www.nimh.nih.gov/anxietydisorders." The rule `drop_sentence` removes **exactly that sentence**. It's identified by its full normalised text **and** must contain `www.nimh.nih.gov/anxietydisorders`. The rule:
- requires **exactly one** match in region A2 (zero or more than one fails the source);
- removes only the sentence span (from the end of the previous sentence to the final period); all other A1/A2 text, including the preceding sentence "…a mental illness such as an anxiety disorder or depression.", stays intact;
- records `provenance.links += {text: "More information about anxiety disorders", href: "https://www.nimh.nih.gov/anxietydisorders", locator: {page: 1, region_id: "A2"}, removed_sentence: true}`.

The forbidden-content scanner then runs on the result, so if any other URL remains, the source still fails.

**Q3:** section #7 is emitted under its own title "Stress vs. Anxiety". The excluded seek-help heading is never its parent and never appears in it (checked).

**Q4, structured output for #7:**
```yaml
title: "Stress vs. Anxiety"
columns:
  stress:  { label: "Stress",  items: [3 bullets] }
  both:    { label: "Both Stress and Anxiety", lead: "Both stress and anxiety can affect your mind and body. You may experience symptoms such as:", items: [6 bullets] }
  anxiety: { label: "Anxiety", items: [3 bullets] }
text: "Stress: … | Both stress and anxiety: … | Anxiety: …"   # labelled serialisation for retrieval
```

**Q5, pdfplumber validation (scratch dry run, pdfplumber 0.11.11):**
- all 7 regions found their anchors;
- bullet counts were 3 / 6 / 3 / 7;
- the text went to the correct columns;
- no characters straddled any border.

Limitations:
- Coordinates are hard-coded for this file's hash, and any revision fails safely.
- `within_bbox` silently drops characters that are only partly inside, which is why the straddle check is required.
- Source typos are kept as printed (e.g. "friend.." in B1).
- Reading order *within* a region relies on pdfplumber's line clustering. Tests assert exact item order.
- There's no OCR: this PDF has a text layer, and a PDF without one fails.

### 3.4 `nimh-borderline-personality-disorder` (ePub; `d3a04d0d7d23…`)
Spine: `title_page.xhtml`, `nav.xhtml`, `ch001.xhtml`. **No element IDs.**

| Check | Rule |
|---|---|
| file | `ch001.xhtml` must be in the spine |
| heading | exactly **one** `h3` with the text "Psychotherapy"; the section ends at the next `h3` ("Medications") |
| count | exactly **4** `<p>` in the section, otherwise fail |
| p[1] "Psychotherapy is the first-line treatment…" | ❌ never emitted |
| p[2] "Two examples of psychotherapies…" (contains `******`) | ❌ never emitted |
| **p[3]** must start "DBT, which was developed for individuals with borderline personality disorder" | ✅ #9 |
| **p[4]** must start "CBT can help people with borderline personality disorder" | ✅ #10 |
| output | exactly 2 sections; no other text from any file. "Reprints" text and "NIH Pub. No. QF 17-4928" are metadata only. |

### 3.5 `nccih-meditation-and-mindfulness` (HTML; `77c1f3605d86…`)
Final URL: `/health/meditation-and-mindfulness-effectiveness-and-safety`. Sections end at the next `h2`.

| Locator | Checks (dry run) | Decision |
|---|---|---|
| `main > h1`; `figure.factsheet-figure` (©Thinkstock) | — | title = metadata; figure ❌ never read |
| `h2#what-are-meditation-and-mindfulness` | 2 `p`, 0 `li`, 0 `img`; ends "…aspects of cognitive behavioral therapy." | ✅ #11 |
| `h2#are-meditation-and-mindfulness-practices-safe` incl. `h4#more` | 2 `p` + More; ends "…not more harmful than receiving no treatment." | ✅ #12, **kept intact**, quarantined |
| `h2#how-do-meditation-and-mindfulness-work` | 1 `p` | ✅ #13 |
| `h2#tips-to-consider` | exactly **3** `li` | ✅ #14 |
| `#how-popular…`, `#why-do-people…`, `#what-are-the-health-benefits…` (+ 9 disease `h4`s), `#nccih-funded-research`, `#for-more-information`, `#key-references`, `h3#other-references`, "Acknowledgments" | — | ❌. The public-domain notice and "Last Updated: June 2022" are metadata only. |

### 3.6 `nccih-8-things-meditation-mindfulness` (HTML; `1f9a2c67b431…`)
| Locator | Checks | Decision |
|---|---|---|
| `h1.tipsbulb` | exact title | metadata |
| first `div.fullwidth` in `main`: exactly **2** `p`; p[1] starts "Meditation has a history that goes back thousands of years" | ✔ | ✅ #15 |
| p[2] "Here are 8 things to know…" | — | ❌ |
| exactly **one** `ol.tipsol` with exactly **8** `li`; `li[1..7]` | — | ❌ |
| `li[8]` starts "Meditation and mindfulness practices are usually considered to have few risks" | ✔ | ✅ #16, kept intact, quarantined |
| **Q6:** `citation.published_date: null`; `provenance.retrieved_at` from the acquisition manifest (separate field) | — | — |

---

## 4. Content states, review and fingerprints

### 4.1 States
```
            extraction                    human review (separate CLI action)
 source ──────────────▶ extracted   ──────────────────────────────▶ index_approved
                        quarantined ── sensitive-content review ───▶ index_approved
                           │                                        │
                           └──────────▶ rejected ◀──────────────────┘ (revoke)
 any state ── text_sha256 / source hash / rules change ──▶ back to extracted or quarantined (approval void)
```
| State | Meaning | Indexable? |
|---|---|---|
| `extracted` | Passed every structural and forbidden-content check; **not yet read by a human** | ❌ |
| `quarantined` | Passed every check, but carries a review-note flag or a sensitive-topic hit | ❌ (never automatically) |
| `index_approved` | A human read this exact text (matching `text_sha256`) and approved it | ✅ (Phase 2 chunking only) |
| `rejected` | A human declined it; kept for audit | ❌ |

### 4.2 Review as a separate, auditable action
- The command is `scripts/extract_sources.py review <section_id> --decision approve|reject --note "…"` (note mandatory). It appends to **`data/processed/section_reviews.jsonl`** (committed, append-only, no source text). Each record holds `section_id`, `text_sha256`, `decision`, `note`, `reviewed_at`, `review_type` (`standard` | `sensitive`) and `reasons` (the flags at review time).
- **Quarantined** sections can only be approved with `review_type=sensitive`. The note must state why the passage is safe to retrieve, and the record lists the triggering terms.
- The current state is **derived** from the review log plus the current `text_sha256`. It's never stored as a mutable flag that extraction could overwrite.
- The Phase 2 corpus builder accepts only sections whose latest review decision is `approve` **and** whose `text_sha256` equals the approved hash.

### 4.3 Fingerprints are not approval (requirement 4)
- `text_sha256` is recorded **only inside a human review record**. Rule files never carry approved hashes, and there's no "if the hash matches the expected value, approve" logic.
- A changed fingerprint invalidates the old review automatically: the section goes back to `extracted` or `quarantined` and **requires a new review**. A matching fingerprint only means an earlier approval still applies to identical text.
- A changed source hash or rule-file hash also invalidates every review for that source.

---

## 5. Enforcement and scanners

### 5.1 Layers (any failure fails the source)
1. Allow-list rules (only named locators are read).
2. Structural assertions: anchors, exact counts, `starts_with`/`ends_with`, PDF straddle = 0, non-overlapping regions, single-match selectors.
3. Hash binding: `require_cleared()` plus `rules.source_sha256`.
4. Declared transformations only. **Rule (Q7):** a link's wording stays and its destination is removed; the destination goes to `provenance.links[{text, href, locator}]`.
5. Forbidden-content scanner (fail).
6. Sensitive-topic scanner (quarantine).
7. Downstream gate: only `index_approved` sections reach chunking.
8. Logging: IDs, counts, lengths and hashes only, through the existing redacting logger. Text is never logged, and `show` prints only to the local terminal.

### 5.2 Forbidden-content scanner: avoiding false positives
- **Context-anchored patterns, not bare words.** "call" alone never matches (the approved text says "also called talk therapy"). Only contact constructions match, such as "call/text/dial/chat [or …] [at/the] <number | 988 | 911 | …line | lifeline | hotline | helpline>".
- **Numbers:** phone detection reuses the validated logic from `observability.logging`, which ignores dates, years, counts, versions and IDs. `988`/`911` match only as standalone tokens, not inside "1988", "911.5" or "6,703".
- **Hits never get loosened.** If a pattern hits harmless text, the fix is an explicit, reviewed **per-rule allowance** naming the exact matched string, the section ID and a justification. It is never a broader regex or a global ignore list. An allowance only applies while the section's text hash is unchanged.
- **Patterns:**

| Category | Pattern (summary) |
|---|---|
| phone | validated phone candidates (10–15 digits, not dates or versions) |
| emergency numbers | standalone `988`, `911` |
| contact verb | `call\|text\|dial\|chat` + optional "or …" + target (number, emergency number, "*line", lifeline, hotline, helpline) |
| texting codes | `text <WORD> to <3+ digits>` (e.g. "text HOME to 741741"). **Added after the dry run missed it.** |
| crisis services | lifeline, hotline, helpline, crisis (text) line or centre |
| URLs / domains | `http(s)://`, `www.`, `<name>.(gov\|org\|com\|net)` |
| email | address pattern |
| media / credit | ©, Thinkstock, Getty, iStock, Shutterstock, "credit:", `data:image`, `<img` |

**Dry-run results** (draft patterns, scratch only):
- all **16 approved passages** were scanned, and only one forbidden hit occurred: the printed URL in #6 (see C1);
- all **10 harmless** sentences passed with no false positives: "also called talk therapy", "In 1988 … 6,703 participants", "8 percent", "30 minutes", "Text messages from friends", "Call a friend you trust", "a 2020 review of 83 studies", "NIH Publication No. 20-MH-8125", "the line between stress and anxiety", "911.5";
- **9 of 10 positive** cases matched ("call or text 988", "Call 1-800-273-8255", "chat at 988lifeline.org", "dial 911", "National Suicide Prevention Lifeline", a www URL, an email, ©Thinkstock, "National Helpline"). The miss, "text HOME to 741741", is fixed by the texting-codes pattern above.

All 20 cases become permanent tests.

### 5.3 Sensitive-topic scanner (quarantine)
Terms: `suicid*`, `self-harm*`, `self-injur*`, `self-destructive`, "harm/kill (my|your|them…)self", `overdos*`.

Dry-run hits: #2 ("self-harm", "suicide"), #9 ("self-destructive"), #10 ("suicidal", "self-harming"). Nothing else.

This scanner **doesn't fail** the source; it only quarantines.

---

## 6. Provenance schema
```yaml
ExtractedSection:
  section_id: "nimh-bpd#dbt"                   # <source_id>#<rule_id>; full source id stored too
  source_id, source_sha256, registry_version, licence_type
  acquisition: { retrieved_at, final_url, manifest_reviewed_at, review_note_sha256 }
  rules: { rules_file_sha256, rules_version, extractor_version }
  locator:                                      # one per format
    html: { heading_id, heading_text, css_path }
    epub: { file: "ch001.xhtml", heading_text: "Psychotherapy", paragraph_index: 3 }
    pdf:  { page: 1, region_id: "B1", bbox: [20,538,205,740] }
  order: 1
  title: "…"
  text: "…"                                      # corpus text: link destinations removed; never logged
  structured: null | { columns: … }              # PDF #7 only
  text_sha256: "…"
  links: [ { text, href, locator } ]             # Q7: destinations kept here, not in text
  citation:
    publisher, title, identifier                 # e.g. "NIH Pub. No. QF 17-4928"
    published_date: "2024-02" | "2026-04" | "2022-06" | null   # Q6: null for nccih-8-things
    url (registry), final_url (manifest), attribution (registry)
  flags: { review_note: bool, sensitive_terms: [ … ] }        # why it started quarantined
  duplicate_group: null | "dup-…"
  # state is NOT stored here; it is derived from section_reviews.jsonl + text_sha256 (§4.2)
```
Storage: extracted text goes in `data/processed/documents/` (**git-ignored**). `extraction_manifest.jsonl` and `section_reviews.jsonl` are committed and hold metadata only.

---

## 7. Deduplication (NCCIH pair)

Expected pairs: #15 ↔ #11 (introduction / "What are…") and #16 ↔ #12 (point 8 / safety).

1. Word 5-gram shingles on normalised text. A pair is flagged if containment is ≥ 0.6 or Jaccard is ≥ 0.5. Thresholds will be calibrated on these two pairs and recorded in the group.
2. **Nothing is deleted.** `DuplicateGroup { id, members[], canonical, similarity, rule }`.
3. Canonical choice is deterministic: (a) the source has its own rights notice → (b) it has a publication date → (c) longer text. That makes `nccih-meditation-and-mindfulness` canonical in both pairs.
4. **Citations:** the canonical member's chunks carry `also_cited_in: [all other members' section_ids and citations]`. No member's citation is ever dropped.
5. **Quarantine can't leak through a duplicate (requirement 6):**
   - The **group** is indexable only if **every** member is `index_approved`. If any member is quarantined, extracted or rejected, the whole group is excluded.
   - Approving the canonical member doesn't approve a quarantined duplicate, and vice versa.
   - Only the canonical text is chunked, so the non-canonical member's wording never enters the corpus.
   - If grouping changes, for example because a fingerprint changed, group-level indexability is recomputed from scratch.
   - In this corpus both #12 and #16 are quarantined, so that group needs **two** sensitive reviews before it can be indexed.

---

## 8. Testing strategy

### 8.1 Fixtures without committing source content (requirement 5)
| Tier | Data | Committed? | Runs |
|---|---|---|---|
| **CI (synthetic)** | `tests/fixtures/extraction/` holds hand-written HTML, XHTML and ePub files that copy each source's **structure**: the same IDs, heading levels, element counts, `<style>`-in-heading quirk, iframes and image tags, with original placeholder text that we write ourselves ("Placeholder tip one…"). The PDF fixture is **generated inside the test** (e.g. with `pdfplumber`-readable output from a small writer) at the same coordinates. No copied sentences, no real images (an `<img src="placeholder.png">` tag with no file), no logos. | Yes | every push |
| **Local corpus (real files)** | `data/raw/` (git-ignored). Tests are marked `@pytest.mark.local_corpus` and **skip with a reason** if a file is missing or its hash doesn't match the manifest. Assertions use **markers and counts**, never stored copies of the text. Output stays in the git-ignored `data/processed/documents/`. | No | Locally, required before any commit that changes rules |

### 8.2 Test list
| Area | Tests |
|---|---|
| Approved sections present | exact 16 `section_id`s in order; counts (8 tips, 7 bullets, 3/6/3 columns, 3 NCCIH tips, 2 BPD); `starts_with`/`ends_with` for each rule |
| Excluded sections absent | marker phrases from every excluded section never appear in any output. Examples: "How can I find a therapist", "digital health care", "Learn more about", "Featured videos", "first-line treatment", "Two examples of psychotherapies", "Here are 8 things", lead sentences of points 1–7, "So, how do you know", "More Resources", "Recognize When You Need More Help", "It’s important to manage your stress", "Thinkstock" |
| BPD | exactly 2 sections, starting "DBT, which…" and "CBT can help…"; **both** in state `quarantined` with reasons `self-destructive` (#9) and `suicidal`/`self-harming` (#10); neither absent or rejected after extraction; no `*`; fixtures with 3 or 5 `<p>`, reordered paragraphs, wrong prefixes, a missing or duplicated "Psychotherapy" `h3` → **fail, zero output** |
| PDF reading order / columns | A1 before A2; each B column contains only its own bullets (each fixture bullet carries a column tag such as "S1/B1/A1" and must land in the right column); column order Stress → Both → Anxiety; split block rejoined; no page-2 text in #6/#7; seek-help heading absent from #7 |
| PDF ambiguity | a fixture with text crossing a region edge (straddle > 0), overlapping regions, a missing anchor, a shifted region or a wrong bullet count → **fail** |
| Structure-change negatives | removed `h2#part_8445`, renamed heading text, duplicated IDs, 9 `li` instead of 8, missing `ol.tipsol`, a 4th NCCIH tip → **fail with `ExtractionError`, zero sections, and no text from other sections in the output** |
| No full-document fallback | parametrised over **every** rule: delete its anchor → failure, never output; total output length never exceeds the sum of approved sections |
| Hash / gate | one byte changed → `require_cleared` fails before parsing; stale `rules.source_sha256` → refused; source demoted in the registry or review `pending` → refused |
| Forbidden scanner | the 10 harmless sentences pass; the 10 contact/media cases fail; a contact injected into an approved fixture section → source fails; real corpus → only the expected C1 URL handling |
| C1 URL sentence | `www.nimh.nih.gov/anxietydisorders` and the sentence "More information about anxiety disorders is available at…" are **absent** from #6; the preceding sentence ("…anxiety disorder or depression.") and the A2 opening ("If that anxiety doesn’t go away") are **present**; #6 is otherwise identical to A1+A2; `provenance.links` contains the URL with `removed_sentence: true`; a fixture with the sentence missing, duplicated or reworded → **fail** |
| Link handling (Q7) | anchor wording present in text, no `href`/URL in text, destinations present in `provenance.links` |
| States and review | every section starts `extracted` or `quarantined`; exactly **5** quarantines (#2, #9, #10, #12, #16: 2 note flags + 3 scanner flags) and 11 `extracted`; no code path sets `index_approved` except the review command; quarantined sections require `review_type=sensitive`; a changed `text_sha256` voids approval; the corpus builder rejects non-approved sections |
| Flags survive | the quarantine reasons survive normalisation, JSON round-trip and deduplication |
| Deduplication | both NCCIH pairs grouped; canonical correct; all citations kept in `also_cited_in`; group not indexable while any member is quarantined (including canonical approved + duplicate quarantined) |
| Dates (Q6) | `nccih-8-things` `published_date is None`; `retrieved_at` set |
| Determinism and logs | two runs give byte-identical output; captured logs contain no extracted sentence |

---

## 9. Conflicts, risks and open items

### 9.1 Conflicts between the review notes and the rules
| # | Conflict | Status |
|---|---|---|
| C1 | Printed URL sentence in approved PDF section #6 | ✅ **Resolved (rev. 3):** only that exact sentence is excluded; the URL is kept in provenance; the surrounding text is kept; dedicated tests (§8.2) |
| C2 | "self-destructive behaviors" in BPD (sensitive-topic scan) | ✅ **Resolved (rev. 3):** both BPD paragraphs quarantined; boundary unchanged; not rejected or deleted; sensitive review required. Count = 5. |
| C3 | Whole `#part_2493` quarantined (the review note had no flag) | ✅ Accepted under Q2 (boundaries kept; whole passage quarantined) |
| C4 | Review-note flags vs universal review | ✅ Not a contradiction: note flags → `quarantined` (sensitive review); all others → `standard` review |

**Wording note:** the C2 instruction attributes "self-destructive behaviors" to the CBT paragraph. In the source it's in the **DBT** paragraph (#9, p[3]); the CBT paragraph (#10, p[4]) contains "suicidal or self-harming behaviors". The outcome is the same either way: both are quarantined, which matches the five-section count you specified.

### 9.2 Risks
| Risk | Mitigation |
|---|---|
| Source markup or PDF layout changes on re-download | Hash binding refuses stale rules; structural checks fail safely; reviews are voided |
| ePub has no IDs | Heading text + exact paragraph count + prefixes must all agree |
| PDF regions depend on coordinates | Bound to the hash, straddle = 0, anchors, exact counts; no OCR fallback |
| Scanner false positives or negatives | Context-anchored patterns, 20 permanent cases, exact-string per-rule allowances only; recall over precision for the contacts category |
| Review burden (16 sections, 5 sensitive) | The sections are short; the `show` CLI displays one section at a time locally |
| Free-text notes interpreted into rules | Every rule carries a `basis:` field quoting the review-note phrase it implements |
| The synthetic PDF writer needs a dependency to generate fixtures | Decided at implementation time. Options: a minimal hand-written PDF in the test, or a dev-only dependency. Nothing installed yet. |

### 9.3 Boundaries that are less robust
- **BPD p[3] and p[4]:** no IDs, so they're found by heading text, position and text prefix.
- **The PDF regions:** coordinate-based.

Both are reliable for the hash-pinned files, as verified by the dry runs, and both fail safely on any revision. All the HTML boundaries are anchored to stable element IDs.

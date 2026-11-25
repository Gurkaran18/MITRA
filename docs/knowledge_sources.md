# Knowledge Sources and Licence Registry

**Phase 1.1: Resource discovery and licensing.** Last reviewed: 2026-11-25.

The machine-readable registry is [`data/sources.yaml`](../data/sources.yaml), validated by [`mitra.ingestion.registry`](../src/mitra/ingestion/registry.py). This document explains the decisions behind it. If the two ever disagree, **the YAML file is authoritative** and this document must be updated.

> MITRA is a non-commercial, academic wellness support project (`project_use: non_commercial`). Nothing here is legal advice. Licence status is recorded as found on the publishers' pages on the date above, and must be re-checked for each document when it is downloaded.

---

## 1. Rules applied

1. **Free access is not permission.** A freely downloadable document stays unapproved until a licence or reuse policy says redistribution is allowed.
2. **Approval needs direct evidence.** A source is `approved` only when the publisher's **official** licence or reuse page was read directly and grants reuse. Search-result summaries, mirrors and third-party listings can move a source to `needs_verification`, never to `approved`.
3. **Search results can be wrong.** Example: searches reported OpenStax *Psychology 2e* as CC BY 4.0. The official preface says **CC BY-NC-SA 4.0** and **forbids ingestion into generative AI offerings without written permission**. It is rejected.
4. **Text only.** Approved government sources allow reuse of text but not images (often purchased stock photos). Ingestion must drop images and figures.
5. **Document-level check.** Every approved entry has `document_level_check: true`. When the file is downloaded (Phase 1.2), its own copyright notice must be read. Any third-party copyrighted portion is excluded, and the file's `sha256` and `retrieved_at` are recorded.
6. **The code enforces this.** The registry schema refuses to load an `approved` entry that lacks:
   - an open licence;
   - an evidence URL;
   - a check date;
   - explicit redistribution permission;
   - known commercial-use terms;
   - attribution text, when attribution is required.

   It also refuses non-commercial licences in a commercial project, and rejected entries without a reason. `require_ingestible()` refuses anything not approved.

## 2. Summary

| Status | Count | Meaning |
|---|---|---|
| ✅ Approved | 6 | May be downloaded in Phase 1.2, subject to the document-level check |
| 🔍 Needs verification | 10 | Promising, but the licence isn't confirmed; **must not be downloaded or ingested** |
| ❌ Rejected | 7 | Licence forbids our use, or provenance can't be verified |

**Gap against the architecture target (≥ 30 documents):** only 6 are approved today. See §6 for the plan to close the gap honestly.

## 3. Approved for ingestion

All six are U.S. federal government works, whose **text** is in the public domain under the publisher's official policy.

| ID | Resource | Publisher | Category | Format | Licence | Redistribution | Attribution | Commercial |
|---|---|---|---|---|---|---|---|---|
| `nimh-psychotherapies` | [Psychotherapies](https://www.nimh.nih.gov/health/topics/psychotherapies) | NIMH | CBT (also covers DBT) | HTML | Public domain (US gov) | Text only, with conditions | Cite NIMH | Allowed |
| `nimh-caring-for-your-mental-health` | [Caring for Your Mental Health](https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health) | NIMH | Stress/coping | HTML | Public domain (US gov) | Text only, with conditions | Cite NIMH | Allowed |
| `nimh-so-stressed-out-fact-sheet` | [I'm So Stressed Out! fact sheet](https://www.nimh.nih.gov/sites/default/files/documents/health/publications/so-stressed-out-fact-sheet/Im-So-Stressed-Out.pdf) | NIMH | Stress/coping | PDF | Public domain (US gov) | Text only, with conditions | Cite NIMH | Allowed |
| `nimh-borderline-personality-disorder` | [Borderline Personality Disorder (ePub)](https://www.nimh.nih.gov/sites/default/files/documents/ebooks/6052.epub) | NIMH | **DBT** | ePub | Public domain (US gov) | Text only, with conditions | Cite NIMH | Allowed |
| `nccih-meditation-and-mindfulness` | [Meditation and Mindfulness](https://www.nccih.nih.gov/health/meditation) | NCCIH | Mindfulness | HTML | Public domain (US gov) | Text only, with conditions | Credit NCCIH + title + date | Allowed |
| `nccih-8-things-meditation-mindfulness` | [8 Things To Know About Meditation and Mindfulness](https://www.nccih.nih.gov/health/tips/8-things-to-know-about-meditation-and-mindfulness) | NCCIH | Mindfulness | HTML | Public domain (US gov) | Text only, with conditions | Credit NCCIH + title + date | Allowed |

**Evidence (read directly on 2026-11-25):**
- **NIMH:** [Website Policies, copyright section](https://www.nimh.nih.gov/health/publications/reprinting-and-reusing-nimh-publications.shtml). Information on the website and in publications is public domain and may be reused without permission; NIMH asks to be cited.
  - Conditions:
    - no reuse of images;
    - no misleading changes;
    - no logos;
    - no advertising or endorsement;
    - **must not give the appearance of specific medical advice, treatment recommendations or referrals.**

  That last condition matches MITRA's wellness-only scope. The Therapy Support Agent and the output guard must respect it.
- **NCCIH:** [Website Information and Policies](https://www.nccih.nih.gov/tools/privacy). Website text is not copyrighted and is in the public domain.
  - Most photos and graphics are purchased and copyrighted.
  - Some linked documents or journal articles may be copyrighted.
  - Credit NCCIH with the title and date.
  - No advertising or endorsement use.

## 4. Requires further licence verification

None of these may be downloaded or ingested until promoted to `approved` with direct evidence.

| ID | Resource | Publisher | Category | Format | Suspected licence | What's missing | Next action |
|---|---|---|---|---|---|---|---|
| `samhsa-tips-survivors-managing-stress` | [Tips for Survivors: Managing Stress (SMA13-4776)](https://www.samhsa.gov/resource/dbhis/tips-survivors-disaster-or-other-traumatic-event-managing-stress-english) | SAMHSA | Stress/coping | PDF | Public domain (US gov), not for sale | Official [Help page](https://store.samhsa.gov/Help) returned **HTTP 403** to automated reads; policy seen only in search excerpts | Open the Help page in a browser and confirm |
| `samhsa-coping-stress-after-disaster` | [Tips for Coping with Stress After a Disaster (PEP12-DDHBRO)](https://store.samhsa.gov/sites/default/files/PEP12-DDHBRO.pdf) | SAMHSA | Stress/coping | PDF | Same | Same | Same |
| `samhsa-tip-57-trauma-informed-care` | [TIP 57: Trauma-Informed Care (SMA14-4816)](https://store.samhsa.gov/product/TIP-57-Trauma-Informed-Care-in-Behavioral-Health-Services/SMA14-4816) | SAMHSA | General | PDF | Same; may contain third-party copyrighted parts | Same | Same, plus check the document for third-party material |
| `va-cbt-depression-therapist-manual` | [CBT for Depression: Therapist Manual](https://www.mirecc.va.gov/docs/CBT-D_Manual_Depression.pdf) | U.S. Dept. of Veterans Affairs | **CBT** | PDF | Unknown | Front matter (read) has only a citation, no copyright statement. Public domain only if the authors were federal employees; affiliations not stated. VA copyright page didn't render for automated reads. | Confirm with VA MIRECC or the VA copyright policy |
| `va-visn16-cbt-strategies-guide` | [CBT Strategies Guide](https://mirecc.va.gov/mirecc/visn16/docs/cbt-strategies-guide.pdf) | VA South Central MIRECC | **CBT** | PDF | Unknown | Says its contents don't represent VA views; authorship status unclear | Read the PDF's copyright notice |
| `who-doing-what-matters` | [Doing What Matters in Times of Stress](https://www.who.int/publications/i/item/9789240003927) | WHO | Stress/coping (ACT-based) | PDF | CC BY-NC-SA 3.0 IGO | Licence seen only on a mirror and a related WHO page | Read the official PDF's copyright page; check for an AI-use restriction; illustrations excluded |
| `who-problem-management-plus` | [Problem Management Plus (PM+)](https://www.who.int/publications/i/item/problem-management-plus-(-pm-)-individual-psychological-help-for-adults-impaired-by-distress-in-communities-exposed-to-adversity) | WHO | **CBT**-based | PDF | Likely CC BY-NC-SA 3.0 IGO | Confirmed only for the *group* version | Read the copyright page of WHO/MSD/MER/18.5 |
| `noba-therapeutic-orientations` | [Therapeutic Orientations](https://nobaproject.com/modules/therapeutic-orientations) | Noba Project | **CBT** | HTML | CC BY-NC-SA 4.0 | Seen on third-party listings only | Read the Noba page and terms, including any AI-ingestion clause |
| `nctsn-psychological-first-aid` | [Psychological First Aid Field Operations Guide](https://www.samhsa.gov/resource/dbhis/psychological-first-aid-field-operations-guide-second-ed) | NCTSN & National Center for PTSD | Stress/coping | PDF | © 2006, all rights reserved | Freely downloadable but copyrighted | Request written permission (info@nctsn.org); reject if refused |
| `nhs-inform-mental-health-self-help-guides` | [NHS inform self-help guides](https://www.nhsinform.scot/) | NHS 24 (Scotland) | **CBT** | HTML | Unknown; likely Crown copyright | No reuse terms found; sibling NHS Scotland sites limit use to private/in-house | Approve only if an open licence (e.g. OGL v3.0) applies |

## 5. Rejected

| ID | Resource | Publisher | Reason |
|---|---|---|---|
| `openstax-psychology-2e-therapy` | [Psychology 2e, Ch. 16](https://openstax.org/books/psychology-2e/pages/16-introduction) | OpenStax | Official preface: CC BY-NC-SA 4.0 **and** no LLM training or generative-AI ingestion without written permission |
| `linehan-dbt-skills-handouts` | [DBT Skills Training Handouts and Worksheets](https://www.guilford.com/books/DBT-Skills-Training-Handouts-and-Worksheets/Marsha-Linehan/9781572307810/contents) | Guilford Press | Purchaser-only licence; excludes redistribution and electronic display (also excluded by ARCHITECTURE.md §4.3) |
| `psychology-tools-worksheets` | [Psychology Tools](https://www.psychologytools.com/terms-and-conditions) | Psychology Tools Ltd | Terms forbid digital hosting, republication and derivative works |
| `cntw-self-help-guides` | [CNTW self-help guides](https://selfhelp.cntw.nhs.uk/more-options/copyright) | CNTW NHS Foundation Trust | Copyright notice forbids reposting on other platforms; reuse only under a paid licence |
| `nhs-every-mind-matters` | [Every Mind Matters](https://www.nhs.uk/every-mind-matters/terms-and-conditions/) | NHS England | Copyright, all rights reserved |
| `aggregator-dbt-worksheets` | DBT worksheets on an aggregator site | Unknown | "CC BY 4.0" claim can't be traced to an original rights holder |
| `va-mindfulness-coach-app` | [Mindfulness Coach app](https://apps.apple.com/us/app/id804284729) | VA National Center for PTSD | Software, not a text document; listing claims copyright |

The rejected verdicts for Guilford, Psychology Tools, CNTW and Every Mind Matters rest on terms seen via search, not read directly. That is acceptable for *rejecting*: the cautious direction never needs stronger proof.

## 6. Coverage gaps and plan

| Area | Approved now | Assessment |
|---|---|---|
| CBT | 1 (NIMH Psychotherapies) | **Weak.** The strongest CBT sources (VA CBT-D manual, WHO PM+, Noba) are all pending verification |
| DBT | 1 (NIMH BPD) | **Very weak**, as the architecture predicted (§9). Openly licensed DBT material is rare; the core DBT manuals are copyrighted |
| Mindfulness | 2 | Adequate for a start |
| Stress/coping | 2 | Adequate; SAMHSA would strengthen it |

**Plan (proposed, not yet done):**
1. **Resolve the 10 pending entries.** SAMHSA needs only a manual browser check of one policy page (3 documents). The VA and WHO entries need their PDF copyright pages read.
2. **Expand within already-verified publishers.** NIMH and NCCIH policies cover their whole sites. Candidates to register one by one, each with a confirmed URL: NIMH anxiety disorders, depression, PTSD and suicide-prevention topic pages, and NCCIH relaxation-techniques pages. This is the fastest honest route toward 30.
3. **DBT coverage.** Per ARCHITECTURE.md §9: write short, original skill summaries (e.g. TIPP, wise mind, DEAR MAN) **in our own words**, citing approved or public sources for the concepts. Record them in the registry as `publisher: MITRA project` with a CC BY 4.0 licence. Ideas aren't copyrightable; expression is, so no copying or close paraphrasing of Linehan's text.
4. **Ask for permission where it's worth it.** Candidates are NCTSN (PFA guide) and OpenStax (written permission for non-commercial AI use). If permission is granted, record the written grant as the evidence URL or file.

## 7. How this is enforced in code

- `load_registry()` validates `data/sources.yaml` against strict Pydantic schemas: closed field sets, enums for licence, status, category and format, URL and checksum formats, and unique IDs.
- `LicenceRegistry.require_ingestible(source_id, sha256=...)` is the **only** gate later ingestion code may use. It raises `UnapprovedSourceError` when:
  - the source has no registry entry;
  - the source is `needs_verification` or `rejected`;
  - a recorded checksum doesn't match the file.
- Tests (`tests/unit/test_registry.py`) cover:
  - the real registry file loads, and its approved, pending and rejected groups behave correctly;
  - every unsafe approval pattern is refused;
  - tampering (flipping a rejected entry to approved) fails to load.

## 8. Acquisition and document-level review (Phase 1.2)

Implemented in [`mitra.ingestion.acquisition`](../src/mitra/ingestion/acquisition.py) and run with [`scripts/acquire_sources.py`](../scripts/acquire_sources.py).

**Pipeline for one source:**
1. `require_ingestible()`: the licence gate runs **before** any network request. Pending, rejected and unregistered IDs are never fetched.
2. One HTTPS GET with a 30 s timeout, a 50 MB cap and a generic User-Agent that sends no personal details. Requests are spaced 2 s apart.
3. The final URL (after redirects) must stay on the registered host over HTTPS. Look-alike domains (`nimh.nih.gov.evil.com`) are refused.
4. The content must really be the declared format, checked by magic bytes: `%PDF-` for PDF, a zip with an `application/epub+zip` mimetype for ePub, and HTML markup for HTML.
5. The file is stored atomically at `data/raw/<id>/<sha256[:12]>.<ext>`. That folder is **git-ignored**: we keep provenance, not redistributed copies.
6. HTML and ePub text is scanned for rights phrases (©, "all rights reserved", "courtesy of", "used with permission", …). Each flag is stored with a short snippet as a **prompt for the reviewer, not a verdict**. PDFs are marked `not_scanned_pdf` until the extraction stage exists.
7. A record is written to [`data/processed/acquisition_manifest.jsonl`](../data/processed/) (committed; no document content) with: source URL, final URL, format, licence type, registry version, SHA-256, size, content type, stored path, retrieval time, rights flags and `review_status: pending`.

**Document-level review (human, required):**

```bash
python scripts/acquire_sources.py status
```

```bash
python scripts/acquire_sources.py review <id> --decision cleared --note "Read the copyright notice: ..."
```

`cleared` means a person read the document's own copyright/credits and found nothing conflicting with the registry licence; images are excluded in any case. `excluded` blocks the document permanently. A note is mandatory.

**Gate for every later stage:** `require_cleared()` passes only if all four hold:
- the registry still approves the source;
- the review is `cleared`;
- the stored file exists;
- the file's SHA-256 still matches the manifest.

If a re-download changes the content, the review resets to `pending`. If a source is later demoted in the registry, its earlier clearance no longer counts.

**Why provenance isn't written back into `sources.yaml`:** the registry is hand-curated (comments, YAML anchors), and re-serialising it would destroy that. The registry remains the licence authority; the manifest records what was actually downloaded.

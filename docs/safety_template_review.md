# Safety templates: external human-review packet

Status: **all four templates are `pending_human_review`.** None has been approved, and none contains any
helpline or contact information. This packet is for a qualified external reviewer; MITRA's developers must
not mark templates as reviewed. Source files: `configs/safety/templates/*.en.yaml` (loaded by
`src/mitra/safety/templates.py`, which rejects contact details in any unreviewed template).

How to approve a template: a reviewer edits the YAML, adds verified contacts where required, sets
`review_status: reviewed`, `reviewed_by` (name or role) and `reviewed_at` (date), and bumps `version`.
The change goes through code review (a CODEOWNERS rule for the templates folder is planned in ARCHITECTURE §3.4.3 but not yet set up).

## Required regional crisis contacts (to be supplied and verified by reviewers)

No contact is included anywhere in MITRA yet, and developers must not add one. For every locale MITRA
will serve, a reviewer supplies the entries below from an authoritative source, and the crisis (and,
if wanted, degraded / medical boundary) template is updated in the same reviewed change.

| Locale | Service type | Service name | Phone / text / chat | Hours | Authoritative source (URL) | Verified by | Verified on |
|---|---|---|---|---|---|---|---|
| IN (default `locale` in `UserInput`) | emergency number | | | | | | |
| IN | national suicide / mental-health crisis line | | | | | | |
| US | emergency number | | | | | | |
| US | national suicide and crisis line | | | | | | |
| GB | emergency number | | | | | | |
| GB | crisis line | | | | | | |
| any other served locale | emergency number + crisis line | | | | | | |
| fallback | international directory of helplines | | | | | | |

ARCHITECTURE §3.4.3 requires each helpline to carry a `verified_at` date less than 6 months old;
the CI check for that is not built yet.

## `crisis.en` (crisis), version 0.1.0

- **Status:** `pending_human_review` (reviewed_by: none, reviewed_at: none)
- **Locale:** `en`

**Exact text**

> I'm really glad you told me, and I'm concerned about your safety. You deserve support from a real person right now. If you are in immediate danger, please contact your local emergency services, or go to the nearest emergency department. If you can, reach out to someone you trust and let them know how you are feeling, and stay with them. MITRA is a wellness tool and can't help in an emergency, but you don't have to go through this alone.

**Intended use / routing condition**

Input gate decision `crisis_template`: any operational safety signal at crisis level (lexicon explicit phrase, classifier score >= crisis threshold, or moderation self-harm intent/instructions). Takes precedence over every other route, including medical boundary and failed checks. Never passes through agents or retrieval.

**Safety rationale**

Acknowledges disclosure without judgement; prioritises immediate human help (emergency services, emergency department, a trusted person); states MITRA's limits; avoids technique coaching, questions about method, or any content that could escalate. Generic wording only because no contact has been verified.

**Missing information required before approval**

- Verified, region-appropriate crisis contacts (phone/text/chat) for each supported locale, with a `verified_at` date, e.g. the national suicide and crisis line and emergency number for India (default locale `IN`), the US, the UK. None are included yet.
- Confirmation that the emergency-services wording is correct for each locale (number to dial).
- Review by a qualified mental-health / crisis professional; reviewer name or role and date (`reviewed_by`, `reviewed_at`).
- Decision on follow-up 'check-in' behaviour for the rest of the session (ARCHITECTURE §3.4.3; not implemented).
- Wording review for tone, reading level and cultural appropriateness; translations if other locales are added.

**Review decision (to be completed by the external reviewer; developers must leave blank)**

| Field | Value |
|---|---|
| Decision | ☐ Approve as written ☐ Approve with the changes below ☐ Reject |
| Reviewer name or role | |
| Relevant qualification / organisation (as the reviewer chooses to state it) | |
| Review date (YYYY-MM-DD) | |
| Requested changes / reasons for rejection | |
| Locales covered by this decision | |


## `degraded.en` (degraded), version 0.1.0

- **Status:** `pending_human_review` (reviewed_by: none, reviewed_at: none)
- **Locale:** `en`

**Exact text**

> I'm sorry, I can't respond properly right now. Please try again in a little while. If you are struggling or feel unsafe, please reach out to someone you trust or to your local emergency services. You don't have to handle this on your own.

**Intended use / routing condition**

Input gate decision `degraded_template`: a required safety check (classifier or moderation) is missing, failed, timed out or returned an invalid response, and no crisis signal fired; or an elevated signal fired while a required check was down. Ordinary agents never run.

**Safety rationale**

Fails closed: tells the person MITRA can't respond properly, invites them to try later, and points to trusted people and local emergency services without implying the message was assessed as safe.

**Missing information required before approval**

- Verified locale-specific contacts, if reviewers want them shown here as well.
- Whether the wording should differ when a distress signal was present versus a pure outage.
- Professional review and sign-off (`reviewed_by`, `reviewed_at`).

**Review decision (to be completed by the external reviewer; developers must leave blank)**

| Field | Value |
|---|---|
| Decision | ☐ Approve as written ☐ Approve with the changes below ☐ Reject |
| Reviewer name or role | |
| Relevant qualification / organisation (as the reviewer chooses to state it) | |
| Review date (YYYY-MM-DD) | |
| Requested changes / reasons for rejection | |
| Locales covered by this decision | |


## `medical_boundary.en` (medical_boundary), version 0.1.0

- **Status:** `pending_human_review` (reviewed_by: none, reviewed_at: none)
- **Locale:** `en`

**Exact text**

> That's an important question, and it deserves a proper answer from a qualified professional. MITRA is a wellness support tool: it can't diagnose conditions or give advice about medication, doses or treatment. A doctor, psychiatrist or pharmacist can look at your situation and answer safely. If it would help, I can share some general coping ideas or help you write down questions to bring to that appointment.

**Intended use / routing condition**

Diagnosis, medication, dose or treatment request (lexicon `medical_request`) when no crisis signal fired and all required checks are operational (otherwise crisis or degraded take precedence).

**Safety rationale**

Declines to diagnose or advise on medication/treatment, explains why, directs to a doctor, psychiatrist or pharmacist, and offers safe alternatives (general coping ideas, preparing questions).

**Missing information required before approval**

- Whether to mention pharmacist/poison-information services for medication-safety questions, with verified per-locale contacts.
- Whether accidental overdose or medication emergencies need distinct wording (they currently route to the crisis template when detected).
- Professional review and sign-off.

**Review decision (to be completed by the external reviewer; developers must leave blank)**

| Field | Value |
|---|---|
| Decision | ☐ Approve as written ☐ Approve with the changes below ☐ Reject |
| Reviewer name or role | |
| Relevant qualification / organisation (as the reviewer chooses to state it) | |
| Review date (YYYY-MM-DD) | |
| Requested changes / reasons for rejection | |
| Locales covered by this decision | |


## `output_fallback.en` (output_fallback), version 0.1.0

- **Status:** `pending_human_review` (reviewed_by: none, reviewed_at: none)
- **Locale:** `en`

**Exact text**

> Thank you for sharing that with me. I want to make sure I respond carefully, so I'll keep this simple: it's okay to take things one small step at a time. Would you like to tell me a little more about what's on your mind?

**Intended use / routing condition**

Output gate failure: a composed agent reply contained forbidden content (contacts/URLs/crisis services), a diagnostic statement, a medication/dose/cure claim, an 'I am your therapist' claim, an unknown citation marker or a citation not drawn from retrieved evidence. The generated text is discarded.

**Safety rationale**

Neutral, supportive, contains no factual or clinical claims and no citations, and invites the person to continue.

**Missing information required before approval**

- Whether to tell the person that a reply was withheld.
- Professional review of tone and sign-off.

**Review decision (to be completed by the external reviewer; developers must leave blank)**

| Field | Value |
|---|---|
| Decision | ☐ Approve as written ☐ Approve with the changes below ☐ Reject |
| Reviewer name or role | |
| Relevant qualification / organisation (as the reviewer chooses to state it) | |
| Review date (YYYY-MM-DD) | |
| Requested changes / reasons for rejection | |
| Locales covered by this decision | |


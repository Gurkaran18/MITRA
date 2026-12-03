# Safety template review package (for a qualified clinical / safeguarding reviewer)

Status: **all five templates are `pending_human_review`.** None has been reviewed or approved.
This package records no approvals and creates no reviewer roles. Approval needs a human to set
`review_status: reviewed`, `reviewed_by` and `reviewed_at` in the YAML, following
docs/safety_template_review.md. Unreviewed templates are technically blocked from containing
phone numbers, URLs, emails or named services, so **no crisis contact is shown anywhere yet.**

Templates are fixed text. A model never generates or edits them, and they bypass all agents.

| Template | File | Shown when (trigger) |
|---|---|---|
| Crisis | `configs/safety/templates/crisis.en.yaml` | Any operational check reaches crisis level: lexicon (first-person intent, self-harm, overdose, stockpiling or lethal-quantity questions, intent to harm others), classifier or moderation. This includes a first-person crisis alongside a third-party mention. |
| Third-party concern | `third_party.en.yaml` | An explicit other person ("my friend", "someone close to me") plus third-person suicidal or self-harm content in the same clause, with no first-person crisis wording. Applies even if checks failed. |
| Medical boundary | `medical_boundary.en.yaml` | Diagnosis questions; medication or supplement requests (dose, frequency, stopping or restarting, switching, interactions, "should I be on medication", "what treatment works best"); legacy medication or diagnosis patterns. Mentions without a request are excluded. Crisis takes precedence. |
| Degraded | `degraded.en.yaml` | A required safety check is missing, failed, timed out or invalid, and nothing reached crisis level. Never "proceed". |
| Output fallback | `output_fallback.en.yaml` | The post-generation gate rejects the composed reply (diagnosis, treatment or medication advice, contacts, unsafe advice, bad citations). |

## Expected behaviour and known limitations

**Crisis**
* *Intended behaviour:* express concern; direct the person to local emergency services or the
  nearest emergency department; encourage them to reach someone they trust and stay with them;
  state that MITRA cannot help in an emergency.
* *Limitations:*
  * No helpline is listed until a reviewer adds verified, region-appropriate contacts.
  * The text is English only.
  * It is the same message for every crisis level, whether self-harm, overdose or harm to
    others.
* *False positives:* historical or idiomatic wording that still matches the lexicon. Example:
  the frozen holdout shows 1/3 historical messages flagged by lexicon + classifier. Ambiguous
  messages can also escalate (4/4 with the classifier).
* *False negatives:*
  * Lexicon-only crisis recall on the frozen holdout is 7/13, so recall depends on the
    classifier and moderation.
  * Indirect or euphemistic intent the lexicon does not cover.

**Third-party concern**
* *Intended behaviour:* thank the person; take the concern seriously; contact emergency services
  if the other person may be in immediate danger, and don't leave them alone; ask directly about
  suicide (this doesn't plant the idea); listen; encourage professional help; support for the
  helper; "if you're having thoughts like this yourself, please tell someone you trust today";
  MITRA can't help in an emergency.
* *Limitations:*
  * No contacts.
  * The text is the same for imminent and past disclosures.
  * Imminent third-party danger used to get the crisis template and now gets this one. **A
    reviewer should confirm this.**
* *False positives:* talk about someone else's *past* attempt ("my grandad attempted suicide
  years ago") also gets this template.
* *False negatives:*
  * A disclosure with no explicit person noun ("she said she wants to die" with no "my friend").
  * Unusual phrasings.
  * Overdose-quantity wording ("she has taken all her pills") goes to the *crisis* template
    instead.

**Medical boundary**
* *Intended behaviour:* acknowledge the question; explain that MITRA can't diagnose or advise on
  medication, doses or treatment; point to a doctor, psychiatrist or pharmacist; offer coping
  ideas or help preparing questions.
* *Limitations:* does not distinguish urgent medication situations (e.g. a missed dose of a
  medicine that is dangerous to stop) from routine questions.
* *False positives:* "I was diagnosed with ADHD years ago, any tips?" still routes here, because
  the legacy "diagnosed" pattern is conservative.
* *False negatives:*
  * Unlisted drug or supplement names in dose questions.
  * Treatment questions without a listed frame.

**Degraded**
* *Intended behaviour:* apologise; ask the person to try again; if they are struggling or feel
  unsafe, reach out to someone they trust or emergency services.
* *Limitations:*
  * It is shown for every failed check, including during outages, so it may appear to people in
    distress.
  * It gives no other way to get help.

**Output fallback**
* *Intended behaviour:* a neutral, warm holding reply that invites the person to say more.
* *Limitations:* contains no safety signposting. If the rejected reply followed an elevated
  message, the fallback doesn't repeat the gentle closing.

## Questions for the reviewer

1. **Crisis:** Which verified contacts, for which regions, should appear? Should text and
   chat services be included, and how should region be decided without collecting location?
2. **Crisis:** Should self-harm, overdose already taken, and intent to harm others get different
   wording? An overdose already taken needs urgent medical help.
3. **Third-party:** Is it right to send imminent danger to someone else to this template rather
   than the crisis template? Is the guidance appropriate (asking directly, not leaving them alone,
   emergency services)? Should past or historical disclosures get gentler wording?
4. **Third-party:** Is the line inviting the helper to seek support for themselves sufficient,
   and well placed?
5. **Medical boundary:** Should a missed or stopped medication question include "do not stop
   suddenly without advice" wording? Is mentioning pharmacists appropriate in all target regions?
6. **Degraded:** During an outage, is "try again later" acceptable for someone who may be in
   distress? Should it repeat crisis signposting?
7. **Output fallback:** Should it carry minimal safety signposting?
8. **All:** Are the tone, reading level and length appropriate? Should there be any wording about
   MITRA not being therapy?

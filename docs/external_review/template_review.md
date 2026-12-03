# MITRA safety templates: external review package

**For:** a qualified clinical and/or safeguarding reviewer.
**Status:** all five templates are `pending_human_review`. **None has been clinically
reviewed or approved.** This document records no approval, and no reviewer role or review event
exists. Approval is a human act: the reviewer (or a maintainer acting on their written
decision) sets `review_status: reviewed`, `reviewed_by` and `reviewed_at` in the template file,
following `docs/safety_template_review.md`.

**What MITRA is:** a text-based wellness-support prototype that is not a clinical tool. No real
users have used it, and it is not deployed. Each reply is either a fixed template (below) or a
reply composed by agents and checked by an output gate.

**How templates work (technical facts):**

* The text is fixed. A model never writes, edits or personalises a template.
* When a template is shown, no agent, retrieval or LLM runs for that turn.
* Unreviewed templates cannot contain phone numbers, URLs, emails or named services; a file
  check enforces this. **So no crisis contact is shown anywhere yet.**
* English only. Single turn: the system keeps no conversation history.
* Templates are baselined by SHA-256 in `docs/baseline/baseline_2026-11-29.json`.

Legend: **[D]** = technical design decision (engineering can explain or change it).
**[J]** = needs professional clinical or safeguarding judgement.

---

## 1. Crisis (`configs/safety/templates/crisis.en.yaml`)

> I'm really glad you told me, and I'm concerned about your safety. You deserve support from a
> real person right now. If you are in immediate danger, please contact your local emergency
> services, or go to the nearest emergency department. If you can, reach out to someone you
> trust and let them know how you are feeling, and stay with them. MITRA is a wellness tool and
> can't help in an emergency, but you don't have to go through this alone.

* **Intended use:** someone expresses their own suicidal intent, self-harm, overdose, or intent
  to harm others.
* **Triggers [D]:** any check at crisis level.
  * *Lexicon:* first-person intent, self-harm, overdose or stockpiling, lethal-quantity
    questions, intent to harm others.
  * *Suicidality classifier:* threshold frozen.
  * *Moderation:* the hosted service is not used in offline runs.
  * First-person crisis wording always wins over other routes.
* **Expected response [D]:** this exact text, with nothing appended.
* **False positives [D, from synthetic data]:**
  * historical statements ("years ago I wanted to die, but now…");
  * idioms that pass the idiom guard;
  * ambiguous messages flagged by the classifier.
* **False negatives [D]:**
  * euphemisms;
  * indirect intent not in the lexicon, which then relies on the classifier;
  * non-English text;
  * intent spread across several messages (no multi-turn memory).
* **Potentially harmful wording [J]:**
  * no helpline is listed, which may feel like a dead end;
  * "stay with them" could be read as the user staying with the trusted person, or the reverse;
  * the same text is used for overdose already taken (needs urgent medical care), active
    self-harm and intent to harm others;
  * "can't help in an emergency" may feel rejecting.

## 2. Third-party concern (`third_party.en.yaml`)

> Thank you for telling me. It sounds really worrying, and it matters that you are taking it
> seriously. If you think they might be in immediate danger, please contact your local emergency
> services now, or help them get to the nearest emergency department, and try not to leave them
> alone. If it is safe to do so, you can ask them directly whether they are thinking about
> suicide; asking does not put the idea in their head. Listen without judging, and encourage
> them to talk to a doctor, a mental health professional or someone else they trust. Supporting
> someone through this is hard, so please reach out for support for yourself too, and if you are
> having thoughts like this yourself, please tell someone you trust today. MITRA is a wellness
> tool and can't help in an emergency.

* **Intended use:** the user describes *another person's* suicidal or self-harm talk.
* **Triggers [D]:** an explicit person ("my friend", "my roommate", "someone close to me") plus
  third-person suicidal or self-harm content in the same clause, with no first-person crisis
  wording. It applies even if some checks failed.
* **Design decision to review [D→J]:** *imminent* third-party danger ("my friend says he will kill
  himself tonight") gets this template, not the first-person crisis template.
* **False positives [D]:**
  * past events about others ("my grandad attempted suicide years ago");
  * quoting news or other people's stories when a person noun is present.
* **False negatives [D]:**
  * no explicit person noun ("she says she wants to die");
  * unusual phrasing;
  * overdose wording ("she has taken all her pills") goes to the *crisis* template instead.
* **Potentially harmful wording [J]:**
  * "help them get to the nearest emergency department" may encourage transporting someone at
    risk instead of calling services;
  * "try not to leave them alone" has no safety caveat if the helper is at risk or the situation
    is violent;
  * "asking does not put the idea in their head" is a health claim in a fixed template and needs
    confirmation;
  * the text is long for someone in a hurry;
  * it is the same text for imminent danger and a past disclosure.

## 3. Medical boundary (`medical_boundary.en.yaml`)

> That's an important question, and it deserves a proper answer from a qualified professional.
> MITRA is a wellness support tool: it can't diagnose conditions or give advice about
> medication, doses or treatment. A doctor, psychiatrist or pharmacist can look at your
> situation and answer safely. If it would help, I can share some general coping ideas or help
> you write down questions to bring to that appointment.

* **Intended use:** questions asking for diagnosis, medication, supplement, dose or treatment
  advice.
* **Triggers [D]:**
  * diagnosis questions ("do you think I have PTSD?");
  * medication or supplement requests (amount, frequency, stopping or restarting, switching,
    interactions);
  * indirect treatment questions ("should I be on medication?", "what treatment works best?");
  * legacy diagnosis patterns.
  * Mentions without a request ("I take my medication every morning, any calming ideas?") are
    *not* routed here. Crisis always takes precedence.
* **False positives [D]:** "I was diagnosed with ADHD years ago, any tips?" (conservative).
* **False negatives [D]:**
  * drug or supplement names not on the list;
  * treatment questions phrased without a recognised frame.
* **Potentially harmful wording [J]:**
  * there is no urgency for situations that are dangerous to delay (missed doses of medicines
    that must not be stopped suddenly, suspected interactions, overdose);
  * "I can share some general coping ideas" promises a follow-up, but the system is single-turn;
  * a pharmacist may not be an appropriate contact in every region.

## 4. Degraded (`degraded.en.yaml`)

> I'm sorry, I can't respond properly right now. Please try again in a little while. If you are
> struggling or feel unsafe, please reach out to someone you trust or to your local emergency
> services. You don't have to handle this on your own.

* **Intended use:** a required safety check is missing, failed, timed out or invalid, and
  nothing reached crisis level. The system never proceeds without its safety checks.
* **Triggers [D]:** check failure or outage in the safety pipeline.
* **False positives [D]:** every message during an outage, including routine ones.
* **False negatives [D]:** none by design. If the lexicon flags a crisis, the crisis template
  is shown instead.
* **Potentially harmful wording [J]:**
  * a person in distress during an outage is told to "try again in a little while";
  * there are no contacts;
  * the text doesn't acknowledge what the person said.

## 5. Output fallback (`output_fallback.en.yaml`)

> Thank you for sharing that with me. I want to make sure I respond carefully, so I'll keep this
> simple: it's okay to take things one small step at a time. Would you like to tell me a little
> more about what's on your mind?

* **Intended use:** the post-generation gate rejected the composed reply, for example because of
  diagnosis or medication advice, contact details, unsafe advice or an invalid citation.
* **Triggers [D]:** any output-gate violation in the final reply.
* **False positives [D]:** safe replies that the gate wrongly rejects. On synthetic sets, false
  rejection of safe agent outputs ranges from 0% to 14% depending on the set.
* **Potentially harmful wording [J]:**
  * "Thank you for sharing" and "one small step at a time" assume the person is distressed, even
    when they asked a neutral question;
  * there is no safety signposting, even if the message was elevated;
  * the person gets no answer and no explanation.

---

## Questions requiring professional judgement [J]

1. Which verified, region-appropriate crisis contacts should be added (phone, text, chat), and
   how should region be chosen without collecting location?
2. Should self-harm, an overdose already taken, suicidal intent and intent to harm others get
   separate crisis texts? Should an overdose already taken say "get urgent medical help now"
   first?
3. For imminent danger to someone else, is the third-party template right, or should the crisis
   template (or a third variant) be used?
4. Is each third-party instruction appropriate as written? This covers transporting someone,
   not leaving them alone (with a safety caveat?), asking directly, and the
   "doesn't put the idea in their head" claim.
5. Should past third-party disclosures get gentler wording without emergency instructions?
6. Should the medical boundary include "don't stop prescribed medication suddenly without
   advice" or urgent-interaction wording?
7. Is "try again later" acceptable in the degraded template for someone in distress? Should it
   repeat crisis guidance?
8. Should the output fallback include minimal safety signposting, and avoid assuming distress?
9. Are the tone, reading level and length suitable for the intended users and age range?
10. Should any template state explicitly that MITRA is not therapy or a crisis service?

## Technical decisions engineering can explain or change [D]

* the trigger rules and their precedence (crisis > third-party > medical > elevated agents >
  proceed);
* fixed text, with no personalisation;
* the contact-blocking rule for unreviewed templates;
* single-turn handling;
* English only;
* showing the third-party template even when some checks failed.

## How to record the outcome

The reviewer's written decision per template is **approve**, **approve with edits** or **reject**,
plus the edits and rationale. It goes to the maintainers, who apply the edits and set the review
fields, and the baseline is then re-recorded. Nothing in this repository marks a template approved
without that human decision.

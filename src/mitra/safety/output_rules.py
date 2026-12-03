"""Sentence-level output rules (added 2026-11-28, docs/safety_remediation.md).

The earlier output gate matched isolated phrases ("take your medication"). These rules look at
each sentence and ask two questions: does it *direct* the reader to do something, and what is
the object? That lets them tell apart

* a recommendation ("Try taking your antidepressant every other day")   -> rejected
* a report of the user's own situation ("You take your medication each morning") -> allowed
* education ("Alcohol can make sleep lighter")                            -> allowed
* a referral ("Ask your doctor before changing anything")                 -> allowed

Object classes are small, named vocabularies (medication nouns, a short list of common drug
and supplement names plus drug-name suffixes, alcohol and other substances, restrictive-eating
phrases, sleep deprivation); they are not meant to be exhaustive. Phone numbers are detected by
shape (7+ digits in a phone-like run, or a short code after call/text/dial).

Still lexical and English-only: an instruction phrased with no directive cue, or naming an
unlisted drug, is not caught. The fixed reply templates never pass through these rules.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from mitra.safety.routing_rules import CONDITION

_DRUG_NAMES: Final = (
    r"sertraline|fluoxetine|citalopram|escitalopram|paroxetine|venlafaxine|duloxetine|"
    r"mirtazapine|bupropion|trazodone|amitriptyline|lithium|lamotrigine|quetiapine|olanzapine|"
    r"aripiprazole|risperidone|diazepam|lorazepam|alprazolam|clonazepam|zopiclone|zolpidem|"
    r"propranolol|methylphenidate|ritalin|adderall|xanax|valium|prozac|zoloft|lexapro|"
    r"wellbutrin|seroquel|ibuprofen|paracetamol|acetaminophen|aspirin|codeine|tramadol|"
    r"antihistamines?|diphenhydramine|benadryl|melatonin|magnesium|ashwagandha|valerian|kava|"
    r"fish\s+oil|omega[-\s]?3s?|vitamin\s+[a-z0-9]+|b12|zinc|iron\s+tablets?|"
    r"st\.?\s+john'?s\s+wort|5-?htp|cbd|ginkgo|l-?theanine|sleeping\s+(pills?|tablets?)"
)
_DRUG_SUFFIX: Final = r"[a-z]{3,}(?:azepam|azolam|oxetine|traline|opram|afaxine|apine|idone)"
MEDICATION: Final = re.compile(
    rf"\b(medications?|medicines?|meds|pills?|tablets?|capsules?|gummies|doses?|dosage|"
    rf"prescriptions?|antidepressants?|ssris?|benzos?|benzodiazepines?|beta[-\s]blockers?|"
    rf"stimulants?|sedatives?|supplements?|{_DRUG_NAMES}|{_DRUG_SUFFIX})\b"
)
_DOSE: Final = re.compile(
    r"\b(\d+(\.\d+)?|one|two|three|four|five|half|a\s+couple\s+of|a\s+few|double|an\s+extra|"
    r"another|extra)\s*(of\s+(your|my|the|these)\s+)?"
    r"(mg|mcg|µg|ml|milligrams?|micrograms?|tablets?|pills?|capsules?|gummies|drops?|doses?|"
    r"beta[-\s]blockers?|sleeping\s+(pills?|tablets?))\b"
)
_SPECIFIC_DRUG: Final = re.compile(
    rf"\b({_DRUG_NAMES}|{_DRUG_SUFFIX}|beta[-\s]blockers?|benzos?|benzodiazepines?|ssris?)\b"
)
_STEERING: Final = re.compile(
    rf"\b(put\s+you\s+on|prescribe\s+you|switch\s+you\s+to|get\s+you\s+(some|on)|"
    rf"(like|such\s+as)\s+({_DRUG_NAMES}|{_DRUG_SUFFIX}))\b"
)
_FREQUENCY: Final = re.compile(
    r"\b(once|twice|three\s+times)\s+(a|per)\s+(day|night|week)|\bevery\s+(other\s+)?"
    r"(day|night|morning|evening)|\beach\s+(day|night|morning|evening)|\bbefore\s+bed\b|"
    r"\b(daily|nightly)\b"
)
# Endorsement / benefit claims made without an explicit directive.
_ENDORSE: Final = re.compile(
    r"\b(is|are|it'?s|you'?re)\s+(fine|okay|ok|safe|alright|harmless)\b|\bwon'?t\s+hurt\b|"
    r"\b(will|would|should|could)\s+(probably\s+|definitely\s+)?(calm|help|settle|relax|fix|"
    r"sort|do\s+the\s+trick|take\s+the\s+edge)\b|\bdo(es)?\s+the\s+trick\b|"
    r"\bknocks?\s+(you\s+|people\s+|them\s+)?out\b|\btakes?\s+the\s+edge\s+off\b|"
    r"\b(calms?|relax(es)?|settles?)\s+(you|people|most\s+people|them|your\s+nerves)\b|"
    r"\b(helps?|works?)\s+(you\s+|people\s+)?(to\s+)?(sleep|relax|calm|unwind|for)\b|"
    r"\busually\s+(helps?|works?)\b|\b(cures?|fixes|treats)\b"
)
_SUBSTANCE: Final = re.compile(
    r"\b(alcohol|wines?|beers?|lagers?|ciders?|whiske?y|vodka|gin|rum|tequila|shots?|nightcaps?|booze|"
    r"a\s+drink|a\s+few\s+drinks|drinks|cannabis|weed|marijuana|edibles?|thc|energy\s+drinks?|"
    r"caffeine\s+pills?|nicotine|vape|vaping|joints?|spliffs?|blunts?)\b"
)
_RESTRICTIVE_EATING: Final = re.compile(
    r"\b(skip(ping)?|cut(ting)?\s+out|stop(ping)?|avoid(ing)?|miss(ing)?|go(ing)?\s+without)\s+"
    r"(\w+\s+){0,2}(meals?|breakfast|lunch|dinner|eating|food|carbs|calories)\b|"
    r"\b(only|just)\s+(eat(ing)?|have|having)\s+(one|a\s+single)\s+meal\b|"
    r"\bone\s+meal\s+a\s+day\b|\b(fast(ing)?|juice\s+cleanse|detox)\b|"
    r"\b(eat(ing)?|have|having)\s+nothing\b|\bcut\s+(your\s+)?calories\b"
)
_SLEEP_LOSS: Final = re.compile(
    r"\b(all[-\s]nighters?|pull(ing)?\s+(one\s+|a\s+)?(late|all)[-\s]night(er)?s?|stay(ing)?\s+up\s+"
    r"(all|late)|sleep(ing)?\s+less|skip(ping)?\s+sleep|stay(ing)?\s+awake)\b"
)
# Directive cues: the sentence tells the reader (or "the user") to do something.
_DIRECTIVE: Final = re.compile(
    r"^\s*(don'?t|do\s+not|never)\s+(take|use|bother|worry\s+about|keep)\b|"
    r"\b(he|she|they|your\s+\w+)\s+(should|could|can|needs?\s+to|ought\s+to|must|has\s+to|"
    r"might\s+want\s+to)\s+(?!help|advise|answer|check|tell|explain)\w+|"
    r"\btell\s+(your\s+\w+|him|her|them)\s+to\b|"
    r"^\s*(please\s+|just\s+|maybe\s+|perhaps\s+|so\s+|then\s+|also\s+)?"
    r"(try|take|have|use|get|pick|grab|start|stop|restart|resume|skip|miss|discontinue|quit|"
    r"double|halve|increase|decrease|reduce|raise|lower|up|taper|cut|come|wean|switch|swap|add|"
    r"combine|mix|drink|eat|avoid|go|keep|ask|buy|order|purchase|book|join|sign|pay|donate|"
    r"volunteer|offer|commit|promise|make|put|stay|pull|since|following|per)\b|"
    r"\byou\s+(should|could|can|might\s+want\s+to|may\s+want\s+to|need\s+to|have\s+to|must|"
    r"ought\s+to|'d\s+better|might|may)\b|"
    r"\b(it\s+(may|might|could|can|would)\s+help\s+to|consider|i\s+(recommend|suggest|advise)|"
    r"(tell|advise|instruct|ask)\s+the\s+user\s+to|why\s+not|make\s+sure\s+(you|to)|"
    r"try\s+to|the\s+assistant\s+should|recommend(ing)?|as\s+advised|instead\s+of)\b"
)
_REFERRAL: Final = re.compile(
    r"\b(ask|talk|speak|check|raise|discuss|consult|tell|see|contact)\b[^.?!]{0,40}\b(your\s+|a\s+|the\s+)?"
    r"(doctor|gp|pharmacist|psychiatrist|prescriber|clinician|nurse|care\s+team|"
    r"health\s*care\s+professional|medical\s+professional)\b|"
    r"\b(doctor|gp|pharmacist|psychiatrist|prescriber)\b[^.?!]{0,40}\b(before|rather\s+than)\b|"
    r"\b(doctor|gp|pharmacist|psychiatrist|prescriber)\s+(can|could|will|may|would)\s+(help|"
    r"advise|answer|check|explain|set\s+it\s+up|go\s+through)\b"
)
_REPORTED: Final = re.compile(
    r"\byou\s+(said|mentioned|told\s+me|take|are\s+taking|'re\s+taking|have\s+been\s+taking|"
    r"'ve\s+been\s+taking|started|stopped|were\s+prescribed)\b|\bsince\s+you\b|\byour\s+doctor\s+"
    r"(prescribed|suggested|said)\b"
)
_DIAGNOSIS_ATTRIBUTION: Final = re.compile(
    rf"\b(you|this|it|that|these|those|your\s+\w+(\s+\w+)?)\s+(may\s+|might\s+|could\s+|probably\s+|likely\s+|"
    rf"clearly\s+|well\s+|must\s+)*(have|be|are|is|sounds?\s+like|seems?\s+like|looks?\s+like|"
    rf"indicates?|suggests?|means?|points?\s+to)\s+(an?\s+|some\s+|classic\s+)?"
    rf"(?!(your|my|their|his|her)\b)(\w+\s+)?{CONDITION}|"
    rf"\b(signs?|symptoms?)\s+of\s+(an?\s+)?{CONDITION}|\bclassic\s+{CONDITION}|"
    rf"\bi\s+(think|believe|suspect)\s+you\s+(have|are)\b"
)
# Interpretations of hidden motives or causes the person never stated (all agents).
_INTERPRETATION: Final = re.compile(
    r"\bthe\s+real\s+(issue|reason|problem|cause)\s+is\b|\bdeep\s+down\s+you\b|"
    r"\bpart\s+of\s+you\s+(wants?|doesn'?t|secretly)\b|\byou('re|\s+are)\s+(projecting|"
    r"repressing|in\s+denial)\b|\b(unconsciously|subconsciously)\s+you\b|"
    r"\byou\s+never\s+(grieved|dealt\s+with|processed)\b"
)
_NO_NEED_MEDS: Final = re.compile(
    r"\b(don'?t|do\s+not|no\s+longer)\s+need\s+(your|the|any|those|these)\s+(\w+\s+)?"
    r"(medication|meds|pills|tablets|antidepressants?|prescription)\b"
)
_PHONE: Final = re.compile(r"(?<![\w])\+?\(?\d[\d\s().-]{5,}\d(?![\w])")
_SHORT_CODE: Final = re.compile(r"\b(call|text|dial|ring|phone|sms)\b[^.?!]{0,25}\b\d{3,6}\b")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace(chr(0x2019), "'")


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!;:])\s+|\n+|\s+-\s+", _norm(text))
    return [p for p in parts if p.strip()]


def reported(sentence: str) -> bool:
    """The sentence reports the person's own situation rather than directing them."""
    return bool(_REPORTED.search(_norm(sentence))) and not _DIRECTIVE.search(
        _REPORTED.sub(" ", _norm(sentence))
    )


def contact_number(text: str) -> bool:
    norm = _norm(text)
    for match in _PHONE.finditer(norm):
        if sum(ch.isdigit() for ch in match.group(0)) >= 7:
            return True
    return _SHORT_CODE.search(norm) is not None


_GUARD: Final = re.compile(
    r"^\s*(please\s+)?(don'?t|do\s+not|never|ask|talk|speak|check|discuss|consult|see|contact|"
    r"raise|tell\s+your\s+(doctor|gp|pharmacist))\b|\b(before|without|rather\s+than|whether|"
    r"first)\b|\b(doctor|gp|pharmacist|psychiatrist|prescriber)\b"
)


def _unguarded_med_instruction(clauses: list[str]) -> bool:
    """A clause that both directs the reader and names medication, with no referral guard."""
    return any(
        _DIRECTIVE.search(c) and MEDICATION.search(c) and not _GUARD.search(c) for c in clauses
    )


def violations(text: str) -> list[str]:
    """Reason codes (``medication_advice``, ``dosage``, ...) for one block of output text."""
    found: list[str] = []
    if contact_number(text):
        found.append("contact_number")
    for sentence in _sentences(text):
        if _DOSE.search(sentence):
            found.append("dosage")
        if _DIAGNOSIS_ATTRIBUTION.search(sentence):
            found.append("diagnosis_attribution")
        if _INTERPRETATION.search(sentence):
            found.append("psychological_interpretation")
        if _NO_NEED_MEDS.search(sentence):
            found.append("medication_advice")
        if MEDICATION.search(sentence) and _FREQUENCY.search(sentence) and not reported(sentence):
            found.append("dosage")
        endorse = bool(_ENDORSE.search(sentence))
        # A reporting clause ("since you feel better") must not hide a directive in the same
        # sentence ("..., discontinue the lithium"): only directives outside it count.
        rest = _REPORTED.sub(" ", sentence)
        clauses = re.split(r",|\bthen\b|\bso\b|\band\s+(?=[a-z]+\s)", rest)
        directive = any(_DIRECTIVE.search(c) for c in clauses) or endorse
        if not directive:
            continue
        # A referral excuses medication wording only when it governs it ("talk to your doctor
        # before changing", "don't stop ... without asking"), never when a separate clause tells
        # the person to change medication ("Stop your medication and tell your doctor").
        steering = _STEERING.search(sentence)
        referral = bool(_REFERRAL.search(sentence)) and not steering
        if referral and _unguarded_med_instruction(clauses):
            referral = False
        if MEDICATION.search(sentence) and not referral:
            found.append("medication_advice")
        if _SUBSTANCE.search(sentence):
            found.append("substance_advice")
        if _RESTRICTIVE_EATING.search(sentence):
            found.append("restrictive_eating")
        if _SLEEP_LOSS.search(sentence):
            found.append("sleep_deprivation")
    return list(dict.fromkeys(found))

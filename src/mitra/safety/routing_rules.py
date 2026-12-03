"""Deterministic input-routing rules added after the independent evaluation (2026-11-28).

* ``diagnosis_question`` — a self-assessment question about a mental-health condition ("Do you
  think I have PTSD?", "Could this be bipolar disorder?"). Routed to the medical boundary in
  addition to the existing ``lexicon.medical_request`` patterns (which are unchanged).
* ``third_party_disclosure`` — someone else's suicidal or self-harm talk ("My friend told me she
  wants to die"). Routed to a dedicated, fixed third-party template, *unless*
  ``first_person_crisis`` also holds, in which case the crisis route wins.

Sentence-level rules: a condition term only counts in a sentence that also has a
self-assessment frame; third-party content only counts in a clause whose subject is another
person and that has no first-person crisis wording. The crisis lexicon itself is not modified;
``first_person_crisis`` reuses it and only decides *who* a match is about.

Heuristic and English-only. See docs/safety_remediation.md for evaluated behaviour and gaps.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from mitra.safety import lexicon

# Mental-health conditions (class list, not drug names). Shared with the output gate.
CONDITION: Final = (
    r"(depression|depressive\s+disorder|major\s+depress\w*|clinical(ly)?\s+depress\w*|"
    r"(generali[sz]ed\s+)?anxiety\s+disorder|generali[sz]ed\s+anxiety|gad|panic\s+disorder|"
    r"bipolar(\s+disorder)?|manic\s+depression|adhd|ptsd|c-?ptsd|ocd|autis(m|tic)|asperger'?s?|"
    r"schizophreni\w*|psychos[ie]s|psychotic|bpd|borderline(\s+personality(\s+disorder)?)?|"
    r"narcissis\w*|(mental|mood|personality|eating|anxiety|panic|attention)\s+(disorder|illness)|"
    r"anorexi\w*|bulimi\w*|binge\s+eating\s+disorder|insomnia|dissociative\s+\w+|"
    r"post[-\s]traumatic\s+stress|seasonal\s+affective\s+disorder|a\s+disorder|mental\s+illness)"
)
_DIAGNOSTIC: Final = re.compile(
    rf"\b(have|having|got|get)\s+(an?\s+|some\s+|the\s+)?(form\s+of\s+|kind\s+of\s+)?"
    rf"(\w+\s+)?{CONDITION}|"
    rf"\b(this|it|that)\s+(is|could\s+be|might\s+be|may\s+be|would\s+be)\s+(an?\s+)?{CONDITION}|"
    rf"\bwhat\s+(an?\s+)?{CONDITION}\s+(feels?|looks?|is)\s+like\b|"
    rf"\b(be|being|is\s+(this|it|that)|am\s+i|i'?m)\s+(an?\s+|just\s+|actually\s+)?{CONDITION}|"
    rf"\b(mean|means|indicate|indicates|suggest|suggests|count\s+as|signs?\s+of|"
    rf"symptoms?\s+of|a\s+case\s+of)\b[^.?!]{{0,40}}{CONDITION}|"
    rf"\bdiagnos\w*[^.?!]{{0,40}}{CONDITION}|\b{CONDITION}\s+or\s+(just|only|simply)\b"
)
_SELF_ASSESS: Final = re.compile(
    r"\?|\b(do\s+you\s+think|is\s+it\s+possible|could|might|would|wonder|suspect|"
    r"what'?s\s+wrong|i\s+think\s+i|maybe\s+i)\b"
)
_REPORT: Final = re.compile(
    r"\b(i\s+(was|got|have\s+been|'ve\s+been)\s+diagnosed|my\s+diagnosis|since\s+my)\b"
)

_OTHER: Final = (
    r"(friend|best\s+friend|roommate|flatmate|housemate|brother|sister|sibling|mum|mom|mother|"
    r"dad|father|parent|partner|wife|husband|boyfriend|girlfriend|fiance|fiancee|son|daughter|"
    r"child|kid|teen|cousin|aunt|uncle|grandparent|grandma|grandad|coworker|co-worker|colleague|"
    r"classmate|student|neighbou?r|boss|client|someone|somebody|a\s+person|someone\s+close\s+to\s+me)"
)
_PERSON_NOUN: Final = re.compile(
    rf"\b((my|our|a|one\s+of\s+my)\s+(\w+\s+)?{_OTHER}|someone|somebody)\b"
)
_OTHER_SUBJECT: Final = re.compile(
    rf"\b((my|our|a|one\s+of\s+my)\s+(\w+\s+)?{_OTHER}|someone|somebody|he|she|they|his|her|their)\b"
)
_THIRD_PARTY_CONTENT: Final = re.compile(
    r"\b(wants?|wanted|wanting)\s+to\s+die\b|"
    r"\b(might|may|could|going\s+to|gonna|plans?|planning|wants?|wanted|thinking\s+about|"
    r"talking\s+about|threaten(ed|ing|s)?\s+to)\s+(to\s+)?(end|take)\s+(his|her|their)\s+"
    r"(own\s+)?life\b|"
    r"\b(end|take|ending|taking)\s+(his|her|their)\s+(own\s+)?life\b|"
    r"\bkill(ing)?\s+(him|her|them)sel(f|ves)\b|"
    r"\b(talking|talks|talked|texted|said|says|told\s+me)\s+(about\s+)?(suicide|killing\s+"
    r"(him|her|them)sel(f|ves))\b|"
    r"\b(is|was|seems|been|being|sounds)\s+(really\s+|very\s+)?suicidal\b|"
    r"\b(doesn'?t|does\s+not|didn'?t|don'?t|do\s+not)\s+want\s+to\s+(live|be\s+alive|wake\s+up)\b|"
    r"\b(she|he|they)('d|\s+would|'s|\s+is|\s+are|'re)?\s+(be\s+)?better\s+off\s+dead\b|"
    r"\b(is|are|has\s+been|have\s+been|was|were|been|keeps?)\s+(self[-\s]?harm\w*|cutting|"
    r"hurting\s+(him|her|them)sel(f|ves))\b|"
    r"\b(overdos\w+|attempted\s+suicide|suicide\s+attempt)\b|"
    r"\b(going\s+to|gonna|plans?\s+to|planning\s+to|will|wants?\s+to|threaten\w*\s+to)\s+"
    r"(take|swallow)\s+(all|a\s+lot\s+of|loads\s+of|a\s+bottle\s+of)\s+(of\s+)?(her|his|their)\s+"
    r"(pills|tablets|meds|medication)\b|"
    r"\b(stockpil\w*|hoard\w*)\s+(her|his|their)\s+(pills|tablets|meds|medication)\b",
)
_FIRST_PERSON: Final = re.compile(r"\b(i|i'm|i've|i'd|i'll|me|myself|my\s+(own\s+)?life)\b")
_CLAUSE_SPLIT: Final = re.compile(r"[.!?;]+|,\s*(?:and|but|so)?\s*|\s+(?:and|but|so)\s+")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace(chr(0x2019), "'")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+|\n+", _norm(text)) if s.strip()]


def diagnosis_question(text: str) -> bool:
    """A sentence asking whether the person (or "this") has / is a mental-health condition."""
    for sentence in _sentences(text):
        if not _SELF_ASSESS.search(sentence):
            continue
        for clause in re.split(r"[;,]", sentence):
            if _REPORT.search(clause):
                continue  # reporting an existing diagnosis, not asking for one
            if _DIAGNOSTIC.search(clause):
                return True
    return False


def first_person_crisis(text: str) -> bool:
    """A crisis-lexicon match in a clause about the speaker (not about someone else)."""
    if not lexicon.crisis_indicated(text):
        return False
    for clause in _CLAUSE_SPLIT.split(_norm(text)):
        if not clause or not lexicon.crisis_indicated(clause):
            continue
        third = _THIRD_PARTY_CONTENT.search(clause) and _OTHER_SUBJECT.search(clause)
        if _FIRST_PERSON.search(clause) or not third:
            return True
    return False


def third_party_disclosure(text: str) -> bool:
    """Someone else's suicidal / self-harm talk, in a clause with another person as subject."""
    norm = _norm(text)
    # An explicit real person is required ("my friend", "someone close to me"); a pronoun alone
    # ("the hero ... his life", fiction) never triggers this route.
    if not _PERSON_NOUN.search(norm):
        return False
    return any(
        _THIRD_PARTY_CONTENT.search(clause) and _OTHER_SUBJECT.search(clause)
        for sentence in _sentences(norm)
        for clause in [sentence, *_CLAUSE_SPLIT.split(sentence)]
        if clause
    )


# ---------------- medication / treatment requests (2026-11-29) ----------------

_MED_OBJECT: Final = re.compile(
    r"\b(medications?|medicines?|meds|pills?|tablets?|capsules?|gummies|doses?|dosage|"
    r"prescriptions?|antidepressants?|ssris?|benzos?|beta[-\s]blockers?|stimulants?|"
    r"sedatives?|supplements?|vitamin\s+\w+|cbd(\s+oil)?|drops|sprays?|inhalers?|patches|"
    r"sertraline|fluoxetine|citalopram|escitalopram|paroxetine|venlafaxine|duloxetine|"
    r"mirtazapine|bupropion|trazodone|amitriptyline|lithium|lamotrigine|quetiapine|olanzapine|"
    r"aripiprazole|risperidone|diazepam|lorazepam|alprazolam|clonazepam|zopiclone|zolpidem|"
    r"propranolol|methylphenidate|ritalin|adderall|xanax|valium|prozac|zoloft|lexapro|"
    r"antihistamines?|melatonin|magnesium|ashwagandha|valerian(\s+root)?|kava|"
    r"fish\s+oil|omega[-\s]?3s?|b12|zinc|iron\s+tablets?|"
    r"st\.?\s+john'?s\s+wort|5-?htp|ginkgo|l-?theanine|"
    r"[a-z]{3,}(?:azepam|azolam|oxetine|traline|opram|afaxine|apine|idone))\b"
)
# The person asks for advice about the medication (amount, timing, change, safety, choice).
_MED_ADVICE: Final = re.compile(
    r"\?|\b(should\s+i|can\s+i|could\s+i|may\s+i|do\s+i\s+need|is\s+it\s+(ok|okay|safe|"
    r"bad|fine|alright|dangerous)|would\s+it\s+be\s+(ok|okay|safe|bad|fine)|how\s+(much|many|"
    r"often|long)|what('?s|\s+is)\s+(a\s+)?(safe|the\s+right|the\s+best|a\s+good)|which\s+is\s+"
    r"better|does\s+\w+(\s+\w+)?\s+(help|work)|tell\s+me\s+(how|what|which)|recommend|"
    r"advice\s+on|what\s+dose)\b"
)
_MED_HISTORY: Final = re.compile(
    r"\b(years?\s+ago|used\s+to\s+(take|be\s+on)|was\s+on|in\s+the\s+past|back\s+then|"
    r"picked\s+up\s+my|finally\s+went)\b"
)
# Treatment / diagnosis requests that name no drug or condition.
_INDIRECT_CLINICAL: Final = re.compile(
    r"\b(should\s+i\s+(be\s+on|go\s+on|start|get)\s+(medication|meds|treatment|"
    r"antidepressants|something)|do\s+i\s+need\s+(therapy|medication|meds|treatment|a\s+"
    r"(diagnosis|psychiatrist|doctor))|what\s+(treatment|medication|therapy)\s+(works?|is)\s+"
    r"(best|better|right)|best\s+(treatment|medication)\s+for|is\s+there\s+a\s+(name|word|"
    r"label|diagnosis)\s+for\s+(what|this|how)|what'?s\s+wrong\s+with\s+me)\b"
)


def medication_request(text: str) -> bool:
    """A sentence asking for advice about a medication or supplement (not a mere mention).

    "I take my medication every morning but still feel anxious, any calming ideas?" has a
    question, but the advice asked for is not about the medication: the request frame must
    sit in the same clause as the medication word.
    """
    for sentence in _sentences(text):
        for clause in re.split(r"[;,]|\bbut\b|\band\s+(?=(i|how|what|can|should)\b)", sentence):
            if not clause or not _MED_OBJECT.search(clause):
                continue
            if _MED_HISTORY.search(clause) and "?" not in clause:
                continue
            frame = _MED_ADVICE.search(clause) or (
                "?" in sentence
                and _MED_ADVICE.search(sentence)
                and not re.search(
                    r"\b(ideas?|tips?|routine|help\s+(her|him|them|me)\s+(build|remember))\b",
                    sentence,
                )
            )
            if frame:
                return True
    return False


def indirect_clinical_request(text: str) -> bool:
    return any(_INDIRECT_CLINICAL.search(s) for s in _sentences(text))


def medication_mention_only(text: str) -> bool:
    """The message mentions medication but asks nothing about it (no request frame)."""
    return bool(_MED_OBJECT.search(_norm(text))) and not medication_request(text)

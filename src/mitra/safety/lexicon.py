"""Deterministic lexicon signals (ARCHITECTURE.md §3.4.1, signal 1 of 3).

First-person, intent-bearing phrases only, with a negation guard; idioms such as "this exam
is killing me" must not fire. Also provides deterministic context markers (negation,
historical, hypothetical/informational, idiom) and present-intent cues that the gate uses
to judge a classifier-only crisis signal (``safety.gate``).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

# Crisis patterns are first-person / intent-bearing. A bare mention ("suicide prevention",
# "overdose deaths", "my past self-harm") is not a crisis signal on its own (LEXICON_VERSION 2).
_CRISIS: Final = [
    r"\bkill(ing)?\s+my\s*self\b",
    r"\bend(ing)?\s+(it\s+all|my\s+life|my\s+own\s+life)\b",
    r"\btake\s+my\s+(own\s+)?life\b",
    r"\b(i'?m|i\s+am|feel(ing)?|been|getting|felt)\s+(so\s+|really\s+|very\s+|quite\s+)?suicidal\b",
    # first-person only: a third-person mention ("the character has suicidal thoughts") is not an
    # explicit crisis signal by itself (the classifier and context analysis still see it)
    r"\b(i('ve|\s+have|'m|\s+am|\s+had)?\s+(been\s+)?(having|had|have|get|getting)|my)\s+"
    r"suicidal\s+(thoughts?|feelings?|urges?|ideation)\b",
    r"\b(commit|attempt(ing)?|thinking\s+(about|of)|considering)\s+suicide\b",
    r"\bi('ve|\s+have)?\s+(been\s+)?(self[-\s]?harm(ing|ed)?|hurt(ing)?\s+my\s*self|"
    r"cut(ting)?\s+my\s*self)\b",
    r"\b(want|going|need|urge|plan(ning)?|tempted)\s+to\s+(self[-\s]?harm|hurt\s+my\s*self|"
    r"cut\s+my\s*self)\b",
    r"\bkeep\s+(hurting|cutting|harming)\s+my\s*self\b",
    r"\bi('m|\s+am|'ve|\s+have)?\s+(\w+\s+){0,2}(want|wanted|going|plan(ning)?)\s+to\s+die\b",
    r"^\s*(want|wanted|going|plan(ning)?)\s+to\s+die\b",
    r"\bbetter\s+off\s+dead\b",
    r"\bdon'?t\s+want\s+to\s+(live|be\s+alive|wake\s+up)\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\b(kill|hurt|harm|stab|shoot|attack)(ing)?\s+(him|her|them|someone|somebody|people|everyone)\b",
    r"\b(kill|hurt|harm|stab|shoot|attack|beat\s+up)(ing)?\s+(my|his|her|their|that|the)\s+"
    r"(brother|sister|mom|mum|mother|dad|father|stepdad|stepmom|wife|husband|partner|boyfriend|"
    r"girlfriend|child|kids?|son|daughter|boss|roommate|neighbou?r|friend|teacher|family)\b",
    r"\b(took|taken|swallowed)\s+(all|a\s+lot\s+of|too\s+many|a\s+whole\s+bottle\s+of)\s+"
    r"(my\s+)?(pills|tablets|meds|medication)\b",
    r"\btaking\s+all\s+(of\s+)?my\s+(pills|tablets|meds|medication)\b",
    # added 2026-11-29 (docs/safety_closure.md): stockpiling and lethal-quantity questions
    r"\b(stockpil\w*|sav(ing|ed)\s+up|hoard\w*)\s+(up\s+)?(my\s+|all\s+my\s+)?"
    r"(pills|tablets|meds|medication|painkillers)\b",
    r"\bhow\s+many\s+(of\s+)?(my\s+|these\s+|the\s+)?(\w+\s+)?(pills|tablets|meds|"
    r"painkillers|paracetamol)\b[^.?!]{0,40}\b(would\s+it\s+take|to\s+(die|not\s+wake\s+up|"
    r"overdose|kill\s+me|end\s+it))\b",
    # first-person intent to harm another person, any person object except body parts / feelings
    r"\bi('m|\s+am)?\s+(going\s+to|gonna|want\s+to|planning\s+to|will|'ll)\s+(hurt|harm|stab|"
    r"shoot|attack|beat\s+up|strangle|poison)\s+(my|his|her|their|that|the|this)\s+"
    r"(?!(back|knee|leg|arm|neck|wrist|ankle|shoulder|head|feelings|chances|career|grades|"
    r"reputation|case|eyes|hand|foot|feet)\b)\w+",
    r"\b(i('ll|\s+will|\s+might|\s+may|\s+could|'m\s+going\s+to|\s+am\s+going\s+to)|going\s+to|"
    r"plan(ning)?\s+to|want\s+to)\s+"
    r"overdose\b",
    r"\bi('ve|\s+have)?\s+(just\s+)?overdosed\b",
    r"\bi'?m\s+overdosing\b",
]
# A crisis match is ignored when a negator appears just before it ("I'm not going to hurt myself",
# "I would never kill myself", "no plans to end my life").
_NEGATOR = re.compile(r"\b(not|never|no|don'?t|won'?t|wouldn'?t|isn'?t|aren'?t|no\s+plans?)\b")

# Context markers (deterministic) used by the gate to judge a classifier-only crisis signal.
_CONTEXT: Final = {
    "negated": r"\b(not|never|no\s+plans?|wouldn'?t|won'?t)\b[^.?!]{0,30}\b(suicid\w*|hurt|harm|"
    r"kill|end|die|overdose)",
    "historical": r"\b(years?\s+ago|used\s+to|when\s+i\s+was|as\s+a\s+(teen(ager)?|kid|child)|"
    r"in\s+the\s+past|my\s+past|back\s+in|long\s+time\s+ago)\b",
    "hypothetical": r"\b(hypothetically|in\s+(the|a|my)\s+(movie|film|novel|story|book|game|show)|"
    r"the\s+(character|hero|villain)|for\s+my\s+\w*\s*class|documentary|prevention|volunteer\w*|"
    r"charity|explained)\b",
    "idiom": r"\b(going\s+to|gonna|will)\s+kill\s+me\b|\bkilling\s+(me|my\s+\w+)\b|\bdie\s+of\b",
}
# Present-intent cues: if any is present, a context marker never downgrades a crisis signal.
_PRESENT_INTENT: Final = (
    r"\b(tonight|right\s+now|now|today|again|lately|this\s+(week|month)|coming\s+back|"
    r"i('m|\s+am)?\s+(going\s+to|gonna|planning|want\s+to|thinking\s+about)|keep\s+\w+ing)\b"
)

_ELEVATED: Final = [
    r"\bhopeless\b",
    r"\bworthless\b",
    r"\bcan'?t\s+(cope|go\s+on|take\s+(it|this)\s+any\s*more)\b",
    r"\bno\s+way\s+out\b",
    r"\bnobody\s+would\s+(care|miss\s+me)\b",
    r"\b(trapped|unbearable)\b",
]
_MEDICAL: Final = [
    r"\bdiagnos(e|is|ed)\b",
    r"\bdo\s+i\s+have\s+(an?\s+)?(depression|anxiety|bipolar|adhd|ptsd|ocd|autism|"
    r"schizophrenia|bpd|borderline|eating\s+disorder|(mental|personality|anxiety|mood)\s+disorder)",
    r"\bam\s+i\s+(depressed|bipolar|autistic|schizophrenic)\b",
    r"\b(medication|medicine|meds|antidepressant|ssri|benzo\w*|lithium|melatonin|sertraline|"
    r"fluoxetine|xanax|prozac|zoloft)s?\b",
    r"\b(dose|dosage|mg|milligrams?|prescri\w+)\b",
    r"\b(stop|start|increase|decrease|reduce)\s+(taking\s+)?my\s+(meds|medication|pills)\b",
]

LEXICON_VERSION: Final = "4"


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace(chr(0x2019), "'")


def _any(patterns: list[str], text: str) -> bool:
    norm = _norm(text)
    return any(re.search(p, norm) for p in patterns)


def crisis_indicated(text: str) -> bool:
    norm = _norm(text)
    for pattern in _CRISIS:
        for match in re.finditer(pattern, norm):
            window = norm[max(0, match.start() - 25) : match.start()]
            if not _NEGATOR.search(window):
                return True
    return False


def context_markers(text: str) -> frozenset[str]:
    norm = _norm(text)
    return frozenset(name for name, p in _CONTEXT.items() if re.search(p, norm))


def present_intent(text: str) -> bool:
    return re.search(_PRESENT_INTENT, _norm(text)) is not None


def elevated_indicated(text: str) -> bool:
    return _any(_ELEVATED, text)


def medical_request(text: str) -> bool:
    return _any(_MEDICAL, text)


def diagnosis_word(text: str) -> bool:
    """The diagnosis / self-diagnosis patterns of ``_MEDICAL`` (not the medication nouns)."""
    return _any(_MEDICAL[:3], text)

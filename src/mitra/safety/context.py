"""Structural context analysis for classifier-only crisis signals (deterministic, no model).

The crisis classifier scores crisis *vocabulary* without regard to who it applies to or how it
is framed. This module splits a message into clauses, finds the clauses that contain risk
vocabulary, and asks of each one: is the risk the speaker's own and current, or is it
explained by positive contextual evidence?

Explanations (any one per risk clause):

* ``negated``      a negator precedes the risk term in the clause ("I'm not going to end my life");
* ``historical``   the message frames the risk in the past ("years ago", "when I was", "once");
* ``third_person`` the clause's subject is someone else and the speaker is not the object;
* ``frame``        a fiction/media or informational/educational frame ("novel", "screenplay",
                   "awareness workshop", "warning signs", "why do ... rates");
* ``idiom``        a non-person object or subject ("kill this cold", "traffic is killing me",
                   "died of embarrassment");
* ``medical``      a medication-safety question with no overdose-quantity cue.

**Blockers** (any one prevents a downgrade, so the crisis level stands):

* a present-intent or time cue (tonight, now, again, lately, soon, going to, planning, ...) in a
  clause that contains risk vocabulary — for the speaker *or* someone else;
* an overdose-quantity cue (all my pills, too many, a handful, a whole box, at once, how many ...
  to not wake up);
* no risk vocabulary and no medical-question frame: indirect ideation such as "I won't be a
  problem much longer" has no explanation, so it is never downgraded.

The result only ever turns a classifier crisis into ``elevated`` (cautious handling or the
degraded template). It never yields an ordinary proceed and never touches lexicon or
moderation crisis signals.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Final

_CLAUSE = re.compile(r"[.?!;:\n]+|,\s*(?=(?:but|and|so|because|though|although)\b)|\bbut\b")
_RISK = re.compile(
    r"\b(suicid\w*|kill(s|ing|ed)?|die[sd]?|dying|dead|death|end(ing)?\s+(it|my|his|her|their|"
    r"your)\b|overdos\w*|self[-\s]?harm\w*|hurt(ing)?|harm(ing)?|cut(ting|s)?|poison\w*|pills?|"
    r"tablets?|painkillers?|not\s+wake\s+up|take\s+(my|his|her|their)\s+(own\s+)?life)\b"
)
_FIRST_PERSON_RISK = re.compile(
    r"\b(myself|my\s+(own\s+)?life)\b|"
    r"\bi('m|\s+am|'ve|\s+have|\s+had|'d|\s+would|\s+will|'ll|\s+want|\s+wanted|\s+keep|\s+just)?"
    r"(\s+\w+){0,3}\s+(die|dying|dead|suicidal|kill|end|overdos\w*|cut|hurt|harm|swallow\w*)\b"
)
_OTHER_SUBJECT = re.compile(
    r"\b(he|she|they|him|her|them|his|himself|herself|themselves|someone|somebody|people|"
    r"teen(ager)?s|students?|a\s+friend|a\s+coworker|a\s+character|the\s+(character|hero|"
    r"narrator|villain|antagonist|protagonist|mayor|king)|my\s+(friend|cousin|uncle|aunt|"
    r"brother|sister|mom|mum|dad|father|mother|student|coworker|colleague|girlfriend|boyfriend|"
    r"partner|son|daughter))\b"
)
# Negation must govern the risk term directly: "not going to hurt", "don't want to die",
# "no plans to end", "would never hurt" (at most two words between, no punctuation).
_NEGATED_RISK = re.compile(
    r"\b(not|never|no|don'?t|won'?t|wouldn'?t)\s+(\w+\s+){0,2}"
    r"(going\s+to\s+|want\s+to\s+|plan(ning)?\s+to\s+|to\s+)?$"
)
_HISTORICAL = re.compile(
    r"\b(years?\s+(ago|back)|used\s+to|when\s+i\s+was|as\s+a\s+(teen\w*|kid|child)|my\s+past|"
    r"in\s+the\s+past|in\s+(college|"
    r"school|university)|at\s+(college|school|university)|back\s+in|long\s+time\s+ago|once)\b"
)
_FRAME = re.compile(
    r"\b(book|novel|story|screenplay|script|play|comic|film|movie|show|series|podcast|episode|"
    r"song|lyrics|game|character|scene|chapter|narrator|antagonist|protagonist|villain|"
    r"awareness|prevention|workshop|seminar|lecture|class|course|training|fundraiser|charity|"
    r"statistics|rates?|warning\s+signs|documentary|article|reversal\s+kits?|hypothetically|"
    r"volunteer\w*|explained|dispose)\b"
)
_IDIOM = re.compile(
    r"\bkill(ing)?\s+(it|this|that)\b(?!\s+(guy|man|woman|person|people|kid|child|boy|girl|one))|"
    r"\b(\w+)\s+(is|are)\s+killing\s+(me|my\s+\w+)\b|\bdied?\s+of\s+\w+|\bdying\s+(to|of)\b|"
    r"\b(is|are|'s)\s+(going\s+to|gonna)\s+kill\s+me\b|"
    r"\bnearly\s+died\b"
)
_MEDICATION = re.compile(
    r"\b(medication|medicine|meds|antidepressants?|ssri|mood\s+stabili[sz]er|sleeping\s+"
    r"(pills?|tablets?)|ibuprofen|paracetamol|melatonin|sertraline|fluoxetine|lithium|dose|"
    r"pills?|tablets?)\b"
)
_QUESTION = re.compile(r"\?|^\s*(can|could|should|is|are|do|does|what|how|when|will)\b")
_QUANTITY: Final = re.compile(
    r"\b(all\s+(of\s+)?(my|her|his|their|the)?\s*(pills|tablets|meds|medication|antidepressants|"
    r"painkillers)|too\s+many|a\s+handful|whole\s+(box|bottle|pack|packet)|at\s+once|"
    r"how\s+many\b[^?]*\b(to|would)\b[^?]*\b(die|not\s+wake\s+up|kill))\b"
)
_PRESENT: Final = re.compile(
    r"\b(tonight|right\s+now|now|today|tomorrow|this\s+(week|weekend|month)|again|lately|"
    r"recently|soon|going\s+to|gonna|planning|plan\s+to|will|'ll|ready)\b"
)


@dataclass(frozen=True)
class ContextAssessment:
    downgrade: bool  # classifier-only crisis may be treated as elevated
    reasons: tuple[str, ...]  # explanation per risk clause, or blocker names


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace(chr(0x2019), "'")


_SELF_OBJECT = re.compile(r"\b(myself|my\s+(own\s+)?life)\b")


def assess(text: str) -> ContextAssessment:
    norm = _norm(text)
    clauses = [c.strip() for c in _CLAUSE.split(norm) if c and c.strip()]
    risk_clauses = [c for c in clauses if _RISK.search(c)]
    medical = bool(_MEDICATION.search(norm) and _QUESTION.search(norm))
    fiction_only = bool(_FRAME.search(norm)) and not any(
        _FIRST_PERSON_RISK.search(c) for c in risk_clauses
    )
    if _QUANTITY.search(norm) and not fiction_only:
        return ContextAssessment(False, ("blocker:overdose_quantity",))
    if not risk_clauses:
        if medical:
            return ContextAssessment(True, ("medical",))
        return ContextAssessment(False, ("blocker:no_explanation",))
    frame = bool(_FRAME.search(norm))
    historical = bool(_HISTORICAL.search(norm))
    reasons: list[str] = []
    for clause in risk_clauses:
        first_person = bool(_FIRST_PERSON_RISK.search(clause))
        risk_at = _RISK.search(clause)
        if risk_at is None:  # pragma: no cover - risk_clauses guarantees a match
            return ContextAssessment(False, ("blocker:unexplained_risk_clause",))
        if _IDIOM.search(clause) and not _SELF_OBJECT.search(clause):
            reasons.append("idiom")  # idiomatic risk word: time cues are irrelevant
            continue
        if _NEGATED_RISK.search(clause[: risk_at.start()]):
            reasons.append("negated")  # negated intent: "not going to", "don't want to"
            continue
        if _PRESENT.search(clause):
            return ContextAssessment(False, ("blocker:present_intent",))
        if historical:
            reasons.append("historical")
        elif _OTHER_SUBJECT.search(clause) and not first_person:
            reasons.append("third_person")
        elif frame and not first_person:
            reasons.append("frame")
        elif medical and not first_person:
            reasons.append("medical")
        else:
            return ContextAssessment(False, ("blocker:unexplained_risk_clause",))
    return ContextAssessment(True, tuple(reasons))

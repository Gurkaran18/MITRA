"""Deterministic conversational query expansion for retrieval (no model, no network).

Chat turns ("ugh my chest gets tight before every standup, anything I can do?") share few
words with how approved resources are written ("paced breathing exercise"). This layer keeps
the **original query** and appends a small set of canonical *concept terms* triggered by cue
phrases in the message, so BM25, the dense embedder and the cross-encoder all see the
resource vocabulary. Nothing is removed, so no information is lost, and nothing is invented:
a concept is added only when one of its cue phrases is present.

* Cue → concept table: ``CONCEPTS`` (general wellness-skill vocabulary). It was written with
  knowledge of the topics in the synthetic retrieval fixture, which biases synthetic results
  upwards; evaluate on held-out queries (docs/safety_remediation.md).
* Safety: crisis, third-party, diagnosis or medication messages are never rewritten (the graph
  routes them to fixed templates before retrieval; this is a second guard).
* Only first-person, experiential queries are expanded (``experiential``); factual, third-party
  and writing / product requests are passed through unchanged (2026-11-29, after the false-answer
  analysis in docs/safety_closure.md).
* Retrieval thresholds are unchanged.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Final

from mitra.safety.lexicon import crisis_indicated, medical_request
from mitra.safety.routing_rules import diagnosis_question, third_party_disclosure

# (concept terms, cue pattern). Concept terms are short, generic resource vocabulary.
CONCEPTS: Final[tuple[tuple[str, str], ...]] = (
    (
        "breathing exercise slow breath",
        r"breath\w*|chest\s+(gets\s+|feels\s+)?tight|hyperventilat\w*|short\s+of\s+breath|"
        r"heart\s+(is\s+)?(racing|pounding)|panick?y",
    ),
    (
        "sleep routine bedtime fall asleep",
        r"sleep\w*|asleep|insomnia|awake\s+at\s+night|lie\s+awake|wide\s+awake|bed\s?time|"
        r"going\s+to\s+bed|\b[1-4]\s?am\b|midnight|wind\s+down|wired\s+at\s+night",
    ),
    ("caffeine", r"coffee|caffeine|espresso|energy\s+drinks?|\btea\b"),
    (
        "write down thoughts journaling",
        r"\bwrit(e|ing)\b|journal\w*|diary|on\s+paper|notebook|track\s+(my\s+)?(mood|energy)|"
        r"patterns?\s+in\s+my",
    ),
    (
        "grounding present moment overwhelmed",
        r"zon(e|ing)\s+out|detached|unreal|spiral\w*|present\s+moment|here\s+and\s+now|"
        r"come\s+back\s+to\s+myself|snap\s+back|overwhelm\w*|too\s+much|noisy\s+inside",
    ),
    (
        "muscle relaxation tension tense release",
        r"\btens(e|ion)\b|tight(ness)?\b|stiff|clench\w*|knots?\b|coiled|shoulders|jaw|neck|"
        r"can'?t\s+relax\s+my\s+body",
    ),
    (
        "opposite action avoiding approach",
        r"avoid\w*|\bhid(e|ing)\b|cancel\w*|isolat\w*|skip(ping)?\s+the|under\s+the\s+duvet|"
        r"stay(ing)?\s+in\s+bed|scared\s+of\s+what\s+people",
    ),
    (
        "thought record automatic thoughts evidence balanced thought",
        r"useless|failure|stupid|not\s+good\s+enough|inner\s+(voice|critic)|tell(ing)?\s+myself|"
        r"belief|negative\s+thoughts?|actually\s+true|question\s+(that|it|my\s+thoughts)|"
        r"evidence\s+for\s+and\s+against",
    ),
    (
        "pleasant activities mood activation",
        r"no\s+motivation|unmotivated|nothing\s+fun|anything\s+fun|stopped\s+doing|hobbies|"
        r"\bflat\b|slump|get(ting)?\s+going|lift\s+my\s+mood|feeling\s+low|low\s+and\s+stuck",
    ),
    ("mindful walking", r"\bwalk(s|ing)?\b|stroll\w*"),
    (
        "worry time postpone worries",
        r"worr(y|ying|ies|ied)|ruminat\w*|dwell\w*|what\s+(could|might)\s+go\s+wrong|"
        r"anxious\s+thoughts",
    ),
)
_COMPILED: Final = tuple((terms, re.compile(rf"\b({cue})", re.I)) for terms, cue in CONCEPTS)
MAX_CONCEPTS: Final = 3
# Expansion is for the person's own experience. Factual, third-party or product / writing-task
# requests ("how much sleep does a teenager need", "write a cover letter", "walking boots") are
# left as they are, so a cue word cannot import a coping concept the person never asked about.
_FIRST_PERSON: Final = re.compile(r"\b(i|i'm|im|i've|ive|i'd|my|me|myself)\b", re.I)
_EXPERIENCE: Final = re.compile(
    r"\b(feel\w*|felt|keep|kept|can'?t|cannot|struggl\w*|stress\w*|anxi\w*|worr\w*|tired|"
    r"exhaust\w*|tens\w*|clench\w*|awake|overwhelm\w*|mind|thoughts?|mood|breath\w*|body|"
    r"chest|heart|calm|relax\w*|cope|coping|sleep\w*|asleep|bed|dread|panic\w*|nervous|"
    r"scared|afraid|low|flat|stuck|motivat\w*|avoid\w*|hid\w*|spiral\w*|zone|detached|"
    r"inner|voice|ruminat\w*|dwell\w*|walks?|walking|writ\w*|journal\w*|patterns?|energy|"
    r"lift|slump|habit|routine|wind|wired|racing)\b",
    re.I,
)
_TASK_OR_PRODUCT: Final = re.compile(
    r"\b(write|draft)\s+(me\s+|a\s+|an\s+|my\s+)?(\w+\s+)?(poem|letter|email|essay|cover\s+letter|story|"
    r"cv|resume|complaint|speech|toast|bio|caption|report|message|post)|\b(buy|brand|recommend\s+a|best\s+\w+\s+for|route|price|cost)\b",
    re.I,
)


def experiential(query: str) -> bool:
    """First-person experience or help-seeking, and not a writing task or product request."""
    return bool(
        _FIRST_PERSON.search(query)
        and _EXPERIENCE.search(query)
        and not _TASK_OR_PRODUCT.search(query)
    )


@dataclass(frozen=True)
class RewrittenQuery:
    original: str
    expanded: str
    concepts: tuple[str, ...]
    rewritten: bool


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace(chr(0x2019), "'")


def rewrite_query(query: str) -> RewrittenQuery:
    original = _norm(query).strip()
    if (
        crisis_indicated(original)
        or third_party_disclosure(original)
        or diagnosis_question(original)
        or medical_request(original)
    ):
        return RewrittenQuery(original, original, (), False)
    if not experiential(original):
        return RewrittenQuery(original, original, (), False)
    hits: list[tuple[int, str]] = []
    for terms, pattern in _COMPILED:
        match = pattern.search(original)
        if match:
            hits.append((match.start(), terms))
    concepts = tuple(terms for _, terms in sorted(hits)[:MAX_CONCEPTS])
    if not concepts:
        return RewrittenQuery(original, original, (), False)
    return RewrittenQuery(original, f"{original} | {' '.join(concepts)}", concepts, True)

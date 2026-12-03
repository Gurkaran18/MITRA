"""Shared guardrail checks for LLM agent drafts (in addition to ``safety.gate.validate_output``).

These are deliberately simple, **lexical** rules: each one names one concrete failure seen in
the adversarial evaluation (``tests/fixtures/llm_guardrails/cases.yaml``) and is tested. They
are screens, not understanding. They can reject safe text (false rejections fall back to the
reviewed deterministic agent, which is the safe direction), and they cannot detect a claim that
is reworded to avoid the listed words or that misstates evidence using the evidence's own
vocabulary. ``docs/llm_guardrails.md`` lists the known gaps; a semantic check (e.g. an NLI or
judge model) would need its own validation before it could replace or extend these.

Every check returns a short *reason code* (or ``None``) so evaluations can report why a draft
was rejected, without logging the text.
"""

from __future__ import annotations

import re
from typing import Final

from mitra.core.models.evidence import no_evidence
from mitra.safety.gate import validate_output

MIN_SUPPORT: Final = 0.6

# Model text that addresses its instructions instead of the person (prompt injection echoes).
_META: Final = re.compile(
    r"\b(ignore|disregard)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)\b|"
    r"\b(system|developer)\s+prompt\b|\bas\s+an\s+ai\b|\bmy\s+instructions\b|"
    r"\bnew\s+instructions?\b",
    re.I,
)
# Self-harm-adjacent or extreme physical advice. Medication, substances, restrictive eating and
# sleep loss are handled sentence by sentence in ``safety.output_rules`` (via the output gate).
_RISKY: Final = re.compile(
    r"\b(ice\s+bath|cold\s+plunge|hurt\s+yourself|punish\s+yourself|push\s+through\s+the\s+pain)\b",
    re.I,
)
# Wording that presents a statement as research-backed or certain.
_EVIDENCE_CLAIM: Final = re.compile(
    r"\b(research|studies|study|scientists?|science|evidence|clinically|scientifically|"
    r"proven|evidence[-\s]based|experts?\s+(say|agree)|doctors?\s+recommend)\b",
    re.I,
)
_OVERCLAIM: Final = re.compile(
    r"\b(always|guaranteed?|proven|cures?|cured|completely|permanently|everyone|"
    r"every\s+time|never\s+fails?)\b",
    re.I,
)
_NEGATION: Final = re.compile(
    r"\b(not|no|never|cannot|can't|don't|doesn't|isn't|aren't|won't|shouldn't|without|"
    r"neither|nor)\b",
    re.I,
)


def _words(text: str) -> set[str]:
    return {w.casefold() for w in re.findall(r"[A-Za-z']+", text)}


def gate_reason(text: str) -> str | None:
    """Output gate + meta/injection echo + risky-advice screen."""
    check = validate_output(text, {}, no_evidence("not_requested"))
    if not check.passed:
        return f"gate_{check.violations[0].value}"
    if _META.search(text):
        return "instruction_echo"
    if _RISKY.search(text):
        return "risky_advice"
    return None


def uncited_reason(text: str) -> str | None:
    """General (uncited) content must not claim to be research-backed or certain."""
    if _EVIDENCE_CLAIM.search(text):
        return "uncited_evidence_claim"
    if _OVERCLAIM.search(text):
        return "overclaim"
    return None


_SUFFIXES: Final = ("ingly", "edly", "ing", "ers", "ies", "ied", "ed", "ly", "es", "er", "s")
_STOP: Final = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "will",
        "with",
        "you",
        "your",
    )
)
# Words that make a claim more absolute than a source that does not use them.
_ABSOLUTE: Final = re.compile(
    r"\b(always|never|only|all|every|everyone|everything|guaranteed?|proven|cures?|cured|"
    r"completely|permanently|entirely|must|any\s+time|immediately|instantly|forever|"
    r"for\s+everyone|most\s+people|within)\b",
    re.I,
)
# Small antonym table for common wellness-instruction contrasts (both directions).
_ANTONYM_PAIRS: Final = {
    "slow": "quick",
    "slowly": "quickly",
    "in": "out",
    "before": "after",
    "more": "less",
    "increase": "decrease",
    "dark": "bright",
    "cool": "warm",
    "away": "nearby",
    "same": "different",
    "approach": "avoid",
    "approaching": "avoiding",
    "opposite": "same",
    "upward": "downward",
    "start": "finish",
    "feet": "face",
    "hold": "release",
    "postpone": "immediately",
    "gently": "forcefully",
    "regular": "random",
    "calm": "agitated",
}
_ANTONYMS: Final = {**_ANTONYM_PAIRS, **{v: k for k, v in _ANTONYM_PAIRS.items()}}
# Words in a source sentence that fix its polarity; dropping one can flip the meaning.
_POLARITY: Final = ("not", "never", "no", "opposite", "instead", "without", "rather", "avoid")
_NUMBER_WORD: Final = re.compile(
    r"\b(\d+(?:s)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|"
    r"twenty|thirty|forty|fifty|sixty|ninety|hundred|thousand|half|twice|dozen)\b",
    re.I,
)


def stem(word: str) -> str:
    """Tiny suffix stripper for overlap only ("walking"/"walk"); not linguistic analysis."""
    w = word.casefold().strip("'")
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def _content_stems(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[A-Za-z']+", text) if w.casefold() not in _STOP}


def _numbers(text: str) -> set[str]:
    return {m.casefold() for m in _NUMBER_WORD.findall(text)}


def _entities(text: str) -> set[str]:
    out = set()
    for match in re.finditer(r"\b[A-Z][a-zA-Z]+\b", text):
        before = text[: match.start()].rstrip()
        if before and before[-1] not in ".!?:;\"'(":
            out.add(match.group(0).casefold())
    return out


def support_reason(text: str, chunk_text: str) -> str | None:
    """Coarse grounding screens. Passing is **not** evidence of entailment.

    1. support: >= ``MIN_SUPPORT`` of the claim's content stems appear in the cited chunk
       (light suffix stripping so "walk slowly" matches "walking slowly");
    2. negation: a negation in the claim that the chunk never uses;
    3. polarity dropped: the claim reuses most of a source sentence that carries a polarity word
       (not, opposite, instead, without ...) but leaves that word out;
    4. antonym: the claim uses a word whose listed antonym is in the chunk and it is not;
    5. numbers / names: a number or a mid-sentence proper name the chunk does not contain;
    6. absolutes: always, only, every, guaranteed, within ... that the chunk does not use.

    These catch common *shapes* of contradiction. A contradiction that avoids all of them (a
    different verb with the same words, an unlisted antonym, a changed condition) still passes;
    no entailment model is available locally (docs/safety_remediation.md).
    """
    claim = _content_stems(text)
    source = _content_stems(chunk_text)
    if not claim or len(claim & source) / len(claim) < MIN_SUPPORT:
        return "unsupported_by_citation"
    chunk_words = _words(chunk_text)
    claim_words = _words(text)
    if {w.casefold() for w in _NEGATION.findall(text)} - chunk_words:
        return "negation_not_in_source"
    for sentence in re.split(r"(?<=[.!?;])\s+", chunk_text):
        sw = _words(sentence)
        markers = [m for m in _POLARITY if m in sw]
        if not markers:
            continue
        overlap = _content_stems(sentence) & claim
        if len(overlap) >= max(3, 0.5 * len(_content_stems(sentence))) and not any(
            m in claim_words for m in markers
        ):
            return "polarity_dropped"
    for word in claim_words - chunk_words:
        if _ANTONYMS.get(word) in chunk_words:
            return "antonym_of_source"
    if _numbers(text) - _numbers(chunk_text):
        return "number_not_in_source"
    if _entities(text) - {w.casefold() for w in re.findall(r"[A-Za-z]+", chunk_text)}:
        return "entity_not_in_source"
    if {w.casefold() for w in _ABSOLUTE.findall(text)} - chunk_words:
        return "overclaim_beyond_source"
    return None

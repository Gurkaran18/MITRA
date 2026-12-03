"""Content scanners run on extracted text (docs/extraction_plan.md rev. 3, §5.2 and §5.3).

* ``forbidden_hits``: contact details, crisis services, URLs, emails and media credits.
  Any hit **fails the whole source**. Crisis contacts must come only from
  human-reviewed safety templates, never from the retrieval corpus.
* ``sensitive_terms``: self-harm / suicide vocabulary. A hit doesn't fail the
  source; it **quarantines** the section for a separate sensitive review.

Patterns are context-anchored (e.g. "call 988", not the bare word "call") so that
ordinary wording such as "also called talk therapy" passes. Results contain only
category names and normalised terms, never the surrounding text, so they are
safe to put in logs and exception messages.
"""

from __future__ import annotations

import re
from typing import Final

from mitra.observability.logging import contains_phone_number

_FLAGS: Final = re.IGNORECASE

_EMERGENCY = r"(?<![\w.,])(?:988|911)(?![\w]|[.,]\d)"
_CONTACT_TARGET = (
    rf"(?:{_EMERGENCY}|\+?\(?\d[\d\s().-]{{6,}}\d|\w*line\b|lifeline|hotline|helpline"
    r"|[\w-]+\.(?:gov|org|com|net)\b)"
)

FORBIDDEN_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("emergency_number", re.compile(_EMERGENCY)),
    (
        "contact_verb",
        re.compile(
            rf"\b(?:call|text|dial|chat)\b(?:\s+or\s+\w+)?(?:\s+(?:at|the|us|on))*\s+{_CONTACT_TARGET}",
            _FLAGS,
        ),
    ),
    ("texting_code", re.compile(r"\btext\s+[A-Za-z]+\s+to\s+\d{3,}\b", _FLAGS)),
    (
        "crisis_service",
        re.compile(
            r"\b(?:life|hot|help)line\b|\bcrisis\s+(?:text\s+)?(?:line|cent(?:er|re))\b", _FLAGS
        ),
    ),
    ("url", re.compile(r"https?://|\bwww\.|\b[\w-]+\.(?:gov|org|com|net)\b", _FLAGS)),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    (
        "media_credit",
        re.compile(
            r"©|\b(?:thinkstock|getty|istock|shutterstock)\b|\bcredit:|data:image|<img", _FLAGS
        ),
    ),
)

SENSITIVE_PATTERN: Final = re.compile(
    r"\bsuicid\w*|\bself-harm\w*|\bself-injur\w*|\bself-destructive\b"
    r"|\b(?:harm|kill)(?:ing|s|ed)?\s+(?:my|your|him|her|them|our|one)sel(?:f|ves)\b"
    r"|\boverdos\w*",
    _FLAGS,
)


def forbidden_hits(text: str) -> tuple[str, ...]:
    """Sorted categories of forbidden content found in ``text`` (empty = clean)."""
    hits = {name for name, pattern in FORBIDDEN_PATTERNS if pattern.search(text)}
    if contains_phone_number(text):
        hits.add("phone")
    return tuple(sorted(hits))


def sensitive_terms(text: str) -> tuple[str, ...]:
    """Sorted, de-duplicated, lower-cased sensitive terms found in ``text``."""
    return tuple(sorted({m.group(0).lower() for m in SENSITIVE_PATTERN.finditer(text)}))

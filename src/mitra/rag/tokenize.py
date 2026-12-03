"""Reproducible tokenisation shared by BM25, the hashing embedder and the baseline reranker."""

from __future__ import annotations

import re
import unicodedata
from typing import Final

_RSQUO: Final = chr(0x2019)  # right single quotation mark, folded to an apostrophe
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")

# Small, fixed English stopword list (versioned with the tokenizer; changing it changes scores).
STOPWORDS: Final = frozenset(
    {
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
        "did",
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
        "our",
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
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
TOKENIZER_VERSION: Final = "1"


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """NFC, casefold, word tokens (apostrophes kept inside words), optional stopword removal."""
    norm = unicodedata.normalize("NFC", text).casefold().replace(_RSQUO, "'")
    tokens = [t[:-2] if t.endswith("'s") else t for t in _TOKEN.findall(norm)]
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens

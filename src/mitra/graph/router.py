"""Deterministic intent detection and routing (no model, no loop).

Agents always run in the fixed order strategy -> therapy_support -> task, filtered by
the detected intents; at most three agents, each at most once. With no clear intent
the turn is supportive (strategy only). Elevated distress is ``gentle``: strategy only.
"""

from __future__ import annotations

import re
from typing import Final

from mitra.graph.state import AGENT_ORDER, AgentName, Intent, RoutePlan
from mitra.rag.query_rewrite import rewrite_query

_PATTERNS: Final[dict[Intent, str]] = {
    Intent.COPING: (
        r"\b(cope|coping|calm(\s+down)?|relax\w*|tips?|what\s+can\s+i\s+do|help\s+me\s+(feel|with|"
        r"deal|handle)|ground(ing)?|breath\w*|stress\w*|unwind|sleep)\b"
    ),
    Intent.EDUCATION: (
        r"\b(cbt|dbt|cognitive|dialectical|what\s+is|what's|what\s+are|explain|how\s+does|"
        r"how\s+do\s+(i|you)\s+(do|practi[sc]e|try|use|start)|how\s+to\s+(do|practi[sc]e)|"
        r"tell\s+me\s+(about|more)|what\s+does\s+\w+(\s+\w+)?\s+mean|"
        r"techniques?|skills?|thought\s+records?|opposite\s+action|mindfulness|meditation|"
        r"psychotherapy|therapy\s+works?)\b"
    ),
    Intent.TASK: (
        r"\b(goals?|plan(ning)?|steps?|break\s+(it|this|that)\s+down|to-?do|habits?|routine|"
        r"schedule|organi[sz]e|procrastinat\w*|deadline|get\s+started|start\s+(on|working))\b"
    ),
}
_AGENT_FOR: Final = {
    Intent.COPING: AgentName.STRATEGY,
    Intent.EDUCATION: AgentName.THERAPY_SUPPORT,
    Intent.TASK: AgentName.TASK,
}


def detect_intents(message: str) -> tuple[Intent, ...]:
    text = message.casefold().replace(chr(0x2019), "'")
    return tuple(i for i, p in _PATTERNS.items() if re.search(p, text))


_CLAUSE = re.compile(
    r"[.?!;\n]+|,\s*(?:and|but|so)\s+|\s+(?:and|but)\s+(?=(?:could|can|would|how|what|help|"
    r"please|is|should)\b)",
    re.IGNORECASE,
)


def retrieval_query(message: str, intents: tuple[Intent, ...]) -> str:
    """Focus retrieval on the clause(s) the retrieving agent answers.

    A multi-intent message ("I'm stressed. What is mindful walking, and could it be part of
    my routine?") dilutes the evidence check with words meant for other agents. Education
    clauses are used when present, otherwise coping clauses, otherwise the whole message.
    Thresholds are unchanged; only the query is narrowed.
    """
    clauses = [c.strip() for c in _CLAUSE.split(message) if c and c.strip()]
    for intent in (Intent.EDUCATION, Intent.COPING):
        if intent not in intents:
            continue
        picked = [c for c in clauses if re.search(_PATTERNS[intent], c.casefold())]
        if picked and len(picked) < len(clauses):
            return " ".join(picked)
    return message


def plan_route(message: str, *, gentle: bool) -> RoutePlan:
    intents = detect_intents(message)
    # conversational expansion keeps the original text and appends concept terms (rag.query_rewrite)
    query = rewrite_query(retrieval_query(message, intents)).expanded
    if gentle:
        return RoutePlan(
            intents=intents, agents=(AgentName.STRATEGY,), gentle=True, retrieval_query=query
        )
    wanted = {_AGENT_FOR[i] for i in intents} or {AgentName.STRATEGY}
    return RoutePlan(
        intents=intents,
        agents=tuple(a for a in AGENT_ORDER if a in wanted),
        retrieval_query=query,
    )

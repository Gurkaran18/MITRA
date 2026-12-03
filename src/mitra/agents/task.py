"""Task Agent: turn a goal the person named into small, manageable steps.

Uses the person's own wording for the goal only when it is short and contains no
contacts or links; otherwise refers to "the goal you mentioned". Steps are a fixed,
low-pressure scaffold (smallest first step, a time, a check-in).
"""

from __future__ import annotations

import re
from typing import Final

from mitra.graph.state import TaskSuggestion
from mitra.ingestion.scanners import forbidden_hits

_GOAL = re.compile(
    r"(?:my goal is to|i want to|i need to|i'd like to|i would like to|i have to|i'm trying to|"
    r"help me)\s+(?P<goal>[^.!?\n]{3,100})",
    re.IGNORECASE,
)
FOLLOW_UP: Final = "Would you like to check in on how this went next time?"


def extract_goal(message: str) -> str | None:
    match = _GOAL.search(message)
    if match is None:
        return None
    goal = " ".join(match.group("goal").split())
    goal = re.split(r",|;|:|\s+(?:and\s+)?(?:can\s+you|could\s+you|please)\b", goal)[0].strip()
    if len(goal) < 3:
        return None
    # Check everything after the trigger, not just the captured goal: a URL's dots end the
    # capture early ("email www" from "email www.example.org").
    if forbidden_hits(message[match.start() :]) or len(goal.split()) > 16:
        return None
    return goal


def plan(message: str) -> TaskSuggestion:
    goal = extract_goal(message)
    named = f'"{goal}"' if goal else "the goal you mentioned"
    return TaskSuggestion(
        title=f"A small plan for {named}"[:160],
        steps=(
            (
                f"Break {named} into two or three smaller pieces."
                if goal
                else "Name the one thing you'd most like to get done, in a single sentence."
            ),
            "Pick the smallest piece you could finish in about ten minutes.",
            "Choose a time today or tomorrow to do just that piece.",
            "Afterwards, notice how it went and choose the next small piece.",
        ),
        duration_minutes=10,
        follow_up=FOLLOW_UP,
    )

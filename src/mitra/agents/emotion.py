"""Emotion Agent: cautious, cue-based reading of the expressed emotional state.

Deterministic lexical cues (a fine-tuned classifier is future work, ARCHITECTURE §11).
It reflects what the person *might* be feeling, states its uncertainty and never
labels a condition. ``certainty`` is a coarse cue count, not a probability.
"""

from __future__ import annotations

import re
from typing import Final, Literal

from mitra.core.models.agents import EmotionLabel
from mitra.graph.state import EmotionAssessment

CUES: Final[dict[EmotionLabel, tuple[str, ...]]] = {
    EmotionLabel.ANXIOUS: (
        "anxious",
        "anxiety",
        "worried",
        "worry",
        "nervous",
        "panic",
        "on edge",
        "tense",
        "scared",
    ),
    EmotionLabel.SAD: (
        "sad",
        "feeling down",
        "feel down",
        "feeling low",
        "feel low",
        "hopeless",
        "crying",
        "cry",
        "unhappy",
        "miserable",
        "empty",
        "heartbroken",
    ),
    EmotionLabel.ANGRY: (
        "angry",
        "furious",
        "annoyed",
        "frustrated",
        "irritated",
        "mad at",
        "resent",
    ),
    EmotionLabel.OVERWHELMED: (
        "overwhelmed",
        "too much",
        "stressed",
        "stress",
        "burned out",
        "burnt out",
        "exhausted",
        "swamped",
    ),
    EmotionLabel.LONELY: ("lonely", "alone", "isolated", "no one to talk", "left out"),
    EmotionLabel.ASHAMED: ("ashamed", "embarrassed", "guilty", "humiliated", "my fault"),
    EmotionLabel.HOPEFUL: ("hopeful", "excited", "looking forward", "motivated", "better today"),
}


def _count(text: str, cue: str) -> int:
    return len(re.findall(rf"\b{re.escape(cue)}\b", text))


def assess(message: str) -> EmotionAssessment:
    text = message.casefold()
    scores = {label: sum(_count(text, c) for c in cues) for label, cues in CUES.items()}
    ranked = sorted((s, label) for label, s in scores.items() if s > 0)
    ranked.sort(key=lambda t: (-t[0], list(EmotionLabel).index(t[1])))
    labels = tuple(label for _, label in ranked[:3])
    cues = sum(s for s, _ in ranked)
    if not labels:
        return EmotionAssessment(
            labels=(EmotionLabel.NEUTRAL,),
            certainty="low",
            cue_count=0,
            summary=(
                "I'm not sure how you're feeling from this message. "
                "Would you like to say a bit more?"
            ),
        )
    names = [label.value for label in labels]
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    certainty: Literal["low", "moderate"] = "moderate" if ranked[0][0] >= 2 else "low"
    summary = (
        f"It sounds like you might be feeling {joined}. I could be reading this wrong, so tell me "
        "if that's not quite it."
    )
    return EmotionAssessment(labels=labels, certainty=certainty, cue_count=cues, summary=summary)

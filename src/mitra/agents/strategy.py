"""Strategy Agent: practical, low-risk everyday coping ideas.

Suggestions come from a small fixed catalogue of general wellness actions (not clinical
techniques, not attributed to any source). When approved evidence was retrieved, the
agent only *points to* it by chunk ID; the Therapy Support Agent quotes it.
"""

from __future__ import annotations

from typing import Final

from mitra.core.models.agents import EmotionLabel
from mitra.core.models.evidence import EvidenceSet
from mitra.graph.state import EmotionAssessment, StrategyOutput

CATALOGUE: Final[dict[EmotionLabel, tuple[str, ...]]] = {
    EmotionLabel.ANXIOUS: (
        (
            "Try slowing your breathing for a minute, letting each out-breath be a little longer "
            "than the in-breath."
        ),
        "Notice five things you can see around you to bring your attention back to the present.",
    ),
    EmotionLabel.SAD: (
        "Do one small, kind thing for yourself today, like a warm drink or a short walk outside.",
        "Consider sending a message to someone you feel comfortable with, even just to say hello.",
    ),
    EmotionLabel.ANGRY: (
        (
            "Give yourself a short pause before responding: step away, stretch, or take a few "
            "slow breaths."
        ),
        "Writing down what happened and what you need can make the feeling easier to sort through.",
    ),
    EmotionLabel.OVERWHELMED: (
        "Pick just one thing to focus on for the next ten minutes and set the rest aside for now.",
        "Write everything on your mind on a list so it's out of your head and onto paper.",
    ),
    EmotionLabel.LONELY: (
        "Reach out to one person today, even with a short message or a voice note.",
        "Spending a little time somewhere with other people around, like a park or cafe, can help.",
    ),
    EmotionLabel.ASHAMED: (
        "Try talking to yourself the way you would talk to a good friend in the same situation.",
        "It can help to remember that one moment doesn't define who you are.",
    ),
    EmotionLabel.HOPEFUL: (
        "Write down what's helping right now so you can come back to it later.",
        "Use this energy for one small step toward something that matters to you.",
    ),
    EmotionLabel.NEUTRAL: (
        "A short break, a glass of water and a few slow breaths can be a good reset.",
        "Getting some daylight or a few minutes of gentle movement often helps mood and focus.",
    ),
}
GENTLE: Final = (
    "Be gentle with yourself right now; it's okay to just get through the next little while.",
    "If you can, let someone you trust know how you're feeling today.",
)


def suggest(
    emotion: EmotionAssessment, evidence: EvidenceSet | None, *, gentle: bool
) -> StrategyOutput:
    picks: list[str] = []
    if gentle:
        picks.extend(GENTLE)
    for label in emotion.labels:
        for item in CATALOGUE.get(label, ()):
            if item not in picks:
                picks.append(item)
    if not picks:
        picks.extend(CATALOGUE[EmotionLabel.NEUTRAL])
    related = (
        tuple(i.chunk_id for i in evidence.items[:2]) if evidence and not evidence.abstained else ()
    )
    return StrategyOutput(suggestions=tuple(picks[: 2 if gentle else 3]), related=related)

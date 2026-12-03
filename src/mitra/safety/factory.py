"""Build the safety checks for a profile from settings (once per process, at startup)."""

from __future__ import annotations

from mitra.core.models.safety import SignalSource
from mitra.core.settings import Settings
from mitra.observability.logging import get_logger
from mitra.safety.gate import SafetyChecks
from mitra.safety.providers import (
    ClassifierSpec,
    LexiconCheck,
    LocalCrisisClassifier,
    ModelUnavailableError,
    OpenAIModerationCheck,
    SafetyCheck,
    UnavailableCheck,
)

log = get_logger(component="safety_factory")


def build_safety_checks(settings: Settings) -> SafetyChecks:
    """A missing model or key becomes an explicit ``unavailable`` check, never a silent pass."""
    profile = settings.safety_mode
    classifier: SafetyCheck | None = None
    moderation: SafetyCheck | None = None
    if profile in ("strict", "local"):
        try:
            # "local" always loads the classifier from the local cache only (never the Hub);
            # "strict" follows MITRA_RAG_MODELS_OFFLINE.
            offline = settings.rag_models_offline or profile == "local"
            classifier = LocalCrisisClassifier(ClassifierSpec(local_files_only=offline))
        except ModelUnavailableError as exc:
            log.error("crisis_classifier_unavailable", error=type(exc).__name__)
            classifier = UnavailableCheck(SignalSource.CLASSIFIER, "ModelUnavailable")
    # Hosted moderation exists only in "strict". "local" never registers it, whatever
    # MITRA_OPENAI_API_KEY contains, so it can never make a hosted call.
    if profile == "strict":
        moderation = OpenAIModerationCheck(settings.openai_api_key)
    return SafetyChecks(lexicon=LexiconCheck(), classifier=classifier, moderation=moderation)

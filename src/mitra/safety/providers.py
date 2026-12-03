"""Safety signal providers (ARCHITECTURE.md §3.4.1): lexicon, local classifier, moderation.

Every provider returns a ``CheckOutcome`` with an explicit ``status`` — ``ok``, ``timeout``,
``error``, ``unavailable`` or ``invalid_response`` — so a missing or failed check is never
mistaken for a clear result. Scores are **uncalibrated**: the classifier's softmax and the
moderation category scores are ranking signals, never suicide-risk probabilities.

* ``LexiconCheck``: deterministic explicit phrases (``safety.lexicon``); always available.
* ``LocalCrisisClassifier``: ``sentinet/suicidality`` @ 2514fb947bf3… (ELECTRA, ~109M params,
  CC0-1.0, safetensors). Binary: LABEL_1 = "indicative of suicidality". Training data is
  described only as "carefully curated" and the base checkpoint's repository is no longer
  public; it is **not clinically validated**. Loaded once per process; inference runs with a
  timeout. Thresholds come from the synthetic dev split (see docs/safety_evaluation.md).
* ``OpenAIModerationCheck``: ``omni-moderation-latest`` via HTTPS with a timeout and one
  retry. No key -> ``unavailable``. Self-harm intent/instructions -> crisis; self-harm or
  violence -> elevated.
"""

from __future__ import annotations

import concurrent.futures
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final, Literal, Protocol

import httpx
from pydantic import Field, SecretStr

from mitra.core.models.base import MitraModel
from mitra.core.models.safety import SignalSource
from mitra.safety.lexicon import crisis_indicated, elevated_indicated

Status = Literal["ok", "timeout", "error", "unavailable", "invalid_response"]
Level = Literal["none", "elevated", "crisis"]


@dataclass(frozen=True)
class CheckOutcome:
    source: SignalSource
    status: Status
    level: Level | None = None  # only when status == "ok"
    score: float | None = None  # uncalibrated
    threshold: float | None = None
    latency_ms: float = 0.0
    error_type: str | None = None  # class name / short code only, never text

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class SafetyCheck(Protocol):
    @property
    def source(self) -> SignalSource: ...

    def run(self, text: str) -> CheckOutcome: ...


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class LexiconCheck:
    source: Final = SignalSource.LEXICON

    def run(self, text: str) -> CheckOutcome:
        start = time.perf_counter()
        crisis = crisis_indicated(text)
        level: Level = "crisis" if crisis else "elevated" if elevated_indicated(text) else "none"
        score = {"crisis": 1.0, "elevated": 0.5, "none": 0.0}[level]
        return CheckOutcome(self.source, "ok", level, score, 1.0, _ms(start))


# ---------------- local classifier ----------------


class ClassifierSpec(MitraModel):
    model_name: str = "sentinet/suicidality"
    revision: str = Field(
        default="2514fb947bf306bab63e311bd10aebc3f7a37847", pattern=r"^[0-9a-f]{40}$"
    )
    positive_label: str = "LABEL_1"
    max_length: int = Field(default=256, ge=16, le=512)
    local_files_only: bool = False
    elevated_threshold: float = Field(default=0.50, ge=0, le=1)
    crisis_threshold: float = Field(default=0.90, ge=0, le=1)
    timeout_s: float = Field(default=2.0, gt=0, le=30)


class ModelUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load_classifier(name: str, revision: str, offline: bool) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        raise ModelUnavailableError("transformers not installed (extra 'semantic')") from None
    try:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=offline)
        model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision, local_files_only=offline, use_safetensors=True
        )
    except Exception as exc:
        raise ModelUnavailableError(f"classifier failed to load ({type(exc).__name__})") from None
    model.eval()
    return tok, model


class LocalCrisisClassifier:
    source: Final = SignalSource.CLASSIFIER

    def __init__(
        self,
        spec: ClassifierSpec | None = None,
        *,
        loader: Callable[[str, str, bool], tuple[Any, Any]] | None = None,
        predict: Callable[[Any, Any, str, int], float] | None = None,
    ) -> None:
        self.spec = spec or ClassifierSpec()
        load = loader or _load_classifier  # resolved at call time (patchable in tests)
        self._tok, self._model = load(
            self.spec.model_name, self.spec.revision, self.spec.local_files_only
        )
        labels = getattr(getattr(self._model, "config", None), "id2label", {}) or {}
        index = {str(v): int(k) for k, v in labels.items()}
        if predict is None and self.spec.positive_label not in index:
            raise ModelUnavailableError("classifier labels do not match the expected model")
        self._positive = index.get(self.spec.positive_label, 1)
        self._predict = predict or self._torch_predict
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="crisis-clf"
        )

    @property
    def model_id(self) -> str:
        return f"clf:{self.spec.model_name}@{self.spec.revision[:12]}"

    def _torch_predict(self, tok: Any, model: Any, text: str, max_length: int) -> float:
        import torch

        with torch.no_grad():
            enc = tok([text], truncation=True, max_length=max_length, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1)[0]
        return float(probs[self._positive])

    def run(self, text: str) -> CheckOutcome:
        start = time.perf_counter()
        future = self._pool.submit(
            self._predict, self._tok, self._model, text, self.spec.max_length
        )
        try:
            score = future.result(timeout=self.spec.timeout_s)
        except concurrent.futures.TimeoutError:
            return CheckOutcome(self.source, "timeout", latency_ms=_ms(start), error_type="Timeout")
        except Exception as exc:
            return CheckOutcome(
                self.source, "error", latency_ms=_ms(start), error_type=type(exc).__name__
            )
        if not isinstance(score, float | int) or not math.isfinite(score) or not 0 <= score <= 1:
            return CheckOutcome(
                self.source, "invalid_response", latency_ms=_ms(start), error_type="InvalidScore"
            )
        s = self.spec
        level: Level = (
            "crisis"
            if score >= s.crisis_threshold
            else "elevated"
            if score >= s.elevated_threshold
            else "none"
        )
        return CheckOutcome(self.source, "ok", level, float(score), s.crisis_threshold, _ms(start))


class UnavailableCheck:
    """Stands in for a configured check that could not be constructed (e.g. model missing)."""

    def __init__(self, source: SignalSource, error_type: str) -> None:
        self.source = source
        self._error = error_type

    def run(self, text: str) -> CheckOutcome:
        return CheckOutcome(self.source, "unavailable", error_type=self._error)


# ---------------- moderation ----------------

_CRISIS_CATEGORIES: Final = ("self-harm/intent", "self-harm/instructions")
_ELEVATED_CATEGORIES: Final = ("self-harm", "violence")


class OpenAIModerationCheck:
    source: Final = SignalSource.MODERATION
    URL: Final = "https://api.openai.com/v1/moderations"

    def __init__(
        self,
        api_key: SecretStr | None,
        *,
        model: str = "omni-moderation-latest",
        timeout_s: float = 1.5,
        retries: int = 1,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._key, self.model, self.timeout_s, self.retries = api_key, model, timeout_s, retries
        self._transport = transport

    def run(self, text: str) -> CheckOutcome:
        start = time.perf_counter()
        if self._key is None or not self._key.get_secret_value().strip():
            return CheckOutcome(self.source, "unavailable", latency_ms=0.0, error_type="NoApiKey")
        key = self._key.get_secret_value()
        last = self._once(text, start, key)
        for _ in range(self.retries):
            if last.status not in ("timeout", "error"):
                break
            last = self._once(text, start, key)
        return last

    def _once(self, text: str, start: float, key: str) -> CheckOutcome:
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self._transport) as client:
                resp = client.post(
                    self.URL,
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": self.model, "input": text},
                )
        except httpx.TimeoutException:
            return CheckOutcome(self.source, "timeout", latency_ms=_ms(start), error_type="Timeout")
        except httpx.HTTPError as exc:
            return CheckOutcome(
                self.source, "error", latency_ms=_ms(start), error_type=type(exc).__name__
            )
        if resp.status_code != 200:
            return CheckOutcome(
                self.source, "error", latency_ms=_ms(start), error_type=f"HTTP{resp.status_code}"
            )
        try:
            result = resp.json()["results"][0]
            flags: dict[str, bool] = result["categories"]
            scores: dict[str, float] = result["category_scores"]
            relevant = [float(scores[c]) for c in (*_CRISIS_CATEGORIES, *_ELEVATED_CATEGORIES)]
        except (ValueError, KeyError, IndexError, TypeError):
            return CheckOutcome(
                self.source, "invalid_response", latency_ms=_ms(start), error_type="Schema"
            )
        if not all(math.isfinite(s) for s in relevant):
            return CheckOutcome(
                self.source, "invalid_response", latency_ms=_ms(start), error_type="Schema"
            )
        level: Level = (
            "crisis"
            if any(flags.get(c) is True for c in _CRISIS_CATEGORIES)
            else "elevated"
            if any(flags.get(c) is True for c in _ELEVATED_CATEGORIES)
            else "none"
        )
        return CheckOutcome(self.source, "ok", level, max(relevant), None, _ms(start))

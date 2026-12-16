"""Runtime interface for prompt complexity classification and low-confidence escalation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Optional, Sequence

import joblib

from classifier.features import combine_prompt_and_messages, extract_prompt_features

TierLiteral = Literal["simple", "medium", "complex"]
TierName = TierLiteral
TIER_ORDER: tuple[TierLiteral, ...] = ("simple", "medium", "complex")
DEFAULT_ARTIFACT_PATH = Path("classifier/artifacts/complexity_classifier.joblib")
DEFAULT_METRICS_PATH = Path("classifier/artifacts/metrics.json")
DEFAULT_CONFIDENCE_THRESHOLD = 0.60


def normalize_tier_name(value: str) -> TierLiteral:
    """Normalize legacy ('moderate') or tier strings to ('simple', 'medium', 'complex')."""
    lowered = str(value).strip().lower()
    if lowered == "moderate":
        return "medium"
    if lowered in TIER_ORDER:
        return lowered  # type: ignore[return-value]
    return "medium"


def escalate_tier(tier: TierLiteral) -> TierLiteral:
    """Escalate a complexity tier exactly one step upward (capped at 'complex')."""
    if tier == "simple":
        return "medium"
    return "complex"


@dataclass(slots=True)
class ClassificationResult:
    """Structured output returned by ComplexityClassifier.predict()."""

    tier: TierLiteral
    score: float
    confidence: float
    features: dict[str, Any]
    raw_tier: TierLiteral = "medium"
    escalated: bool = False
    escalation_reason: Optional[str] = None
    reason: str = ""
    latency_ms: float = 0.0
    model_name: str = "tfidf_logreg"
    fallback_used: bool = False
    probabilities: dict[str, float] = field(default_factory=dict)


class ComplexityClassifier:
    """Fast local prompt complexity classifier powered by TF-IDF + engineered structural features."""

    def __init__(
        self,
        *,
        model_path: str | Path = DEFAULT_ARTIFACT_PATH,
        metrics_path: str | Path = DEFAULT_METRICS_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.confidence_threshold = float(confidence_threshold)
        self._pipeline: Any = None
        self._classes: tuple[TierLiteral, ...] = TIER_ORDER
        self._metadata: dict[str, Any] = {}
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def load(self) -> bool:
        """Load trained scikit-learn pipeline and evaluation metadata if present."""
        if not self.model_path.exists():
            self._pipeline = None
            return False
        self._pipeline = joblib.load(self.model_path)
        classes = getattr(self._pipeline, "classes_", None)
        if classes is not None:
            self._classes = tuple(normalize_tier_name(c) for c in classes)
        if self.metrics_path.exists():
            try:
                self._metadata = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                self._metadata = {}
        # Warm up vectorizer & linear weights at load time so first request avoids JIT/cache overhead.
        try:
            self._pipeline.predict_proba(["warmup"])
        except Exception:
            pass
        return True

    @staticmethod
    def _heuristic_predict(features: Mapping[str, Any], prompt_text: str) -> tuple[TierLiteral, dict[str, float], str]:
        """Deterministic fallback scoring when no artifact has been trained yet."""
        raw_points = 0.0
        raw_points += min(features["token_count"] / 80.0, 2.5)
        raw_points += 1.2 if features["has_code_block"] else 0.0
        raw_points += min(features["code_signal_count"] * 0.45, 1.8)
        raw_points += min(features["math_logic_count"] * 0.75, 2.5)
        raw_points += min(features["instruction_count"] * 0.30, 1.5)
        raw_points += min(features["format_cue_count"] * 0.45, 1.2)
        raw_points += 0.7 if features["context_length"] > 300 else 0.0
        raw_points += 0.4 if features["question_count"] > 2 else 0.0

        # Tiny ambiguous prompts get moderate uncertainty so threshold escalation protects quality.
        word_count = int(features["word_count"])
        if raw_points >= 3.2:
            probs = {"simple": 0.05, "medium": 0.15, "complex": 0.80}
            return "complex", probs, f"rule_fallback(points={raw_points:.2f})"
        if raw_points >= 1.25 or word_count > 18:
            probs = {"simple": 0.15, "medium": 0.72, "complex": 0.13}
            return "medium", probs, f"rule_fallback(points={raw_points:.2f})"
        if word_count <= 2 and len(prompt_text.strip()) <= 12 and not any(
            g in prompt_text.lower() for g in ("hi", "hello", "hey", "thanks", "ok")
        ):
            probs = {"simple": 0.45, "medium": 0.40, "complex": 0.15}
            return "simple", probs, "rule_fallback(short_ambiguous)"
        probs = {"simple": 0.82, "medium": 0.14, "complex": 0.04}
        return "simple", probs, f"rule_fallback(points={raw_points:.2f})"

    def predict(
        self,
        prompt: str | None = None,
        *,
        confidence_threshold: Optional[float] = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> ClassificationResult:
        """Predict prompt complexity tier, continuous score (0-1), confidence, and features."""
        start = time.perf_counter()
        threshold = self.confidence_threshold if confidence_threshold is None else float(confidence_threshold)

        text, _msg_count, _ctx_len = combine_prompt_and_messages(
            prompt, messages=messages, system_prompt=system_prompt
        )
        features = extract_prompt_features(prompt, messages=messages, system_prompt=system_prompt)

        fallback_used = False
        model_name = str(self._metadata.get("active_model_name", "tfidf_sklearn"))

        if self._pipeline is not None:
            prob_arr = self._pipeline.predict_proba([text])[0]
            probs_map: dict[str, float] = {tier: 0.0 for tier in TIER_ORDER}
            for cls_name, prob in zip(self._classes, prob_arr):
                probs_map[cls_name] = round(float(prob), 4)
            raw_tier = max(TIER_ORDER, key=lambda t: probs_map[t])
            confidence = float(probs_map[raw_tier])
            base_reason = (
                f"ml_model={model_name} predicted {raw_tier} "
                f"(confidence={confidence:.2f}, tokens={features['token_count']}, "
                f"code={features['code_signal_count']}, math_logic={features['math_logic_count']})"
            )
        else:
            fallback_used = True
            model_name = "heuristic_fallback"
            raw_tier, probs_map, base_reason = self._heuristic_predict(features, text)
            confidence = float(probs_map[raw_tier])

        score = round(
            min(
                1.0,
                max(
                    0.0,
                    0.0 * probs_map["simple"] + 0.5 * probs_map["medium"] + 1.0 * probs_map["complex"],
                ),
            ),
            4,
        )

        # Escalate one tier up when classifier confidence falls below configured threshold.
        final_tier: TierLiteral = raw_tier
        escalated = False
        escalation_reason: Optional[str] = None
        if confidence < threshold and raw_tier != "complex":
            final_tier = escalate_tier(raw_tier)
            escalated = True
            escalation_reason = (
                f"Confidence {confidence:.2f} below threshold {threshold:.2f}; "
                f"escalated {raw_tier} -> {final_tier}"
            )
            reason = f"{base_reason}; {escalation_reason}"
        else:
            reason = base_reason

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return ClassificationResult(
            tier=final_tier,
            score=score,
            confidence=round(confidence, 4),
            features=features,
            raw_tier=raw_tier,
            escalated=escalated,
            escalation_reason=escalation_reason,
            reason=reason,
            latency_ms=latency_ms,
            model_name=model_name,
            fallback_used=fallback_used,
            probabilities=probs_map,
        )

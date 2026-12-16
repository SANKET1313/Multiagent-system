"""Prompt complexity classifier inference with deterministic rule-based fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib

from app.ai.training import features_to_dataframe
from app.infrastructure.logging import get_logger, log_event
from app.models.enums import ComplexityLevel
from app.models.schemas import ClassificationResult, PromptFeatures

logger = get_logger(__name__)


class PromptComplexityClassifier:
    """Loads a serialized scikit-learn pipeline and falls back deterministically on failure."""

    def __init__(
        self,
        *,
        model_path: str | Path = "data/models/complexity_classifier.joblib",
        metadata_path: str | Path = "data/models/classifier_metadata.json",
        min_confidence_for_ml: float = 0.45,
        fallback_enabled: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.min_confidence_for_ml = min_confidence_for_ml
        self.fallback_enabled = fallback_enabled
        self.pipeline: Any = None
        self.metadata: dict[str, Any] = {}
        self.load_error: Optional[str] = None
        self.reload()

    def reload(self) -> bool:
        self.pipeline = None
        self.metadata = {}
        self.load_error = None
        if not self.model_path.exists():
            self.load_error = f"Classifier model file not found at {self.model_path}"
            log_event(logger, logging.WARNING, "classifier_model_missing", path=str(self.model_path))
            return False
        try:
            self.pipeline = joblib.load(self.model_path)
            if self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            log_event(
                logger,
                logging.INFO,
                "classifier_model_loaded",
                model_name=self.metadata.get("active_model_name", "sklearn_pipeline"),
                version=self.metadata.get("version", "unknown"),
            )
            return True
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"Failed to load classifier model: {exc}"
            log_event(logger, logging.ERROR, "classifier_model_load_error", error=str(exc))
            return False

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def get_status(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_loaded,
            "active_model_name": self.metadata.get("active_model_name"),
            "version": self.metadata.get("version"),
            "trained_at": self.metadata.get("trained_at"),
            "metrics": self.metadata.get("metrics", {}),
            "comparison": self.metadata.get("comparison", {}),
            "fallback_enabled": self.fallback_enabled,
            "model_path": str(self.model_path),
            "load_error": self.load_error,
        }

    def classify(self, features: PromptFeatures) -> ClassificationResult:
        if self.pipeline is None:
            reason = self.load_error or "Classifier model is not loaded."
            log_event(logger, logging.WARNING, "classifier_fallback_invoked", reason=reason)
            return self._rule_based_fallback(features, fallback_reason=reason)

        try:
            X = features_to_dataframe([features])
            probs_arr = self.pipeline.predict_proba(X)[0]
            classes = [str(c) for c in self.pipeline.classes_]
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
            predicted_label = max(prob_map, key=lambda k: prob_map[k])
            confidence = prob_map[predicted_label]

            if self.fallback_enabled and confidence < self.min_confidence_for_ml:
                reason = (
                    f"ML confidence {confidence:.3f} below threshold "
                    f"{self.min_confidence_for_ml:.3f}."
                )
                log_event(logger, logging.INFO, "classifier_low_confidence_fallback", reason=reason)
                return self._rule_based_fallback(features, fallback_reason=reason)

            return ClassificationResult(
                complexity=ComplexityLevel(predicted_label),
                confidence=round(confidence, 4),
                probabilities=prob_map,
                classifier_used=self.metadata.get("active_model_name", "sklearn_pipeline"),
                fallback_used=False,
                fallback_reason=None,
            )
        except Exception as exc:
            reason = f"Classifier inference error: {exc}"
            log_event(logger, logging.ERROR, "classifier_inference_failed", error=str(exc))
            return self._rule_based_fallback(features, fallback_reason=reason)

    @staticmethod
    def _rule_based_fallback(
        features: PromptFeatures,
        *,
        fallback_reason: str,
    ) -> ClassificationResult:
        """Deterministic heuristic scoring when the ML classifier is unavailable or uncertain."""
        score = 0.0
        if features.estimated_token_count > 120:
            score += 2.0
        elif features.estimated_token_count > 35:
            score += 1.0

        if features.constraint_count >= 4:
            score += 2.0
        elif features.constraint_count >= 1:
            score += 1.0

        if features.reasoning_indicator_count >= 2:
            score += 2.0
        elif features.reasoning_indicator_count == 1:
            score += 1.0

        if features.code_indicator_count >= 2:
            score += 1.5
        if features.has_context:
            score += 1.0
        if features.requires_json or features.requires_structured_output:
            score += 0.75
        if features.input_message_count > 2:
            score += 1.0
        if features.task_type in {"reasoning", "coding"}:
            score += 1.0

        if score >= 5.0:
            complexity = ComplexityLevel.COMPLEX
            confidence = min(0.92, 0.65 + (score - 5.0) * 0.05)
        elif score >= 2.0:
            complexity = ComplexityLevel.MODERATE
            confidence = 0.72
        else:
            complexity = ComplexityLevel.SIMPLE
            confidence = 0.78

        return ClassificationResult(
            complexity=complexity,
            confidence=round(confidence, 4),
            probabilities={complexity.value: round(confidence, 4)},
            classifier_used="rule_based_fallback",
            fallback_used=True,
            fallback_reason=fallback_reason,
        )

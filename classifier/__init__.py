"""Prompt complexity classifier package combining TF-IDF and structural features."""

from classifier.features import PromptNumericFeaturesTransformer, extract_prompt_features
from classifier.model import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_METRICS_PATH,
    TIER_ORDER,
    ClassificationResult,
    ComplexityClassifier,
    escalate_tier,
)

__all__ = [
    "ClassificationResult",
    "ComplexityClassifier",
    "DEFAULT_ARTIFACT_PATH",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_METRICS_PATH",
    "PromptNumericFeaturesTransformer",
    "TIER_ORDER",
    "escalate_tier",
    "extract_prompt_features",
]

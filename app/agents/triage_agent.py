"""Triage agent: extracts prompt features and classifies complexity."""

from __future__ import annotations

from dataclasses import dataclass

from app.ai.classifier import PromptComplexityClassifier
from app.ai.feature_extractor import PromptFeatureExtractor
from app.infrastructure.tracing import TraceSpan
from app.models.schemas import ClassificationResult, CompletionRequest, PromptFeatures


@dataclass
class TriageOutput:
    features: PromptFeatures
    classification: ClassificationResult
    trace: TraceSpan


class TriageAgent:
    """Analyzes incoming completion requests to extract features and complexity."""

    def __init__(
        self,
        feature_extractor: PromptFeatureExtractor,
        classifier: PromptComplexityClassifier,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.classifier = classifier

    def run(self, request: CompletionRequest, *, step_order: int = 1) -> TriageOutput:
        span = TraceSpan(
            agent_name="triage_agent",
            step_order=step_order,
            input_summary={
                "task_type": request.task_type.value,
                "require_json": request.require_json,
                "message_count": len(request.messages) if request.messages else 1,
            },
        )
        try:
            features = self.feature_extractor.extract(
                prompt=request.prompt,
                messages=request.messages,
                task_type=request.task_type.value,
                require_json=request.require_json,
            )
            classification = self.classifier.classify(features)
            span.finish(
                status="completed",
                output_summary={
                    "complexity": classification.complexity.value,
                    "confidence": classification.confidence,
                    "classifier_used": classification.classifier_used,
                    "fallback_used": classification.fallback_used,
                    "estimated_tokens": features.estimated_token_count,
                },
            )
            return TriageOutput(features=features, classification=classification, trace=span)
        except Exception as exc:
            span.finish(status="failed", error_message=str(exc))
            raise

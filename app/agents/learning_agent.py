"""Learning agent: records feedback signals and orchestrates safe classifier retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.ai.classifier import PromptComplexityClassifier
from app.ai.training import train_and_evaluate
from app.models.database_models import LearningFeedbackRecord
from app.models.schemas import PromptFeatures, RetrainResponse
from app.repositories.event_repository import EventRepository
from app.services.audit_service import AuditService
from app.services.configuration_service import ConfigurationService


class LearningAgent:
    """Captures verification/escalation feedback and executes gated retraining.

    TODO: Add covariate shift / feature drift detection (PSI) and an authenticated
    human-in-the-loop review queue endpoint for batch label approval.
    """

    def __init__(
        self,
        *,
        config_service: ConfigurationService,
        classifier: PromptComplexityClassifier,
        base_dataset_path: str | Path = "data/prompts.csv",
    ) -> None:
        self.config_service = config_service
        self.classifier = classifier
        self.base_dataset_path = Path(base_dataset_path)

    def capture_signal(
        self,
        *,
        event_repo: EventRepository,
        request_id: str,
        prompt_hash: str,
        features: PromptFeatures,
        original_complexity: str,
        verification_failed: bool,
        escalation_occurred: bool,
        corrected_label: Optional[str] = None,
        review_status: str = "pending",
        notes: Optional[str] = None,
    ) -> LearningFeedbackRecord:
        inferred_label = corrected_label
        auto_status = review_status
        if inferred_label is None and escalation_occurred and original_complexity != "complex":
            # Signal for human review: escalating suggests prompt may have been more complex
            inferred_label = "complex" if original_complexity == "moderate" else "moderate"
            auto_status = "pending"

        return AuditService.record_learning_feedback(
            event_repo,
            request_id=request_id,
            prompt_hash=prompt_hash,
            features=features,
            original_complexity=original_complexity,
            corrected_label=inferred_label,
            verification_failed=verification_failed,
            escalation_occurred=escalation_occurred,
            review_status=auto_status,
            notes=notes,
        )

    def retrain_classifier(
        self,
        event_repo: EventRepository,
        *,
        force_promote: bool = False,
    ) -> RetrainResponse:
        trainable = event_repo.list_trainable_feedback()
        extra_features = [
            (item.features_json, item.corrected_label)
            for item in trainable
            if item.features_json and item.corrected_label
        ]
        cls_cfg = self.config_service.routing_config.classifier

        result = train_and_evaluate(
            dataset_path=self.base_dataset_path,
            model_output_path=Path(self.config_service.settings.classifier_model_path),
            metadata_output_path=Path(self.config_service.settings.classifier_metadata_path),
            extra_features=extra_features,
            min_accuracy=cls_cfg.retrain_min_accuracy,
            min_f1=cls_cfg.retrain_min_f1,
            max_accuracy_drop_tolerance=cls_cfg.max_accuracy_drop_tolerance,
            force_promote=force_promote,
        )

        if result["promoted"]:
            self.classifier.reload()
            event_repo.mark_feedback_used([item.id for item in trainable], result["version"])

        return RetrainResponse(
            promoted=result["promoted"],
            version=result["version"],
            reason=result["reason"],
            candidate_metrics=result["candidate_metrics"],
            previous_metrics=result.get("previous_metrics", {}),
            feedback_records_used=result.get("feedback_records_used", 0),
        )

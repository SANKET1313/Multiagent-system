"""Unit tests for database persistence, privacy hashing, metrics, and retraining gates."""

from pathlib import Path

import pytest

from app.agents.learning_agent import LearningAgent
from app.ai.classifier import PromptComplexityClassifier
from app.ai.evaluation import passes_promotion_gates
from app.ai.feature_extractor import PromptFeatureExtractor
from app.infrastructure.database import DatabaseManager
from app.models.enums import ComplexityLevel, ReviewStatus
from app.models.schemas import ClassificationResult
from app.repositories.event_repository import EventRepository
from app.repositories.model_repository import ModelRepository
from app.repositories.request_repository import RequestRepository
from app.services.audit_service import AuditService
from app.services.configuration_service import AppSettings, ConfigurationService
from app.services.metrics_service import MetricsService
from app.services.model_registry import ModelRegistryService


def test_privacy_prompt_hashing_and_metrics_calculations(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'metrics.db'}"
    db = DatabaseManager(db_url)
    db.create_tables()

    with db.session_scope() as session:
        req_repo = RequestRepository(session)
        event_repo = EventRepository(session)

        cls_simple = ClassificationResult(
            complexity=ComplexityLevel.SIMPLE,
            confidence=0.9,
            classifier_used="rule_based_fallback",
        )
        r1 = AuditService.create_request_record(
            req_repo,
            request_id="r-1",
            correlation_id="c-1",
            prompt_text="Secret user prompt PII",
            task_type="qa",
            classification=cls_simple,
            store_raw_prompt=False,
        )
        assert r1.raw_prompt is None
        assert len(r1.prompt_hash) == 64

        r1.selected_provider = "ollama"
        r1.selected_model = "llama3.2:3b"
        r1.status = "completed"
        r1.verification_status = "passed"
        r1.actual_cost_usd = 0.0
        r1.baseline_highest_tier_cost_usd = 0.015
        r1.latency_ms = 120.0
        req_repo.update(r1)

        r2 = AuditService.create_request_record(
            req_repo,
            request_id="r-2",
            correlation_id="c-2",
            prompt_text="Another prompt",
            task_type="coding",
            classification=ClassificationResult(
                complexity=ComplexityLevel.COMPLEX,
                confidence=0.85,
                classifier_used="random_forest",
            ),
            store_raw_prompt=False,
        )
        r2.selected_provider = "openai"
        r2.selected_model = "gpt-4o"
        r2.status = "escalated"
        r2.escalated = True
        r2.fallback_used = True
        r2.verification_status = "passed"
        r2.actual_cost_usd = 0.005
        r2.baseline_highest_tier_cost_usd = 0.015
        r2.latency_ms = 400.0
        req_repo.update(r2)

        metrics = MetricsService(req_repo, event_repo)
        summary = metrics.get_summary()
        assert summary["total_requests"] == 2
        assert summary["successful_requests"] == 2
        assert summary["failed_requests"] == 0
        assert summary["total_cost_usd"] == pytest.approx(0.005)
        assert summary["baseline_highest_tier_cost_usd"] == pytest.approx(0.030)
        assert summary["estimated_savings_usd"] == pytest.approx(0.025)
        assert summary["escalation_rate"] == pytest.approx(0.5)
        assert summary["fallback_rate"] == pytest.approx(0.5)
        assert summary["verification_pass_rate"] == pytest.approx(1.0)
        assert summary["p95_latency_ms"] >= summary["avg_latency_ms"]

        filtered = metrics.get_summary(provider="ollama")
        assert filtered["total_requests"] == 1


def test_retraining_promotion_gates_and_learning_workflow(tmp_path: Path) -> None:
    promoted_ok, _ = passes_promotion_gates(
        candidate_metrics={"accuracy": 0.88, "macro_f1": 0.86},
        previous_metrics={"accuracy": 0.87, "macro_f1": 0.85},
        min_accuracy=0.75,
        min_f1=0.72,
        max_accuracy_drop_tolerance=0.02,
    )
    assert promoted_ok is True

    promoted_bad, reason = passes_promotion_gates(
        candidate_metrics={"accuracy": 0.60, "macro_f1": 0.58},
        previous_metrics={"accuracy": 0.88, "macro_f1": 0.87},
        min_accuracy=0.75,
        min_f1=0.72,
        max_accuracy_drop_tolerance=0.02,
    )
    assert promoted_bad is False
    assert "below required threshold" in reason

    db_url = f"sqlite:///{tmp_path / 'learn.db'}"
    settings = AppSettings(
        DATABASE_URL=db_url,
        CLASSIFIER_MODEL_PATH=str(tmp_path / "models" / "clf.joblib"),
        CLASSIFIER_METADATA_PATH=str(tmp_path / "models" / "meta.json"),
    )
    cfg_svc = ConfigurationService(
        settings=settings,
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    )
    db = DatabaseManager(db_url)
    db.create_tables()
    with db.session_scope() as session:
        ModelRegistryService(ModelRepository(session)).sync_from_config(cfg_svc.models_config)

    classifier = PromptComplexityClassifier(
        model_path=settings.classifier_model_path,
        metadata_path=settings.classifier_metadata_path,
    )
    learning = LearningAgent(config_service=cfg_svc, classifier=classifier)

    features = PromptFeatureExtractor().extract(prompt="What is Python?", task_type="qa")
    with db.session_scope() as session:
        req_repo = RequestRepository(session)
        event_repo = EventRepository(session)
        AuditService.create_request_record(
            req_repo,
            request_id="req-learn-1",
            correlation_id="corr-learn-1",
            prompt_text="What is Python?",
            task_type="qa",
            classification=ClassificationResult(
                complexity=ComplexityLevel.MODERATE,
                confidence=0.6,
                classifier_used="rule_based_fallback",
            ),
            store_raw_prompt=False,
        )
        learning.capture_signal(
            event_repo=event_repo,
            request_id="req-learn-1",
            prompt_hash="abc",
            features=features,
            original_complexity="moderate",
            verification_failed=False,
            escalation_occurred=False,
            corrected_label=ComplexityLevel.SIMPLE.value,
            review_status=ReviewStatus.APPROVED.value,
        )
        retrain_res = learning.retrain_classifier(event_repo, force_promote=False)
        assert retrain_res.promoted is True
        assert retrain_res.feedback_records_used == 1
        assert classifier.is_loaded is True

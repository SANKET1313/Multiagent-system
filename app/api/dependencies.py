"""Dependency container and FastAPI route dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import secrets
from typing import Iterator, Optional

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.agents.coordinator import CoordinatorAgent
from app.agents.execution_agent import ExecutionAgent
from app.agents.learning_agent import LearningAgent
from app.agents.observability_agent import ObservabilityAgent
from app.agents.routing_agent import RoutingAgent
from app.agents.triage_agent import TriageAgent
from app.agents.verifier_agent import VerifierAgent
from app.ai.classifier import PromptComplexityClassifier
from app.ai.feature_extractor import PromptFeatureExtractor
from app.ai.quality_evaluator import JudgeCallable, QualityEvaluator
from app.ai.routing_optimizer import RoutingOptimizer
from classifier.model import ComplexityClassifier
from router.litellm_router import TierRouter
from app.infrastructure.database import DatabaseManager
from app.providers.base import BaseProvider
from app.providers.provider_factory import ProviderFactory
from app.services.configuration_service import ConfigurationService
from app.services.health_service import HealthService
from app.services.model_registry import ModelRegistryService
from app.services.playground_service import PlaygroundService
from app.repositories.model_repository import ModelRepository
from classifier.prompt_complexity_classifier import PromptComplexityClassifierEngine


@dataclass
class AppContainer:
    """Wires all modular monolith services and agents together."""

    config_service: ConfigurationService
    db_manager: DatabaseManager
    provider_factory: ProviderFactory
    classifier: PromptComplexityClassifier
    feature_extractor: PromptFeatureExtractor
    routing_optimizer: RoutingOptimizer
    quality_evaluator: QualityEvaluator
    triage_agent: TriageAgent
    routing_agent: RoutingAgent
    execution_agent: ExecutionAgent
    learning_agent: LearningAgent
    verifier_agent: VerifierAgent
    observability_agent: ObservabilityAgent
    health_service: HealthService
    coordinator: CoordinatorAgent
    complexity_classifier: Optional[ComplexityClassifier] = None
    tier_router: Optional[TierRouter] = None
    playground_service: Optional[PlaygroundService] = None

    @classmethod
    def build(
        cls,
        *,
        config_service: Optional[ConfigurationService] = None,
        db_manager: Optional[DatabaseManager] = None,
        provider_overrides: Optional[dict[str, BaseProvider]] = None,
        judge_fn: Optional[JudgeCallable] = None,
    ) -> "AppContainer":
        cfg = config_service or ConfigurationService()
        db = db_manager or DatabaseManager(cfg.settings.database_url)
        db.create_tables()

        # Sync model registry from YAML on startup
        with db.session_scope() as session:
            ModelRegistryService(ModelRepository(session)).sync_from_config(cfg.models_config)

        provider_factory = ProviderFactory(cfg, overrides=provider_overrides)
        feature_extractor = PromptFeatureExtractor()
        classifier = PromptComplexityClassifier(
            model_path=cfg.settings.classifier_model_path,
            metadata_path=cfg.settings.classifier_metadata_path,
            min_confidence_for_ml=cfg.routing_config.classifier.min_confidence_for_ml,
            fallback_enabled=cfg.routing_config.classifier.fallback_enabled,
        )
        routing_optimizer = RoutingOptimizer()
        quality_evaluator = QualityEvaluator()

        triage_agent = TriageAgent(feature_extractor, classifier)
        routing_agent = RoutingAgent(routing_optimizer)
        execution_agent = ExecutionAgent(provider_factory)
        learning_agent = LearningAgent(config_service=cfg, classifier=classifier)
        verifier_agent = VerifierAgent(
            db_manager=db,
            quality_evaluator=quality_evaluator,
            routing_agent=routing_agent,
            execution_agent=execution_agent,
            learning_agent=learning_agent,
            judge_fn=judge_fn,
        )
        observability_agent = ObservabilityAgent(provider_factory)
        health_service = HealthService(
            db_manager=db,
            config_service=cfg,
            classifier=classifier,
            observability_agent=observability_agent,
        )
        coordinator = CoordinatorAgent(
            db_manager=db,
            config_service=cfg,
            triage_agent=triage_agent,
            routing_agent=routing_agent,
            execution_agent=execution_agent,
            verifier_agent=verifier_agent,
            observability_agent=observability_agent,
        )

        complexity_classifier = ComplexityClassifier(
            confidence_threshold=(
                cfg.litellm_routing_config.confidence_threshold
                if cfg.litellm_routing_config is not None
                else 0.60
            )
        )
        tier_router = (
            TierRouter(
                config=cfg.litellm_routing_config,
                classifier=complexity_classifier,
            )
            if cfg.litellm_routing_config is not None
            else None
        )
        playground_service = PlaygroundService(
            config_service=cfg,
            db_manager=db,
            classifier=PromptComplexityClassifierEngine(),
        )

        return cls(
            config_service=cfg,
            db_manager=db,
            provider_factory=provider_factory,
            classifier=classifier,
            feature_extractor=feature_extractor,
            routing_optimizer=routing_optimizer,
            quality_evaluator=quality_evaluator,
            triage_agent=triage_agent,
            routing_agent=routing_agent,
            execution_agent=execution_agent,
            learning_agent=learning_agent,
            verifier_agent=verifier_agent,
            observability_agent=observability_agent,
            health_service=health_service,
            coordinator=coordinator,
            complexity_classifier=complexity_classifier,
            tier_router=tier_router,
            playground_service=playground_service,
        )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_db_session(container: AppContainer = Depends(get_container)) -> Iterator[Session]:
    session = container.db_manager.get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def require_admin_auth(
    container: AppContainer = Depends(get_container),
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """Validate administrator API key via X-Admin-Key or Bearer token."""
    configured_key = container.config_service.get_admin_api_key()
    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin API key is not configured on the server.",
        )

    provided = x_admin_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not secrets.compare_digest(provided, configured_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing administrator API key.",
        )

"""Unit tests for quality verification rules and bounded escalation."""

from pathlib import Path

import pytest

from app.agents.execution_agent import ExecutionAgent
from app.agents.learning_agent import LearningAgent
from app.agents.routing_agent import RoutingAgent
from app.agents.verifier_agent import VerifierAgent
from app.ai.classifier import PromptComplexityClassifier
from app.ai.feature_extractor import PromptFeatureExtractor
from app.ai.quality_evaluator import QualityEvaluator
from app.ai.routing_optimizer import RoutingOptimizer
from app.infrastructure.database import DatabaseManager
from app.models.enums import TaskType
from app.models.schemas import CompletionRequest
from app.providers.provider_factory import ProviderFactory
from app.repositories.model_repository import ModelRepository
from app.repositories.request_repository import RequestRepository
from app.services.audit_service import AuditService
from app.services.configuration_service import AppSettings, ConfigurationService
from app.services.model_registry import ModelRegistryService
from tests.fixtures.mock_providers import MockLLMProvider


@pytest.mark.asyncio
async def test_quality_evaluator_rules_and_judge() -> None:
    cfg = ConfigurationService(
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    ).routing_config
    evaluator = QualityEvaluator()

    # Empty fails and recommends escalation
    empty_res = await evaluator.evaluate(
        content="   ",
        task_type="general",
        require_json=False,
        required_fields=[],
        routing_config=cfg,
    )
    assert empty_res.passed is False
    assert empty_res.escalation_recommended is True

    # Invalid JSON fails
    bad_json = await evaluator.evaluate(
        content="not json at all",
        task_type="extraction",
        require_json=True,
        required_fields=["company"],
        routing_config=cfg,
    )
    assert bad_json.passed is False
    assert bad_json.checks_run["valid_json"] is False
    assert bad_json.escalation_recommended is True

    # Valid JSON with required fields passes
    good_json = await evaluator.evaluate(
        content='{"company": "Acme", "total": 42}',
        task_type="extraction",
        require_json=True,
        required_fields=["company", "total"],
        routing_config=cfg,
    )
    assert good_json.passed is True
    assert good_json.quality_score >= cfg.verification.quality_threshold

    # Optional LLM-as-a-judge integration
    cfg.verification.llm_judge_enabled = True

    async def low_judge(prompt_summary: str, content: str, task_type: str) -> float:
        return 0.2

    judged = await evaluator.evaluate(
        content='{"company": "Acme", "total": 42}',
        task_type="extraction",
        require_json=True,
        required_fields=["company", "total"],
        routing_config=cfg,
        judge_fn=low_judge,
    )
    assert judged.judge_used is True
    assert judged.passed is False


@pytest.mark.asyncio
async def test_verifier_agent_triggers_bounded_escalation(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'esc.db'}"
    settings = AppSettings(
        DATABASE_URL=db_url,
        CLASSIFIER_MODEL_PATH=str(tmp_path / "m.joblib"),
        CLASSIFIER_METADATA_PATH=str(tmp_path / "m.json"),
    )
    cfg_svc = ConfigurationService(
        settings=settings,
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    )
    cfg_svc.routing_config.retry_and_fallback.retry_base_delay_seconds = 0.0
    cfg_svc.routing_config.escalation.max_escalations_per_request = 1

    db = DatabaseManager(db_url)
    db.create_tables()
    with db.session_scope() as session:
        ModelRegistryService(ModelRepository(session)).sync_from_config(cfg_svc.models_config)

    openai_mock = MockLLMProvider("openai", default_content='{"company": "Acme", "total": 500}')
    anthropic_mock = MockLLMProvider("anthropic", default_content='{"company": "Acme", "total": 500}')
    ollama_mock = MockLLMProvider("ollama", default_content="invalid")
    factory = ProviderFactory(
        cfg_svc,
        overrides={"openai": openai_mock, "anthropic": anthropic_mock, "ollama": ollama_mock},
    )

    classifier = PromptComplexityClassifier(model_path=tmp_path / "m.joblib")
    verifier = VerifierAgent(
        db_manager=db,
        quality_evaluator=QualityEvaluator(),
        routing_agent=RoutingAgent(RoutingOptimizer()),
        execution_agent=ExecutionAgent(factory),
        learning_agent=LearningAgent(config_service=cfg_svc, classifier=classifier),
    )

    extractor = PromptFeatureExtractor()
    req = CompletionRequest(
        prompt="Extract company and total in JSON",
        task_type=TaskType.EXTRACTION,
        require_json=True,
        required_fields=["company", "total"],
    )
    features = extractor.extract(prompt=req.prompt, task_type="extraction", require_json=True)
    cls_res = classifier.classify(features)

    with db.session_scope() as session:
        AuditService.create_request_record(
            RequestRepository(session),
            request_id="req-esc-1",
            correlation_id="corr-esc-1",
            prompt_text=req.prompt or "",
            task_type="extraction",
            classification=cls_res,
            store_raw_prompt=False,
        )

    outcome = await verifier.verify_and_maybe_escalate(
        request_id="req-esc-1",
        correlation_id="corr-esc-1",
        request=req,
        features=features,
        original_complexity=cls_res.complexity.value,
        response_content="Not JSON",
        current_provider="ollama",
        current_model="llama3.2:3b",
        routing_config=cfg_svc.routing_config,
    )
    assert outcome.escalated is True
    assert outcome.verification.passed is True
    assert outcome.escalated_content == '{"company": "Acme", "total": 500}'

    with db.session_scope() as session:
        saved = RequestRepository(session).get_by_id("req-esc-1")
        assert saved is not None
        assert saved.escalated is True
        assert saved.escalation_count == 1
        assert saved.verification_status == "passed"
        assert len(saved.verification_results) == 2
        assert any(ev.is_escalation for ev in saved.routing_events)

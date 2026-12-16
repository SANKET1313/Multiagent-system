"""Unit tests for routing optimization, budget/latency filtering, and cost calculation."""

import pytest

from app.ai.feature_extractor import PromptFeatureExtractor
from app.ai.routing_optimizer import NoEligibleModelError, RoutingOptimizer
from app.models.database_models import ModelRegistryRecord
from app.services.configuration_service import ConfigurationService
from app.services.cost_calculator import CostCalculator


def _sample_models() -> list[ModelRegistryRecord]:
    return [
        ModelRegistryRecord(
            provider="ollama",
            model_name="llama3.2:3b",
            display_name="Llama 3.2 3B",
            tier="low",
            capability_score=0.35,
            input_cost_per_1k=0.0,
            output_cost_per_1k=0.0,
            avg_latency_ms=500.0,
            max_context_tokens=8192,
            supports_json=True,
            supports_reasoning=False,
            supported_tasks=["general", "qa", "summarization"],
            enabled=True,
            healthy=True,
            is_highest_tier=False,
        ),
        ModelRegistryRecord(
            provider="openai",
            model_name="gpt-4o-mini",
            display_name="GPT-4o Mini",
            tier="low",
            capability_score=0.62,
            input_cost_per_1k=0.00015,
            output_cost_per_1k=0.00060,
            avg_latency_ms=900.0,
            max_context_tokens=128000,
            supports_json=True,
            supports_reasoning=False,
            supported_tasks=["general", "qa", "summarization", "extraction", "coding"],
            enabled=True,
            healthy=True,
            is_highest_tier=False,
        ),
        ModelRegistryRecord(
            provider="anthropic",
            model_name="claude-3-7-sonnet-latest",
            display_name="Claude 3.7 Sonnet",
            tier="high",
            capability_score=0.96,
            input_cost_per_1k=0.003,
            output_cost_per_1k=0.015,
            avg_latency_ms=2200.0,
            max_context_tokens=200000,
            supports_json=True,
            supports_reasoning=True,
            supported_tasks=["general", "qa", "summarization", "extraction", "coding", "reasoning"],
            enabled=True,
            healthy=True,
            is_highest_tier=True,
        ),
    ]


def test_cost_calculator_and_baseline() -> None:
    models = _sample_models()
    actual = CostCalculator.compute_cost(1000, 500, 0.00015, 0.00060)
    assert actual == pytest.approx(0.00045, rel=1e-6)

    baseline = CostCalculator.compute_baseline_highest_tier_cost(
        input_tokens=1000,
        output_tokens=500,
        models=models,
    )
    assert baseline == pytest.approx(0.0105, rel=1e-6)
    assert baseline > actual

    # Missing provider usage falls back to estimated tokens and records calculation method
    missing_usage = CostCalculator.calculate_request_cost(
        input_tokens=0,
        output_tokens=0,
        estimated_input_tokens=20,
        response_content="This response has enough text to estimate output tokens.",
        model=models[1],
        all_models=models,
    )
    assert missing_usage.calculation_method == "estimated_missing_usage"
    assert missing_usage.pricing_status == "known"
    assert missing_usage.actual_cost_usd > 0.0

    # Unknown model pricing marks pricing_status="unknown"
    unknown_pricing = CostCalculator.calculate_request_cost(
        input_tokens=100,
        output_tokens=50,
        estimated_input_tokens=100,
        response_content="Ok",
        model=None,
        all_models=models,
    )
    assert unknown_pricing.pricing_status == "unknown"
    assert unknown_pricing.calculation_method == "unknown_pricing"
    assert unknown_pricing.actual_cost_usd == 0.0


def test_routing_selects_capable_model_and_skips_unhealthy() -> None:
    cfg = ConfigurationService(
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    ).routing_config
    extractor = PromptFeatureExtractor()
    optimizer = RoutingOptimizer()
    models = _sample_models()

    # Simple QA routes cheaply
    simple_feat = extractor.extract(prompt="What is the capital of France?", task_type="qa")
    simple_decision = optimizer.select_model(
        models=models,
        complexity="simple",
        features=simple_feat,
        routing_config=cfg,
        max_tokens=128,
    )
    assert simple_decision.selected_model in {"llama3.2:3b", "gpt-4o-mini"}
    assert simple_decision.fallback_model is not None

    # Complex reasoning selects high-tier capable model
    complex_feat = extractor.extract(
        prompt="Prove mathematically step-by-step why this distributed algorithm converges.",
        task_type="reasoning",
    )
    complex_decision = optimizer.select_model(
        models=models,
        complexity="complex",
        features=complex_feat,
        routing_config=cfg,
        max_tokens=512,
    )
    assert complex_decision.selected_model == "claude-3-7-sonnet-latest"

    # Unhealthy model excluded
    models[0].healthy = False
    simple_after_unhealthy = optimizer.select_model(
        models=models,
        complexity="simple",
        features=simple_feat,
        routing_config=cfg,
        max_tokens=128,
    )
    assert simple_after_unhealthy.selected_model != "llama3.2:3b"


def test_routing_budget_and_latency_filtering() -> None:
    cfg = ConfigurationService(
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    ).routing_config
    extractor = PromptFeatureExtractor()
    optimizer = RoutingOptimizer()
    models = _sample_models()

    feat = extractor.extract(
        prompt="Design a fault-tolerant distributed ledger step-by-step.",
        task_type="reasoning",
    )

    with pytest.raises(NoEligibleModelError) as budget_exc:
        optimizer.select_model(
            models=models,
            complexity="complex",
            features=feat,
            routing_config=cfg,
            max_tokens=1000,
            max_budget_usd=0.00001,
        )
    assert budget_exc.value.budget_filtered_count >= 1

    with pytest.raises(NoEligibleModelError) as latency_exc:
        optimizer.select_model(
            models=models,
            complexity="complex",
            features=feat,
            routing_config=cfg,
            max_tokens=512,
            max_latency_ms=100.0,
        )
    assert latency_exc.value.latency_filtered_count >= 1

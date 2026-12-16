"""Unit tests for the 4-tier Prompt Complexity Classifier and Intelligent Model Router."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from classifier.prompt_complexity_classifier import (
    EmptyPromptError,
    PromptComplexityClassifierEngine,
)
from router.intelligent_model_router import (
    IntelligentModelRouter,
    NoEligiblePlaygroundModelError,
    load_registered_models_from_yaml,
)


def test_classifier_4tiers_features_calibration_and_latency() -> None:
    engine = PromptComplexityClassifierEngine()
    assert engine.is_loaded, "Trained 4-class artifact should be loaded for fast inference."

    simple = engine.classify("What is the capital of Japan?")
    medium = engine.classify(
        "Explain how Python decorators and closures work with a short code example."
    )
    complex_res = engine.classify(
        "Build a production-ready FastAPI + PostgreSQL REST API microservice with JWT auth, "
        "Redis rate limiting, Alembic migrations, Docker Compose, and pytest integration tests."
    )
    reasoning = engine.classify(
        "Prove by mathematical induction why greedy interval scheduling is optimal and formally "
        "derive the time and space complexity bounds step by step."
    )

    assert simple.complexity == "SIMPLE"
    assert medium.complexity == "MEDIUM"
    assert complex_res.complexity == "COMPLEX"
    assert reasoning.complexity == "REASONING"

    for res in (simple, medium, complex_res, reasoning):
        assert 0.25 <= res.confidence <= 1.0
        assert abs(sum(res.probabilities.values()) - 1.0) <= 0.02
        assert res.latency_ms < 100.0
        for required_factor in (
            "reasoning",
            "technical_difficulty",
            "programming_complexity",
            "task_count",
            "context_requirement",
            "constraint_count",
            "multi_step",
            "token_count",
        ):
            assert required_factor in res.factors

    # Not word-count-only: two short ~10-word prompts must separate by reasoning complexity
    short_factual = engine.classify("Who painted the Mona Lisa in Renaissance Italy?")
    short_logic = engine.classify("Prove step by step by contradiction why sqrt(2) is irrational.")
    assert short_factual.complexity == "SIMPLE"
    assert short_logic.complexity == "REASONING"


def test_classifier_empty_prompt_and_rule_fallback(tmp_path: Path) -> None:
    engine = PromptComplexityClassifierEngine(
        model_path=tmp_path / "missing.joblib",
        metrics_path=tmp_path / "missing.json",
    )
    assert engine.is_loaded is False

    with pytest.raises(EmptyPromptError):
        engine.classify("   \n\t  ")

    fallback_res = engine.classify(
        "Design an event-sourced order service in Go with Kafka, idempotency keys, and integration tests."
    )
    assert fallback_res.fallback_used is True
    assert fallback_res.method == "rule_based_fallback"
    assert fallback_res.complexity in {"COMPLEX", "REASONING"}


def test_intelligent_router_4tier_selection_constraints_and_fallbacks(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-valid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-valid")

    engine = PromptComplexityClassifierEngine()
    models = load_registered_models_from_yaml("config/models.yaml")
    router = IntelligentModelRouter(models=models)

    simple_cls = engine.classify("What is the capital of Australia?")
    medium_cls = engine.classify("Explain Python list comprehensions vs generator expressions.")
    complex_cls = engine.classify(
        "Architect a multi-tenant FastAPI + PostgreSQL SaaS backend with RBAC, async workers, "
        "OpenTelemetry tracing, CI/CD, and strict JSON validation."
    )
    reasoning_cls = engine.classify(
        "Derive Bayes theorem from conditional probability axioms and solve this logic paradox step by step."
    )

    sel_simple = router.select_model(classification=simple_cls, estimated_input_tokens=20)
    sel_medium = router.select_model(classification=medium_cls, estimated_input_tokens=40)
    sel_complex = router.select_model(classification=complex_cls, estimated_input_tokens=80)
    sel_reasoning = router.select_model(classification=reasoning_cls, estimated_input_tokens=60)

    assert sel_simple.selected_model == "ollama/llama3.2:3b"
    assert sel_medium.selected_model == "openai/gpt-4o-mini"
    assert sel_complex.selected_model == "openai/gpt-4o"
    assert sel_reasoning.selected_model == "anthropic/claude-3-7-sonnet-latest"

    # Vision requirement skips local Ollama text-only primary and picks vision-capable model
    sel_vision = router.select_model(
        classification=simple_cls,
        estimated_input_tokens=50,
        require_vision=True,
    )
    assert sel_vision.selected_entry.supports_vision is True
    assert sel_vision.selected_model != "ollama/llama3.2:3b"
    assert sel_vision.fallback_used is True

    # Huge context window excludes 128K models cleanly
    sel_long = router.select_model(
        classification=complex_cls,
        estimated_input_tokens=150000,
    )
    assert sel_long.selected_entry.max_context_tokens >= 150000
    assert sel_long.provider == "anthropic"

    # Preferred primary unavailable -> fallback reason captured
    degraded = load_registered_models_from_yaml("config/models.yaml")
    for m in degraded:
        if m.full_id == "ollama/llama3.2:3b":
            m.healthy = False
    sel_unavail = router.select_model(
        classification=simple_cls,
        estimated_input_tokens=20,
        models_override=degraded,
    )
    assert sel_unavail.selected_model != "ollama/llama3.2:3b"
    assert sel_unavail.fallback_used is True
    assert "preferred_model_unavailable" in (sel_unavail.fallback_reason or "")

    # Classification failure -> safe default model selected
    sel_clf_fail = router.select_model(
        classification=None,
        estimated_input_tokens=25,
        classification_failed=True,
    )
    assert sel_clf_fail.selected_model == router.config.safe_default_model

    # Cost constraint filters expensive models cleanly
    sel_budget = router.select_model(
        classification=complex_cls,
        estimated_input_tokens=500,
        max_cost_usd=0.0005,
    )
    assert sel_budget.estimated_cost_usd <= 0.0005

    # Manual selection honored when Auto Routing disabled
    sel_manual = router.select_model(
        classification=simple_cls,
        estimated_input_tokens=20,
        auto_routing=False,
        manual_model="openai/gpt-4o",
    )
    assert sel_manual.selected_model == "openai/gpt-4o"
    assert sel_manual.auto_routed is False

    # All models unavailable raises explicit error
    all_down = load_registered_models_from_yaml("config/models.yaml")
    for m in all_down:
        m.enabled = False
    with pytest.raises(NoEligiblePlaygroundModelError):
        router.select_model(classification=simple_cls, estimated_input_tokens=20, models_override=all_down)


def test_classifier_llm_assist_invoked_only_when_borderline(monkeypatch) -> None:
    engine = PromptComplexityClassifierEngine()
    mock_resp = {
        "choices": [
            {
                "message": {
                    "content": '{"complexity": "REASONING", "confidence": 0.88, "reason": "Requires deductive proof"}'
                }
            }
        ]
    }
    fake_ns = type(
        "Resp",
        (),
        {
            "choices": [
                type(
                    "Choice",
                    (),
                    {"message": type("Msg", (), {"content": mock_resp["choices"][0]["message"]["content"]})()},
                )()
            ]
        },
    )()

    engine.enable_llm_assist = True
    engine.llm_assist_model = "openai/gpt-4o-mini"
    engine.llm_assist_borderline_threshold = 0.99

    with patch("litellm.completion", return_value=fake_ns) as mock_comp:
        out = engine.classify("Summarize the key trade-offs between queues and topics.")
        assert mock_comp.called
        assert out.complexity == "REASONING"
        assert out.method == "llm_assisted"

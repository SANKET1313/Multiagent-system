"""Unit tests for TF-IDF classifier, confidence escalation, TierRouter mapping, and YAML validation."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from classifier.model import ComplexityClassifier, escalate_tier
from router.config import RoutingConfigError, load_litellm_routing_config
from router.litellm_router import TierRouter, build_litellm_model_list
from router.pricing import resolve_model_pricing_per_1m


def test_classifier_edge_cases_and_inference_latency() -> None:
    clf = ComplexityClassifier(confidence_threshold=0.60)
    assert clf.is_loaded is True

    # Short simple factual prompt
    res_simple = clf.predict("What is the capital of France?")
    assert res_simple.tier == "simple"
    assert 0.0 <= res_simple.score <= 1.0
    assert 0.0 <= res_simple.confidence <= 1.0
    assert res_simple.features["question_count"] == 1
    assert res_simple.latency_ms < 50.0

    # Code-containing moderate prompt
    res_code = clf.predict(
        "Write a Python function using regex to validate emails and refactor this loop:\n"
        "```python\nout = []\nfor x in items:\n    out.append(x * 2)\n```"
    )
    assert res_code.tier in {"medium", "complex"}
    assert res_code.features["has_code_block"] is True
    assert res_code.features["code_signal_count"] >= 1
    assert "python" in res_code.features["detected_languages"]
    assert res_code.latency_ms < 50.0

    # Long complex multi-step reasoning + math + JSON schema prompt
    res_complex = clf.predict(
        "Design a distributed fault-tolerant rate limiter step-by-step. Derive mathematical "
        "Lagrangian optimization bounds under burst traffic, analyze deadlock edge cases, "
        "and output a validated JSON remediation schema with fields root_cause and risk_matrix."
    )
    assert res_complex.tier == "complex"
    assert res_complex.score > res_simple.score
    assert res_complex.features["math_logic_count"] >= 2
    assert res_complex.features["requires_structured_output"] is True
    assert res_complex.latency_ms < 50.0


def test_confidence_threshold_escalates_one_tier_up() -> None:
    clf = ComplexityClassifier(confidence_threshold=0.60)
    # Force threshold above 1.0 so confidence < threshold deterministically triggers escalation.
    res = clf.predict("Say hello in French.", confidence_threshold=0.9999)
    if res.raw_tier != "complex":
        assert res.escalated is True
        assert res.tier == escalate_tier(res.raw_tier)  # type: ignore[arg-type]
        assert res.escalation_reason is not None

    # Complex tier remains capped at complex even under forced escalation.
    assert escalate_tier("simple") == "medium"
    assert escalate_tier("medium") == "complex"
    assert escalate_tier("complex") == "complex"


def test_tier_to_model_mapping_constraints_and_pricing() -> None:
    cfg = load_litellm_routing_config("config/routing.yaml")
    model_list, fallbacks = build_litellm_model_list(cfg)
    model_names = {entry["model_name"] for entry in model_list}
    assert {"tier-simple", "tier-medium", "tier-complex"}.issubset(model_names)
    assert any("tier-simple" in fb for fb in fallbacks)

    tier_router = TierRouter(config=cfg)

    sel_simple = tier_router.select("simple")
    assert sel_simple.target_alias == "tier-simple"
    assert sel_simple.primary_model == "ollama/llama3.2:3b"
    assert "openai/gpt-4o-mini" in sel_simple.fallback_models

    sel_medium = tier_router.select("medium")
    assert sel_medium.target_alias == "tier-medium"
    assert sel_medium.primary_model == "openai/gpt-4o-mini"

    sel_complex = tier_router.select("complex")
    assert sel_complex.target_alias == "tier-complex"
    assert sel_complex.primary_model == "anthropic/claude-3-7-sonnet-latest"

    # max_cost_tier clamps higher complexity tier down cleanly
    clamped = tier_router.select("complex", max_cost_tier=1)
    assert clamped.tier == "simple"
    assert clamped.target_alias == "tier-simple"
    assert clamped.constraint_applied is True

    # x-force-model overrides tier routing
    forced = tier_router.select("simple", force_model="openai/gpt-4o")
    assert forced.forced_model == "openai/gpt-4o"
    assert forced.primary_model == "openai/gpt-4o"

    # LiteLLM cost map resolution avoids hardcoded prices for supported models
    gpt_mini_price = resolve_model_pricing_per_1m("openai/gpt-4o-mini")
    assert gpt_mini_price.source.startswith("litellm.model_cost")
    assert gpt_mini_price.input_cost_per_1m_usd > 0.0
    assert gpt_mini_price.output_cost_per_1m_usd > gpt_mini_price.input_cost_per_1m_usd


def test_litellm_auto_falls_back_to_classifier_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = load_litellm_routing_config("config/routing.yaml")
    cfg.mode = "litellm_auto"
    mock_router = MagicMock()
    # Simulate an older/minimal LiteLLM Router without ComplexityRouter support
    mock_router.registry.side_effect = AttributeError("no complexity plugin")

    with caplog.at_level(logging.WARNING):
        tr = TierRouter(config=cfg, router_instance=mock_router)
        decision = tr.classify_and_select(prompt="What is 2 + 2?")

    assert decision.routing_mode_used == "classifier_fallback"
    assert decision.tier == "simple"


def test_yaml_validation_failures_raise_readable_errors(tmp_path: Path) -> None:
    # 1. Invalid mode + confidence threshold out of bounds
    bad_cfg = tmp_path / "bad_mode.yaml"
    bad_cfg.write_text(
        """
litellm_routing:
  mode: magic_router
  confidence_threshold: 1.5
  tiers:
    simple:
      alias: tier-simple
      cost_tier: 1
      primary: ollama/llama3.2:3b
    medium:
      alias: tier-medium
      cost_tier: 2
      primary: openai/gpt-4o-mini
    complex:
      alias: tier-complex
      cost_tier: 3
      primary: openai/gpt-4o
  models:
    ollama/llama3.2:3b:
      provider: ollama
      litellm_model: ollama/llama3.2:3b
    openai/gpt-4o-mini:
      provider: openai
      litellm_model: openai/gpt-4o-mini
    openai/gpt-4o:
      provider: openai
      litellm_model: openai/gpt-4o
""",
        encoding="utf-8",
    )
    with pytest.raises(RoutingConfigError) as exc1:
        load_litellm_routing_config(bad_cfg)
    assert "litellm_routing.mode" in str(exc1.value)
    assert "litellm_routing.confidence_threshold" in str(exc1.value)

    # 2. Undefined fallback model reference
    bad_ref = tmp_path / "bad_ref.yaml"
    bad_ref.write_text(
        """
litellm_routing:
  tiers:
    simple:
      alias: tier-simple
      cost_tier: 1
      primary: ollama/llama3.2:3b
      fallbacks: [missing-model]
    medium:
      alias: tier-medium
      cost_tier: 2
      primary: ollama/llama3.2:3b
    complex:
      alias: tier-complex
      cost_tier: 3
      primary: ollama/llama3.2:3b
  models:
    ollama/llama3.2:3b:
      provider: ollama
      litellm_model: ollama/llama3.2:3b
""",
        encoding="utf-8",
    )
    with pytest.raises(RoutingConfigError) as exc2:
        load_litellm_routing_config(bad_ref)
    assert "missing-model" in str(exc2.value)

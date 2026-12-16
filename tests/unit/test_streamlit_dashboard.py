"""Unit and AppTest suite for the integrated multipage Streamlit dashboard."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.demo_data import (
    DEFAULT_ROUTING_CONFIG,
    build_initial_scenarios,
    completion_response_to_playground_run,
    compute_tier_split,
    get_escalations_overview,
    run_scenario_simulation,
    simulate_playground_run,
)
from dashboard.state import _probe_candidates

ENTRYPOINT = str(Path(__file__).resolve().parents[2] / "dashboard" / "streamlit_app.py")


def test_demo_scenarios_and_simulation() -> None:
    scenarios = build_initial_scenarios()
    balanced = scenarios["balanced"]
    assert balanced["kpis"]["requests"] == 1500
    assert len(balanced["requests"]) == 1500
    assert len(balanced["daily_costs"]) == 14

    simulated = run_scenario_simulation(balanced, 1)
    assert simulated["kpis"]["requests"] == 1524
    assert len(simulated["requests"]) == 1524
    assert simulated["kpis"]["actual_spend"] >= balanced["kpis"]["actual_spend"]


def test_compute_tier_split_stays_bounded_and_sums_to_100() -> None:
    default_split = compute_tier_split(0.35, 0.70)
    assert default_split == {"Simple": 50, "Moderate": 33, "Complex": 17}

    shifted = compute_tier_split(0.55, 0.85)
    assert sum(shifted.values()) == 100
    assert all(v > 0 for v in shifted.values())


def test_escalations_overview_consistency() -> None:
    scenarios = build_initial_scenarios()
    overview = get_escalations_overview(scenarios["balanced"], DEFAULT_ROUTING_CONFIG)
    assert overview["total_escalations"] == 91
    assert len(overview["rows"]) == 91
    assert sum(d["count"] for d in overview["daily_counts"]) == 91
    assert overview["fixed_count"] + overview["needs_review_count"] == 91


def test_playground_simulation_and_escalation() -> None:
    cfg = deepcopy(DEFAULT_ROUTING_CONFIG)
    cfg["tier_rules"]["Simple"]["primary_model"] = "llama3.1:8b"
    cfg["tier_rules"]["Simple"]["escalation_model"] = "gpt-4o-mini"

    run_simple = simulate_playground_run(
        prompt="What is the capital of Australia?",
        routing_mode="Autopilot (route by tier)",
        quality_floor=0.80,
        include_baseline=True,
        routing_config=cfg,
    )
    assert run_simple["tier"] == "Simple"
    assert run_simple["final_model"] == "llama3.1:8b"
    assert run_simple["escalated"] is False

    # Force a low-quality primary answer below high floor to trigger escalation
    run_escalated = simulate_playground_run(
        prompt="Review this SQL migration for lock contention and zero-downtime rollout.",
        routing_mode="Cost-first (prefer local/cheapest)",
        quality_floor=0.90,
        include_baseline=True,
        routing_config=cfg,
    )
    assert run_escalated["tier"] == "Complex"
    assert run_escalated["escalated"] is True
    assert run_escalated["final_model"] == "claude-sonnet"
    assert "then" in run_escalated["model_display"]

    # Standard Simple prompt exceeding llama3.1:8b ceiling escalates to gpt-4o-mini
    run_simple_esc = simulate_playground_run(
        prompt="Draft a polite follow-up.",
        routing_mode="Autopilot (route by tier)",
        quality_floor=0.95,
        include_baseline=True,
        routing_config=cfg,
    )
    assert run_simple_esc["tier"] == "Simple"
    assert run_simple_esc["escalated"] is True
    assert run_simple_esc["final_model"] == "gpt-4o-mini"


def test_completion_response_adapter_for_live_mode() -> None:
    sample_resp = {
        "request_id": "req-live-1",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "content": "REST uses fixed endpoints.\nGraphQL uses a single typed endpoint.",
        "complexity": "moderate",
        "complexity_confidence": 0.84,
        "classifier_fallback_used": False,
        "routing_reason": "Highest score for moderate tier",
        "input_tokens": 20,
        "output_tokens": 45,
        "actual_cost_usd": 0.00012,
        "baseline_highest_tier_cost_usd": 0.00120,
        "latency_ms": 850.0,
        "verification_status": "passed",
        "quality_score": 0.91,
        "escalated": False,
    }
    adapted = completion_response_to_playground_run(
        "Compare REST and GraphQL",
        sample_resp,
        include_baseline=True,
    )
    assert adapted["tier"] == "Moderate"
    assert adapted["saved_percent"] == 90
    assert adapted["source"] == "live"
    assert len(adapted["response_paragraphs"]) == 2


def test_streamlit_multipage_navigation_and_interactions(tmp_path: Path) -> None:
    st.cache_resource.clear()
    st.cache_data.clear()
    offline_client = MagicMock()
    offline_client.base_url = "http://localhost:8000"
    offline_client.get_health.return_value = (None, "offline")

    with (
        patch("dashboard.state.AutopilotAPIClient", return_value=offline_client),
        patch("dashboard.playground.state.STATE_FILE_PATH", tmp_path / ".playground_state.json"),
    ):
        at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["demo_enabled"] is True

        # Overview renders 5 KPI cards + ECharts cost chart + scorecard dataframe
        assert len(at.metric) == 5
        assert len(at.echarts_chart) == 1
        assert len(at.dataframe) == 1

        # Complexity & Routing page: renders 4 ECharts charts + Try a prompt predictor
        at.switch_page("app_pages/complexity_routing.py").run()
        assert not at.exception
        assert len(at.echarts_chart) == 4
        at.text_area(key="cr_try_prompt").set_value("What is the capital of France?").run()
        at.button(key="cr_try_submit").click().run()
        assert not at.exception
        assert at.session_state["cr_last_preview"]["tier"] == "simple"
        assert at.session_state["cr_last_preview"]["chosen_model"] == "ollama/llama3.2:3b"

        # Playground page: renders dark playground and settings panel
        at.switch_page("app_pages/playground.py").run()
        assert not at.exception
        assert at.session_state["settings"]["temperature"] == 0.7
        assert at.session_state["settings"]["top_p"] == 0.25

        # Routing config page: edit and save rules
        at.switch_page("app_pages/routing_config.py").run()
        assert not at.exception
        at.selectbox(key="rc_primary_Simple").select("gpt-4o-mini").run()
        at.button(key="rc_save_btn").click().run()
        assert not at.exception
        assert at.session_state["routing_config"]["tier_rules"]["Simple"]["primary_model"] == "gpt-4o-mini"

        # Escalations page: filter by review queue
        at.switch_page("app_pages/escalations.py").run()
        assert not at.exception
        assert len(at.metric) == 5
        assert len(at.echarts_chart) == 1

        # Request log page: search filter
        at.switch_page("app_pages/request_log.py").run()
        assert not at.exception
        at.text_input(key="rl_search").set_value("invoice").run()
        assert not at.exception

        # Classifier page is removed from navigation
        with pytest.raises(ValueError):
            at.switch_page("app_pages/classifier.py")

        # Demo mode page: switch scenario and run simulation
        at.switch_page("app_pages/demo_mode.py").run()
        assert not at.exception
        at.button(key="select_scenario_support-bot").click().run()
        assert not at.exception
        assert at.session_state["active_scenario_id"] == "support-bot"
        at.button(key="dm_run_sim").click().run()
        assert not at.exception
        assert at.session_state["scenarios"]["support-bot"]["kpis"]["requests"] == 2424


def test_streamlit_live_backend_mode_compatibility(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.base_url = "http://localhost:8000"
    mock_client.get_models.return_value = (
        [
            {
                "provider": "openai",
                "model_name": "gpt-4o-mini",
                "display_name": "GPT-4o Mini",
                "tier": "low",
                "capability_score": 0.62,
                "input_cost_per_1k": 0.00015,
                "output_cost_per_1k": 0.0006,
                "avg_latency_ms": 900.0,
                "max_context_tokens": 128000,
                "supports_json": True,
                "supports_reasoning": False,
                "supported_tasks": ["general"],
                "enabled": True,
                "healthy": True,
                "is_highest_tier": False,
            }
        ],
        None,
    )
    mock_client.get_summary.return_value = (
        {
            "total_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
            "escalated_requests": 1,
            "total_cost_usd": 0.001,
            "average_cost_usd": 0.001,
            "estimated_savings_usd": 0.009,
            "estimated_savings_pct": 90.0,
            "avg_latency_ms": 200.0,
            "p95_latency_ms": 200.0,
            "verification_pass_rate": 1.0,
            "escalation_rate": 1.0,
            "fallback_rate": 0.0,
            "provider_error_rate": 0.0,
            "complexity_distribution": {"simple": 1},
            "provider_distribution": {"openai": 1},
            "model_distribution": {"gpt-4o-mini": 1},
            "volume_over_time": [{"date": "2026-12-15", "count": 1}],
        },
        None,
    )
    mock_client.get_costs.return_value = (
        {
            "by_provider": [
                {"provider": "openai", "requests": 1, "actual_cost_usd": 0.001, "baseline_cost_usd": 0.01, "tokens": 60}
            ],
            "by_model": [
                {"model": "gpt-4o-mini", "requests": 1, "actual_cost_usd": 0.001, "baseline_cost_usd": 0.01, "tokens": 60}
            ],
        },
        None,
    )
    mock_client.get_quality.return_value = (
        {
            "total_verified": 1,
            "passed_count": 1,
            "failed_count": 0,
            "pass_rate": 1.0,
            "avg_quality_score": 0.91,
            "verification_status_counts": {"passed": 1},
            "top_failure_reasons": [],
        },
        None,
    )
    mock_client.get_escalations.return_value = (
        {
            "total_requests": 1,
            "escalated_count": 1,
            "escalation_rate": 1.0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
            "failed_count": 0,
            "provider_error_rate": 0.0,
            "escalations_by_target_model": {"gpt-4o": 1},
            "escalation_reasons": {"quality_threshold": 1},
            "errors_by_code": {},
        },
        None,
    )
    mock_client.get_requests.return_value = (
        [
            {
                "id": "req-live-1",
                "created_at": "2026-12-15T10:00:00Z",
                "task_type": "qa",
                "complexity": "simple",
                "selected_provider": "openai",
                "selected_model": "gpt-4o-mini",
                "status": "escalated",
                "verification_status": "passed",
                "escalated": True,
                "escalation_model": "gpt-4o",
                "fallback_used": False,
                "actual_cost_usd": 0.001,
                "latency_ms": 200.0,
            }
        ],
        None,
    )
    mock_client.get_request_detail.return_value = (
        {
            "id": "req-live-1",
            "correlation_id": "corr-1",
            "prompt_hash": "abc",
            "complexity": "simple",
            "complexity_confidence": 0.85,
            "selected_provider": "openai",
            "selected_model": "gpt-4o-mini",
            "actual_cost_usd": 0.001,
            "baseline_highest_tier_cost_usd": 0.01,
            "classifier_fallback_used": False,
            "agent_traces": [],
            "routing_events": [],
            "verification_results": [],
        },
        None,
    )
    mock_client.get_routing_config.return_value = (
        {
            "scoring_weights": {"capability": 0.4, "cost": 0.3, "latency": 0.2, "availability": 0.1},
            "verification": {"quality_threshold": 0.7},
            "escalation": {"enabled": True, "max_escalations_per_request": 1},
        },
        None,
    )
    mock_client.get_classifier_status.return_value = (
        {
            "model_loaded": True,
            "active_model_name": "random_forest",
            "version": "v1",
            "metrics": {
                "accuracy": 0.92,
                "confusion_matrix": {"labels": ["simple", "moderate"], "matrix": [[3, 0], [0, 3]]},
            },
            "comparison": {},
        },
        None,
    )
    mock_client.get_health.return_value = ({"status": "ok"}, None)
    mock_client.get_complexity_routing_metrics.return_value = (
        {
            "total_requests": 1,
            "tier_distribution": {"simple": 1},
            "model_distribution": {"ollama/llama3.2:3b": 1},
            "actual_cost_usd": 0.0,
            "baseline_cost_usd": 0.0025,
            "cost_saved_usd": 0.0025,
            "savings_pct": 100.0,
            "avg_confidence": 0.91,
            "escalation_rate": 0.0,
            "fallback_rate": 0.0,
            "confidence_histogram": [{"bin": "0.9-1.0", "count": 1}],
            "recent_requests": [{"request_id": "req-live-1", "tier": "simple", "routed_model": "ollama/llama3.2:3b"}],
        },
        None,
    )
    mock_client.preview_routing.return_value = (
        {
            "tier": "simple",
            "score": 0.12,
            "confidence": 0.92,
            "escalated": False,
            "classifier_latency_ms": 2.1,
            "routing_mode_used": "classifier",
            "target_alias": "tier-simple",
            "chosen_model": "ollama/llama3.2:3b",
            "fallback_models": ["openai/gpt-4o-mini"],
            "reason": "ml_model predicted simple",
        },
        None,
    )
    mock_client.send_completion.return_value = (
        {
            "request_id": "req-live-2",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "content": "Live response text.",
            "complexity": "simple",
            "complexity_confidence": 0.9,
            "classifier_fallback_used": False,
            "routing_reason": "Live route",
            "input_tokens": 10,
            "output_tokens": 15,
            "actual_cost_usd": 0.0001,
            "baseline_highest_tier_cost_usd": 0.001,
            "latency_ms": 150.0,
            "verification_status": "passed",
            "quality_score": 0.95,
            "escalated": False,
        },
        None,
    )

    st.cache_resource.clear()
    st.cache_data.clear()
    with (
        patch("dashboard.state.AutopilotAPIClient", return_value=mock_client),
        patch("dashboard.playground.state.STATE_FILE_PATH", tmp_path / ".playground_state.json"),
    ):
        at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["demo_enabled"] is False

        for page_path in (
            "app_pages/complexity_routing.py",
            "app_pages/playground.py",
            "app_pages/routing_config.py",
            "app_pages/escalations.py",
            "app_pages/request_log.py",
        ):
            at.switch_page(page_path).run()
            assert not at.exception


def test_probe_candidates_prefers_ipv4_and_auto_reconnects() -> None:
    assert _probe_candidates("http://localhost:8000") == [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]
    assert _probe_candidates("http://127.0.0.1:8000/") == ["http://127.0.0.1:8000"]

    client_mock = MagicMock()
    client_mock.base_url = "http://127.0.0.1:8000"
    client_mock.get_health.return_value = (None, "connection refused")
    client_mock.get_models.return_value = ([], None)
    client_mock.get_summary.return_value = ({}, None)
    client_mock.get_costs.return_value = ({}, None)
    client_mock.get_requests.return_value = ([], None)

    st.cache_resource.clear()
    st.cache_data.clear()
    with patch("dashboard.state.AutopilotAPIClient", return_value=client_mock):
        at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["demo_enabled"] is True

        # Simulate FastAPI finishing startup and user clicking Retry backend connection
        client_mock.get_health.return_value = ({"status": "ok"}, None)
        at.button(key="sidebar_retry_backend").click().run()
        assert not at.exception
        assert at.session_state["demo_enabled"] is False
        assert at.session_state["sidebar_data_source"] == "Live backend"

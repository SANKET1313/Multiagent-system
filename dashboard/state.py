"""Shared session state, cached API client, and runtime mode helpers."""

from __future__ import annotations

from copy import deepcopy
import os
from typing import Any, Optional

import streamlit as st

from dashboard.api_client import AutopilotAPIClient
from dashboard.demo_data import (
    DEFAULT_ROUTING_CONFIG,
    INITIAL_PLAYGROUND_RUNS,
    SAMPLE_PROMPTS,
    build_initial_scenarios,
)


def _probe_candidates(base_url: str) -> list[str]:
    """Return candidate URLs preferring IPv4 127.0.0.1 over Windows IPv6 localhost."""
    normalized = base_url.rstrip("/")
    if "://localhost:" in normalized or normalized.endswith("://localhost"):
        ipv4 = normalized.replace("://localhost", "://127.0.0.1", 1)
        return [ipv4, normalized]
    return [normalized]


@st.cache_resource
def get_api_client(base_url: Optional[str] = None) -> AutopilotAPIClient:
    """Return a cached REST client for the FastAPI backend."""
    return AutopilotAPIClient(base_url=base_url)


def get_active_api_client() -> AutopilotAPIClient:
    """Return the API client bound to the active or resolved backend URL."""
    resolved_url = st.session_state.get("resolved_api_url") or st.session_state.get("api_base_url")
    return get_api_client(resolved_url)


@st.cache_data(ttl="5s", show_spinner=False)
def probe_backend_health(
    base_url: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Probe FastAPI /health trying IPv4 127.0.0.1 first to avoid Windows IPv6 localhost delays."""
    last_err: Optional[str] = None
    for candidate in _probe_candidates(base_url):
        probe_client = AutopilotAPIClient(base_url=candidate, timeout=2.0)
        data, err = probe_client.get_health()
        if data and not err:
            return {**data, "_resolved_url": candidate}, None
        last_err = err
    return None, last_err


def set_demo_mode(enabled: bool, *, manual_override: Optional[bool] = None) -> None:
    """Keep demo_enabled and sidebar/demo-page widget keys synchronized."""
    st.session_state.demo_enabled = enabled
    st.session_state.sidebar_data_source = "Demo mode" if enabled else "Live backend"
    st.session_state.dm_toggle_widget = enabled
    if manual_override is not None:
        st.session_state.manual_demo_override = manual_override


def init_session_state() -> None:
    """Initialize per-session state once for all multipage views."""
    default_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    if "api_base_url" not in st.session_state:
        st.session_state.api_base_url = default_url
    if "resolved_api_url" not in st.session_state:
        st.session_state.resolved_api_url = default_url
    if "scenarios" not in st.session_state:
        st.session_state.scenarios = build_initial_scenarios()
    if "active_scenario_id" not in st.session_state:
        st.session_state.active_scenario_id = "balanced"
    if "simulation_counts" not in st.session_state:
        st.session_state.simulation_counts = {
            "balanced": 0,
            "support-bot": 0,
            "code-assistant": 0,
        }
    if "manual_demo_override" not in st.session_state:
        st.session_state.manual_demo_override = False
    if "demo_enabled" not in st.session_state:
        health_data, health_err = probe_backend_health(st.session_state.api_base_url)
        if health_data and not health_err:
            st.session_state.resolved_api_url = health_data.get("_resolved_url", default_url)
            st.session_state.demo_enabled = False
        else:
            st.session_state.demo_enabled = True
    if "sidebar_data_source" not in st.session_state:
        st.session_state.sidebar_data_source = (
            "Demo mode" if st.session_state.demo_enabled else "Live backend"
        )
    if "dm_toggle_widget" not in st.session_state:
        st.session_state.dm_toggle_widget = bool(st.session_state.demo_enabled)
    if "routing_config" not in st.session_state:
        st.session_state.routing_config = deepcopy(DEFAULT_ROUTING_CONFIG)
    if "playground_runs" not in st.session_state:
        st.session_state.playground_runs = deepcopy(INITIAL_PLAYGROUND_RUNS)
    if "active_playground_run" not in st.session_state:
        st.session_state.active_playground_run = deepcopy(INITIAL_PLAYGROUND_RUNS[0])
    if "pg_prompt_input" not in st.session_state:
        st.session_state.pg_prompt_input = SAMPLE_PROMPTS[1]["prompt"]
    if "pg_quality_floor" not in st.session_state:
        st.session_state.pg_quality_floor = 0.80
    if "pg_include_baseline" not in st.session_state:
        st.session_state.pg_include_baseline = True
    if "resolved_escalation_ids" not in st.session_state:
        st.session_state.resolved_escalation_ids = set()
    if "admin_api_key" not in st.session_state:
        st.session_state.admin_api_key = os.getenv("ADMIN_API_KEY", "")
    if "live_filters" not in st.session_state:
        st.session_state.live_filters = {}


def get_current_scenario() -> dict[str, Any]:
    """Return the currently active Demo Mode scenario dataset."""
    scenario_id = st.session_state.get("active_scenario_id", "balanced")
    return st.session_state.scenarios[scenario_id]


def tier_badge_markdown(tier: str) -> str:
    """Render a colored native Streamlit badge for Simple/Moderate/Complex tiers."""
    if tier == "Simple":
        return f":blue-badge[{tier}]"
    if tier == "Moderate":
        return f":orange-badge[{tier}]"
    return f":green-badge[{tier}]"

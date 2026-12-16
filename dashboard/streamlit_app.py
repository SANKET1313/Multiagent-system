"""Main Streamlit entrypoint integrating Live FastAPI analytics and Demo Mode pages."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import sys

# Ensure project root is importable regardless of the working directory used with `streamlit run`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from dashboard.state import (
    get_active_api_client,
    get_current_scenario,
    init_session_state,
    probe_backend_health,
    set_demo_mode,
)

st.set_page_config(
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_session_state()

health_data, health_err = probe_backend_health(st.session_state.api_base_url)
backend_online = bool(health_data and not health_err)
if backend_online and health_data:
    st.session_state.resolved_api_url = health_data.get(
        "_resolved_url", st.session_state.api_base_url
    )
    if not st.session_state.get("manual_demo_override", False) and st.session_state.demo_enabled:
        set_demo_mode(False)
elif not backend_online and not st.session_state.demo_enabled:
    set_demo_mode(True)

client = get_active_api_client()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/bar_chart:",
        default=True,
        help="Cost, latency, savings vs baseline, and model scorecard overview.",
    ),
    st.Page(
        "app_pages/complexity_routing.py",
        title="Complexity & Routing",
        icon=":material/alt_route:",
        help="Complexity tier distribution, savings vs baseline, confidence histogram, and live prompt router.",
    ),
    st.Page(
        "app_pages/playground.py",
        title="Playground",
        icon=":material/play_arrow:",
        help="Send a prompt through the router to inspect model choice, cost, and escalation.",
    ),
    st.Page(
        "app_pages/routing_config.py",
        title="Routing config",
        icon=":material/settings:",
        help="Configure tier model rules, escalation policy, and complexity thresholds.",
    ),
    st.Page(
        "app_pages/escalations.py",
        title="Escalations",
        icon=":material/notifications:",
        help="Inspect escalated requests, root causes, extra cost, and review queue.",
    ),
    st.Page(
        "app_pages/request_log.py",
        title="Request log",
        icon=":material/description:",
        help="Search, filter, export, and inspect routed request traces.",
    ),
    st.Page(
        "app_pages/demo_mode.py",
        title="Demo mode",
        icon=":material/science:",
        help="Switch scenarios, simulate traffic, or toggle Demo mode vs Live backend.",
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("### LLM Cost Autopilot")

    if backend_online:
        st.caption(f":green[:material/check_circle: FastAPI online ({st.session_state.resolved_api_url})]")
    else:
        st.caption(":orange[:material/cloud_off: FastAPI backend offline]")
        if st.button(
            "Retry backend connection",
            icon=":material/sync:",
            key="sidebar_retry_backend",
            width="stretch",
        ):
            probe_backend_health.clear()
            st.session_state.manual_demo_override = False
            st.rerun()

        conn_expander = st.expander("Backend connection help", expanded=False)
        with conn_expander:
            new_url = st.text_input(
                "FastAPI URL",
                key="api_base_url",
                help="Default is http://127.0.0.1:8000",
            )
            if new_url and new_url.rstrip("/") != st.session_state.resolved_api_url:
                st.session_state.resolved_api_url = new_url.rstrip("/")
                probe_backend_health.clear()
            if health_err:
                st.caption(f"Last check: {health_err}")
            st.caption("Start FastAPI in another terminal:")
            st.code(
                r".\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000",
                language="powershell",
            )

    def _on_sidebar_mode_change() -> None:
        choice = st.session_state.sidebar_data_source
        if choice == "Live backend":
            probe_backend_health.clear()
            fresh_data, fresh_err = probe_backend_health(st.session_state.api_base_url)
            if fresh_data and not fresh_err:
                st.session_state.resolved_api_url = fresh_data.get(
                    "_resolved_url", st.session_state.api_base_url
                )
                set_demo_mode(False, manual_override=False)
                st.session_state.sidebar_backend_warn = False
            else:
                set_demo_mode(True, manual_override=False)
                st.session_state.sidebar_backend_warn = True
        else:
            set_demo_mode(True, manual_override=True)
            st.session_state.sidebar_backend_warn = False

    st.segmented_control(
        "Data source",
        options=["Demo mode", "Live backend"],
        required=True,
        key="sidebar_data_source",
        on_change=_on_sidebar_mode_change,
    )
    if st.session_state.pop("sidebar_backend_warn", False):
        st.warning(
            "FastAPI backend is unreachable; keeping Demo mode active until the API starts.",
            icon=":material/warning:",
        )

    if st.session_state.demo_enabled:
        scenario = get_current_scenario()
        st.caption(f"Window: {scenario['window_days']} days · Scenario: {scenario['name']}")
    else:
        st.divider()
        st.markdown("**Live filters**")
        models_data, _ = client.get_models()
        model_names = ["All"] + sorted({m["model_name"] for m in (models_data or [])})
        provider_names = ["All", "openai", "anthropic", "ollama"]

        today = datetime.now(timezone.utc).date()
        use_date_filter = st.checkbox("Filter by date range", value=False, key="live_use_dates")
        start_dt = None
        end_dt = None
        if use_date_filter:
            date_range = st.date_input(
                "Date range",
                value=(today - timedelta(days=7), today),
                key="live_date_range",
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_dt = datetime.combine(date_range[0], time.min, tzinfo=timezone.utc)
                end_dt = datetime.combine(date_range[1], time.max, tzinfo=timezone.utc)

        selected_provider = st.selectbox("Provider", options=provider_names, key="live_provider")
        selected_model = st.selectbox("Model", options=model_names, key="live_model")
        selected_complexity = st.selectbox(
            "Complexity", options=["All", "simple", "moderate", "complex"], key="live_complexity"
        )
        selected_status = st.selectbox(
            "Request status", options=["All", "completed", "escalated", "failed", "pending"], key="live_status"
        )
        selected_ver = st.selectbox(
            "Verification status", options=["All", "passed", "failed", "pending", "skipped"], key="live_ver"
        )

        st.session_state.live_filters = {
            "start_date": start_dt,
            "end_date": end_dt,
            "provider": None if selected_provider == "All" else selected_provider,
            "model": None if selected_model == "All" else selected_model,
            "complexity": None if selected_complexity == "All" else selected_complexity,
            "status": None if selected_status == "All" else selected_status,
            "verification_status": None if selected_ver == "All" else selected_ver,
        }

        st.text_input(
            "Admin API key",
            type="password",
            key="admin_api_key",
            help="Used for updating routing config or retraining the classifier.",
        )

        if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
            st.rerun()

page.run()

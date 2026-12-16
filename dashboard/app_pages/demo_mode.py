"""Demo mode control panel, scenario switcher, and traffic simulation."""

from __future__ import annotations

import streamlit as st

from dashboard.demo_data import SCENARIO_ORDER, build_initial_scenarios, run_scenario_simulation
from dashboard.state import (
    get_current_scenario,
    probe_backend_health,
    set_demo_mode,
)

st.title("Demo mode", anchor=False)
st.caption("Explore Autopilot with sample data")

health_data, health_err = probe_backend_health(st.session_state.api_base_url)
backend_online = bool(health_data and not health_err)


def _on_toggle_demo() -> None:
    enabled = bool(st.session_state.dm_toggle_widget)
    set_demo_mode(enabled, manual_override=enabled)


with st.container(border=True):
    left, right = st.columns([5, 1], vertical_alignment="center")
    with left:
        is_demo = bool(st.session_state.get("demo_enabled", True))
        st.subheader("Demo mode is on" if is_demo else "Demo mode is off")
        if is_demo:
            st.caption("No live model calls are made and nothing is billed.")
        else:
            st.caption(
                "Connected to FastAPI backend."
                if backend_online
                else "Backend is unreachable — turn Demo mode on to explore sample data."
            )
    with right:
        st.toggle(
            "Toggle demo mode",
            key="dm_toggle_widget",
            on_change=_on_toggle_demo,
            label_visibility="collapsed",
        )

st.space("small")
st.subheader("Choose a scenario")

scenarios = st.session_state.scenarios
active_id = st.session_state.active_scenario_id

scenario_cols = st.columns(3, gap="medium")
for col, sid in zip(scenario_cols, SCENARIO_ORDER):
    sc = scenarios[sid]
    is_selected = sid == active_id
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{sc['name']}**")
            st.caption(sc["description"])
            st.space("stretch")
            if st.button(
                "Selected" if is_selected else "Use scenario",
                key=f"select_scenario_{sid}",
                type="primary" if is_selected else "secondary",
                width="stretch",
            ):
                st.session_state.active_scenario_id = sid
                st.rerun()

st.space("small")
current = get_current_scenario()
kpis = current["kpis"]

mix_col, summary_col = st.columns(2, gap="large")

with mix_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Traffic mix")
        for item in current["traffic_by_tier"]:
            pct = int(item["percentage"])
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(item["tier"])
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    st.caption(f"{pct}%")
            st.progress(pct / 100.0)

with summary_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Sample dataset")
        st.table(
            {
                "Requests": f"{kpis['requests']:,}",
                "Window": f"{current['window_days']} days",
                "Actual spend": f"${kpis['actual_spend']:.2f}",
                "Est. savings": f"${kpis['est_savings']:.2f}",
                "Escalation rate": f"{kpis['escalation_rate']:.1f}%",
            },
            border="horizontal",
            alt="Summary statistics for the selected demo scenario dataset",
        )

st.space("small")

with st.container(horizontal=True):
    if st.button("Run simulation", type="primary", icon=":material/play_arrow:", key="dm_run_sim"):
        next_count = st.session_state.simulation_counts[active_id] + 1
        st.session_state.simulation_counts[active_id] = next_count
        st.session_state.scenarios[active_id] = run_scenario_simulation(current, next_count)
        st.rerun()

    if st.button("Reset data", icon=":material/restart_alt:", key="dm_reset_sim"):
        fresh = build_initial_scenarios()[active_id]
        st.session_state.simulation_counts[active_id] = 0
        st.session_state.scenarios[active_id] = fresh
        st.rerun()

    if st.button("Exit demo mode", key="dm_exit_btn"):
        set_demo_mode(False, manual_override=False)
        st.switch_page("app_pages/overview.py")

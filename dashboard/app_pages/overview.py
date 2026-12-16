"""Cost and quality overview page (Demo Mode + Live Backend compatible)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    render_cost_analytics,
    render_distribution_charts,
    render_latency_chart,
    render_volume_chart,
)
from dashboard.components.kpi_cards import render_overview_kpis
from dashboard.state import get_active_api_client, get_current_scenario

demo_enabled: bool = bool(st.session_state.get("demo_enabled", True))

if demo_enabled:
    scenario = get_current_scenario()
    kpis = scenario["kpis"]

    st.title("Cost and quality overview", anchor=False)
    st.caption(
        f"Demo scenario: {scenario['name']} · {scenario['window_days']}-day window (no live model calls or billing)"
    )

    with st.grid(5, gap="medium"):
        st.metric(
            "Requests",
            f"{kpis['requests']:,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Actual spend",
            f"${kpis['actual_spend']:.2f}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Est. savings",
            f"${kpis['est_savings']:.2f}",
            f"{kpis['savings_percent']}% vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg quality",
            f"{kpis['avg_quality']:.2f}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Escalation",
            f"{kpis['escalation_rate']:.1f}%",
            border=True,
            height="stretch",
        )

    st.space("small")

    left_col, right_col = st.columns([7, 5], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Daily cost: Autopilot vs baseline")
            daily_df = pd.DataFrame(scenario["daily_costs"])
            daily_df["day"] = daily_df["day"].astype(str)
            daily_df = daily_df.rename(
                columns={"day": "Day", "autopilot": "Autopilot", "baseline": "Baseline"}
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "$%.2f"},
                    "dataset": {"source": daily_df},
                    "xAxis": {"type": "category", "name": "Day"},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "$%.2f"}},
                    "series": [
                        {
                            "type": "line",
                            "name": "Autopilot",
                            "smooth": True,
                            "showSymbol": False,
                            "lineStyle": {"width": 3, "color": "#2a7de1"},
                            "itemStyle": {"color": "#2a7de1"},
                            "encode": {"x": "Day", "y": "Autopilot"},
                        },
                        {
                            "type": "line",
                            "name": "Baseline (always top-tier)",
                            "smooth": True,
                            "showSymbol": False,
                            "lineStyle": {"width": 2, "type": "dashed", "color": "#858585"},
                            "itemStyle": {"color": "#858585"},
                            "encode": {"x": "Day", "y": "Baseline"},
                        },
                    ],
                },
                height=390,
                key="demo_daily_cost_chart",
                alt=(
                    f"Daily Autopilot spend compared with baseline over {scenario['window_days']} days, "
                    f"saving {kpis['savings_percent']} percent"
                ),
            )

    with right_col:
        with st.container(border=True):
            st.subheader("Traffic by tier")
            for item in scenario["traffic_by_tier"]:
                pct = int(item["percentage"])
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{item['tier']}**")
                    with st.container(horizontal_alignment="right"):
                        st.caption(f"{pct}%")
                st.progress(pct / 100.0)

        st.space("small")

        with st.container(border=True):
            st.subheader("Model scorecard")
            score_df = pd.DataFrame(scenario["model_scorecard"]).rename(
                columns={"model": "Model", "requests": "Reqs", "quality": "Quality"}
            )
            st.dataframe(
                score_df,
                hide_index=True,
                column_config={
                    "Model": st.column_config.TextColumn("Model"),
                    "Reqs": st.column_config.NumberColumn("Reqs", format="%d"),
                    "Quality": st.column_config.NumberColumn("Quality", format="%.2f"),
                },
                alt="Model request volume and average quality scores",
            )
else:
    client = get_active_api_client()
    filters = st.session_state.get("live_filters", {})

    st.title("Cost and quality overview", anchor=False)
    st.caption("Live telemetry from FastAPI gateway")

    with st.skeleton(height=180):
        summary, sum_err = client.get_summary(**filters)
        costs, cost_err = client.get_costs(**filters)
        requests_list, req_err = client.get_requests(limit=200, **filters)
        for err_msg in (sum_err, cost_err, req_err):
            if err_msg:
                st.warning(err_msg)
        render_overview_kpis(summary or {})

    st.space("small")
    render_volume_chart(summary or {})
    render_distribution_charts(summary or {})
    st.divider()
    render_cost_analytics(costs or {})
    render_latency_chart(requests_list or [])

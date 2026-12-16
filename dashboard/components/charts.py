"""Plotly chart components with graceful empty-data handling."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


def render_volume_chart(summary: dict[str, Any]) -> None:
    st.subheader("Request Volume Over Time")
    vol = summary.get("volume_over_time") or []
    if not vol:
        st.info("No request volume records match the current filters.")
        return
    df = pd.DataFrame(vol)
    fig = px.bar(df, x="date", y="count", labels={"date": "Date", "count": "Requests"})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch", alt="Daily request volume over time")


def render_distribution_charts(summary: dict[str, Any]) -> None:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Provider Usage")
        prov = summary.get("provider_distribution") or {}
        if not prov:
            st.info("No provider usage data.")
        else:
            df = pd.DataFrame({"provider": list(prov.keys()), "requests": list(prov.values())})
            fig = px.pie(df, names="provider", values="requests", hole=0.45)
            fig.update_layout(height=300, margin=dict(l=5, r=5, t=10, b=5))
            st.plotly_chart(fig, width="stretch", alt="Request share by provider")

    with c2:
        st.subheader("Model Usage")
        mods = summary.get("model_distribution") or {}
        if not mods:
            st.info("No model usage data.")
        else:
            df = pd.DataFrame({"model": list(mods.keys()), "requests": list(mods.values())})
            fig = px.bar(df, x="model", y="requests")
            fig.update_layout(height=300, margin=dict(l=5, r=5, t=10, b=5))
            st.plotly_chart(fig, width="stretch", alt="Request counts by selected model")

    with c3:
        st.subheader("Complexity Distribution")
        comp = summary.get("complexity_distribution") or {}
        if not comp:
            st.info("No complexity data.")
        else:
            df = pd.DataFrame({"complexity": list(comp.keys()), "requests": list(comp.values())})
            fig = px.pie(df, names="complexity", values="requests", hole=0.45)
            fig.update_layout(height=300, margin=dict(l=5, r=5, t=10, b=5))
            st.plotly_chart(fig, width="stretch", alt="Request share by prompt complexity")


def render_cost_analytics(costs: dict[str, Any]) -> None:
    st.subheader("Cost Analytics & Highest-Tier Savings")
    c1, c2 = st.columns(2)
    with c1:
        by_prov = costs.get("by_provider") or []
        if not by_prov:
            st.info("No cost data by provider.")
        else:
            df = pd.DataFrame(by_prov)
            fig = px.bar(
                df,
                x="provider",
                y=["actual_cost_usd", "baseline_cost_usd"],
                barmode="group",
                labels={"value": "USD", "variable": "Cost Type"},
            )
            fig.update_layout(height=320, margin=dict(l=5, r=5, t=15, b=5))
            st.plotly_chart(fig, width="stretch", alt="Actual vs baseline cost by provider")

    with c2:
        by_mod = costs.get("by_model") or []
        if not by_mod:
            st.info("No cost data by model.")
        else:
            df = pd.DataFrame(by_mod)
            st.dataframe(df, width="stretch", hide_index=True, alt="Cost breakdown by model")


def render_latency_chart(requests_list: list[dict[str, Any]]) -> None:
    st.subheader("Latency Distribution")
    if not requests_list:
        st.info("No request latency samples available.")
        return
    df = pd.DataFrame(
        [
            {
                "model": r.get("selected_model") or "unknown",
                "provider": r.get("selected_provider") or "unknown",
                "latency_ms": float(r.get("latency_ms") or 0.0),
                "complexity": r.get("complexity") or "unknown",
            }
            for r in requests_list
            if (r.get("latency_ms") or 0.0) > 0
        ]
    )
    if df.empty:
        st.info("No positive latency measurements yet.")
        return
    fig = px.box(df, x="model", y="latency_ms", color="provider", points="all")
    fig.update_layout(height=320, margin=dict(l=5, r=5, t=15, b=5))
    st.plotly_chart(fig, width="stretch", alt="Request latency distribution by model and provider")


def render_quality_and_escalations(
    quality: dict[str, Any], escalations: dict[str, Any]
) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Quality Verification")
        q1, q2, q3 = st.columns(3)
        q1.metric("Verified", quality.get("total_verified", 0))
        q2.metric("Pass Rate", f"{quality.get('pass_rate', 0.0) * 100:.1f}%")
        q3.metric("Avg Quality Score", f"{quality.get('avg_quality_score', 0.0):.2f}")

        status_counts = quality.get("verification_status_counts") or {}
        if status_counts:
            df_q = pd.DataFrame(
                {"status": list(status_counts.keys()), "count": list(status_counts.values())}
            )
            fig = px.bar(df_q, x="status", y="count", color="status")
            fig.update_layout(height=260, margin=dict(l=5, r=5, t=10, b=5))
            st.plotly_chart(fig, width="stretch", alt="Request verification status counts")
        else:
            st.info("No verification records yet (async verification may still be pending).")

        reasons = quality.get("top_failure_reasons") or []
        if reasons:
            st.caption("Top Verification Failure Reasons")
            st.dataframe(pd.DataFrame(reasons), width="stretch", hide_index=True, alt="Top verification failure reasons")

    with c2:
        st.subheader("Escalations, Fallbacks & Provider Failures")
        e1, e2, e3 = st.columns(3)
        e1.metric("Escalated", escalations.get("escalated_count", 0))
        e2.metric("Fallbacks", escalations.get("fallback_count", 0))
        e3.metric("Failed Reqs", escalations.get("failed_count", 0))

        err_codes = escalations.get("errors_by_code") or {}
        if err_codes:
            st.caption("Provider Failures by Error Code")
            df_err = pd.DataFrame(
                {"error_code": list(err_codes.keys()), "count": list(err_codes.values())}
            )
            st.dataframe(df_err, width="stretch", hide_index=True, alt="Provider failures by error code")
        else:
            st.success("No provider failures recorded in the selected window.")

        esc_targets = escalations.get("escalations_by_target_model") or {}
        if esc_targets:
            st.caption("Escalations by Target Model")
            df_esc = pd.DataFrame(
                {"target_model": list(esc_targets.keys()), "count": list(esc_targets.values())}
            )
            st.dataframe(df_esc, width="stretch", hide_index=True, alt="Escalations by target model")

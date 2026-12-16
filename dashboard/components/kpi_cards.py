"""KPI summary metric card components for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_overview_kpis(summary: dict[str, Any]) -> None:
    """Render top-level operational, cost, latency, and reliability KPIs."""
    row1 = st.columns(5)
    row1[0].metric("Total Requests", f"{summary.get('total_requests', 0):,}")
    row1[1].metric("Successful", f"{summary.get('successful_requests', 0):,}")
    row1[2].metric("Failed", f"{summary.get('failed_requests', 0):,}")
    row1[3].metric("Total Cost (USD)", f"${summary.get('total_cost_usd', 0.0):.5f}")
    row1[4].metric(
        "Estimated Savings",
        f"${summary.get('estimated_savings_usd', 0.0):.5f}",
        delta=f"{summary.get('estimated_savings_pct', 0.0):.1f}% vs top-tier",
    )

    row2 = st.columns(6)
    row2[0].metric("Avg Cost / Req", f"${summary.get('average_cost_usd', 0.0):.6f}")
    row2[1].metric("Avg Latency", f"{summary.get('avg_latency_ms', 0.0):.1f} ms")
    row2[2].metric("P95 Latency", f"{summary.get('p95_latency_ms', 0.0):.1f} ms")
    row2[3].metric("Verification Pass", f"{summary.get('verification_pass_rate', 0.0) * 100:.1f}%")
    row2[4].metric("Escalation Rate", f"{summary.get('escalation_rate', 0.0) * 100:.1f}%")
    row2[5].metric(
        "Fallback / Error",
        f"{summary.get('fallback_rate', 0.0) * 100:.1f}% / {summary.get('provider_error_rate', 0.0) * 100:.1f}%",
    )

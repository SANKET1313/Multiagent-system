"""Recent requests and deep request-detail inspection view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.api_client import AutopilotAPIClient


def render_requests_and_detail(
    client: AutopilotAPIClient,
    requests_list: list[dict],
) -> None:
    st.subheader("Recent Requests")
    if not requests_list:
        st.info("No requests recorded matching the current filters.")
        return

    table_rows = [
        {
            "request_id": r["id"],
            "created_at": r.get("created_at", ""),
            "task_type": r.get("task_type", ""),
            "complexity": r.get("complexity", ""),
            "provider": r.get("selected_provider") or "-",
            "model": r.get("selected_model") or "-",
            "status": r.get("status", ""),
            "verification": r.get("verification_status", ""),
            "escalated": r.get("escalated", False),
            "fallback": r.get("fallback_used", False),
            "cost_usd": round(float(r.get("actual_cost_usd") or 0.0), 6),
            "latency_ms": round(float(r.get("latency_ms") or 0.0), 1),
        }
        for r in requests_list
    ]
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        alt="Recent routed requests from backend",
    )

    st.divider()
    st.subheader("Request Detail Inspector")
    request_ids = [r["id"] for r in requests_list]
    selected_id = st.selectbox("Select Request ID to inspect", options=request_ids)
    if not selected_id:
        return

    detail, err = client.get_request_detail(selected_id)
    if err:
        st.error(err)
        return
    if not detail:
        st.warning("Request detail unavailable.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complexity", f"{detail['complexity']} ({detail['complexity_confidence']:.2f})")
    c2.metric("Model", f"{detail.get('selected_provider')}/{detail.get('selected_model')}")
    c3.metric("Actual Cost", f"${detail.get('actual_cost_usd', 0.0):.6f}")
    c4.metric("Baseline Cost", f"${detail.get('baseline_highest_tier_cost_usd', 0.0):.6f}")

    st.caption(f"Prompt Hash: `{detail.get('prompt_hash')}` | Correlation ID: `{detail.get('correlation_id')}`")

    if detail.get("classifier_fallback_used"):
        st.warning(f"Classifier fallback used: {detail.get('classifier_fallback_reason')}")

    t1, t2, t3 = st.tabs(["Agent Traces", "Routing Events", "Verification Results"])
    with t1:
        traces = detail.get("agent_traces") or []
        if traces:
            st.dataframe(pd.DataFrame(traces), width="stretch", hide_index=True, alt="Agent execution traces")
        else:
            st.info("No agent traces recorded.")
    with t2:
        events = detail.get("routing_events") or []
        if events:
            for ev in events:
                st.markdown(
                    f"**Attempt {ev['attempt_number']}** — `{ev['selected_provider']}/{ev['selected_model']}` "
                    f"(fallback={ev['is_fallback']}, escalation={ev['is_escalation']})"
                )
                st.caption(ev.get("selection_reason", ""))
        else:
            st.info("No routing events recorded.")
    with t3:
        ver_list = detail.get("verification_results") or []
        if ver_list:
            st.dataframe(pd.DataFrame(ver_list), width="stretch", hide_index=True, alt="Verification check results")
        else:
            st.info("Verification pending or skipped.")

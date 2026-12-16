"""Request log table with search, filters, CSV export, and live trace inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.demo_data import MODEL_OPTIONS
from dashboard.pages.request_inspector import render_requests_and_detail
from dashboard.state import get_active_api_client, get_current_scenario

st.title("Request log", anchor=False)
st.caption("Every routed request, newest first")

demo_enabled: bool = bool(st.session_state.get("demo_enabled", True))

if demo_enabled:
    scenario = get_current_scenario()
    rows = scenario["requests"]

    with st.container(horizontal=True, vertical_alignment="bottom"):
        search_query = st.text_input(
            "Search prompts",
            placeholder="Search prompts...",
            label_visibility="collapsed",
            key="rl_search",
        )
        tier_filter = st.selectbox(
            "Tier",
            options=["All", "Simple", "Moderate", "Complex"],
            key="rl_tier",
        )
        model_filter = st.selectbox(
            "Model",
            options=["All", *MODEL_OPTIONS],
            key="rl_model",
        )
        status_filter = st.selectbox(
            "Status",
            options=["All", "Passed", "Escalated"],
            key="rl_status",
        )

    q = search_query.strip().lower()
    filtered = [
        r
        for r in rows
        if (tier_filter == "All" or r["tier"] == tier_filter)
        and (model_filter == "All" or r["model"] == model_filter)
        and (status_filter == "All" or r["status"] == status_filter)
        and (not q or q in r["prompt"].lower())
    ]

    export_df = pd.DataFrame(
        [
            {
                "Time": r["time"],
                "Prompt": r["prompt"],
                "Tier": r["tier"],
                "Model": r["model"],
                "Cost": r["cost"],
                "Quality": r["quality"],
                "Status": r["status"],
            }
            for r in filtered
        ]
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{len(filtered):,} matching requests")
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            st.download_button(
                "Export CSV",
                data=export_df.to_csv(index=False),
                file_name=f"request-log-{scenario['id']}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="rl_export_csv",
            )

    page_size = 11
    num_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    table_slot = st.empty()

    with st.container(horizontal=True, horizontal_alignment="center"):
        page_num = st.pagination(num_pages, key="rl_page") if num_pages > 1 else 1

    start = (page_num - 1) * page_size
    page_df = export_df.iloc[start : start + page_size]

    if page_df.empty:
        table_slot.info("No requests match your filters.")
    else:
        table_slot.dataframe(
            page_df,
            hide_index=True,
            column_config={
                "Cost": st.column_config.NumberColumn("Cost", format="$%.4f"),
                "Quality": st.column_config.NumberColumn("Quality", format="%.2f"),
            },
            alt="Filtered request log showing time, prompt, tier, model, cost, quality, and status",
        )
else:
    client = get_active_api_client()
    filters = st.session_state.get("live_filters", {})
    requests_list, req_err = client.get_requests(limit=200, **filters)
    if req_err:
        st.warning(req_err)

    live_rows = requests_list or []
    search_live = st.text_input(
        "Filter by request ID or model",
        placeholder="Filter by request ID or model...",
        key="rl_live_search",
    )
    if search_live.strip():
        needle = search_live.strip().lower()
        live_rows = [
            r
            for r in live_rows
            if needle in str(r.get("id", "")).lower()
            or needle in str(r.get("selected_model", "")).lower()
        ]

    if live_rows:
        live_export = pd.DataFrame(live_rows).drop(
            columns=["agent_traces", "routing_events", "verification_results"],
            errors="ignore",
        )
        st.download_button(
            "Export CSV",
            data=live_export.to_csv(index=False),
            file_name="live-request-log.csv",
            mime="text/csv",
            icon=":material/download:",
            key="rl_live_export",
        )

    render_requests_and_detail(client, live_rows)

    if live_rows:
        st.divider()
        with st.container(border=True):
            st.subheader("Submit complexity review feedback")
            with st.form("live_feedback_form"):
                fb_id = st.selectbox(
                    "Request ID",
                    options=[r["id"] for r in live_rows],
                )
                fb_col1, fb_col2 = st.columns(2)
                corrected_label = fb_col1.selectbox(
                    "Corrected complexity",
                    options=["simple", "moderate", "complex"],
                )
                review_status = fb_col2.selectbox(
                    "Review status",
                    options=["approved", "pending", "rejected"],
                )
                notes = st.text_input("Notes (optional)")
                if st.form_submit_button("Submit feedback", type="primary"):
                    _, fb_err = client.submit_feedback(
                        str(fb_id),
                        corrected_label,
                        review_status=review_status,
                        notes=notes or None,
                    )
                    if fb_err:
                        st.error(f"Feedback submission failed: {fb_err}")
                    else:
                        st.success("Complexity review feedback recorded.")

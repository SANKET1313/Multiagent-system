"""Escalations analytics, breakdown, and human-review log page."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
import streamlit as st
from streamlit.typing import ButtonColumnClickState

from dashboard.components.charts import render_quality_and_escalations
from dashboard.demo_data import get_escalations_overview
from dashboard.state import get_active_api_client, get_current_scenario, tier_badge_markdown

st.title("Escalations", anchor=False)
st.caption(
    "Requests the router sent up to a stronger model, why it did, and which ones still need a human look."
)

demo_enabled: bool = bool(st.session_state.get("demo_enabled", True))
routing_config = st.session_state.routing_config

if demo_enabled:
    scenario = get_current_scenario()
    overview = get_escalations_overview(scenario, routing_config)
    resolved_ids: set[str] = st.session_state.resolved_escalation_ids

    effective_rows = []
    for row in overview["rows"]:
        status = "Fixed" if row["id"] in resolved_ids else row["status"]
        effective_rows.append({**row, "status": status})

    fixed_count = sum(1 for r in effective_rows if r["status"] == "Fixed")
    needs_review_count = len(effective_rows) - fixed_count
    fixed_percent = round((fixed_count / len(effective_rows)) * 100) if effective_rows else 0

    with st.grid(5, gap="medium"):
        st.metric(
            "Escalations",
            f"{overview['total_escalations']}",
            f"of {overview['total_requests']:,} requests",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Escalation rate",
            f"{overview['escalation_rate']:.1f}%",
            "Target is under 8%",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Fixed by escalating",
            f"{fixed_count}",
            f"{fixed_percent}% back above the floor",
            border=True,
            height="stretch",
        )
        st.metric(
            "Needs review",
            f"{needs_review_count}",
            "Still under the floor",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Extra cost",
            f"${overview['extra_cost']:.2f}",
            f"{overview['extra_cost_percent']}% of the ${overview['total_spend']:.2f} spend",
            delta_color="off",
            border=True,
            height="stretch",
        )

    st.space("small")

    left_col, right_col = st.columns([7, 5], gap="large")

    with left_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Escalations per day")
            st.caption(f"Day {scenario['window_days']} is today")
            daily_df = pd.DataFrame(overview["daily_counts"])
            daily_df["day"] = daily_df["day"].astype(str)
            daily_df = daily_df.rename(columns={"day": "Day", "count": "Escalations"})
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": daily_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "show": False, "max": "dataMax"},
                    "grid": {"top": 28, "bottom": 28, "left": 12, "right": 12},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Escalations",
                            "itemStyle": {"color": "#e0a42b"},
                            "label": {"show": True, "position": "top", "color": "#cccccc"},
                            "encode": {"x": "Day", "y": "Escalations"},
                        }
                    ],
                },
                height=265,
                key="esc_per_day_chart",
                alt=(
                    f"Daily escalations over the last {scenario['window_days']} days, "
                    f"totaling {overview['total_escalations']} escalations"
                ),
            )

    with right_col:
        with st.container(border=True):
            st.subheader("Why requests escalated")
            for item in overview["reasons"]:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(item["label"])
                    with st.container(horizontal_alignment="right"):
                        st.caption(f"{item['count']} ({item['percentage']}%)")
                st.progress(item["percentage"] / 100.0)

        st.space("small")

        with st.container(border=True):
            st.subheader("Where they went")
            for item in overview["where_they_went"]:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"{tier_badge_markdown(item['tier'])} {item['description']}")
                    with st.container(horizontal_alignment="right", width="content"):
                        st.markdown(f"**{item['count']}**")

    st.space("small")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Recent escalations")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                filter_labels = {
                    f"All {len(effective_rows)}": "all",
                    f"Needs review {needs_review_count}": "review",
                    f"Fixed {fixed_count}": "fixed",
                }
                selected_filter_label = st.segmented_control(
                    "Filter escalations by status",
                    options=list(filter_labels.keys()),
                    default=f"All {len(effective_rows)}",
                    required=True,
                    label_visibility="collapsed",
                    key="esc_status_filter",
                )
                active_filter = filter_labels.get(selected_filter_label or "", "all")

                if active_filter == "review":
                    filtered_rows = [r for r in effective_rows if r["status"] == "Review"]
                elif active_filter == "fixed":
                    filtered_rows = [r for r in effective_rows if r["status"] == "Fixed"]
                else:
                    filtered_rows = effective_rows

                export_df = pd.DataFrame(
                    [
                        {
                            "Time": r["time"],
                            "Request": r["id"],
                            "Prompt": r["prompt"],
                            "Tier": r["tier"],
                            "Path": r["path"],
                            "Reason": r["reason"],
                            "Quality": f"{'None' if r['quality_from'] is None else f'{r['quality_from']:.2f}'} to {r['quality_to']:.2f}",
                            "Status": r["status"],
                        }
                        for r in filtered_rows
                    ]
                )
                st.download_button(
                    "Export CSV",
                    data=export_df.to_csv(index=False),
                    file_name=f"escalations-{scenario['id']}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="esc_export_csv",
                )

        page_size = 7
        num_pages = max(1, (len(filtered_rows) + page_size - 1) // page_size)
        table_slot = st.empty()

        with st.container(horizontal=True, horizontal_alignment="center"):
            page_num = st.pagination(num_pages, key="esc_table_page") if num_pages > 1 else 1

        start = (page_num - 1) * page_size
        page_rows = filtered_rows[start : start + page_size]

        def _toggle_review() -> None:
            click: ButtonColumnClickState | None = st.session_state.get("esc_review_btn")
            if click is None:
                return
            row_idx = int(click.row)
            if 0 <= row_idx < len(page_rows):
                target_id = page_rows[row_idx]["id"]
                if target_id in st.session_state.resolved_escalation_ids:
                    st.session_state.resolved_escalation_ids.remove(target_id)
                elif page_rows[row_idx]["status"] == "Review":
                    st.session_state.resolved_escalation_ids.add(target_id)

        display_df = pd.DataFrame(
            [
                {
                    "Time": r["time"],
                    "Request": r["id"],
                    "Prompt": r["prompt"],
                    "Tier": r["tier"],
                    "Path": r["path"],
                    "Reason": r["reason"],
                    "Quality": f"{'None' if r['quality_from'] is None else f'{r['quality_from']:.2f}'} to {r['quality_to']:.2f}",
                    "Status": r["status"],
                    "Action": ":material/check_circle: Toggle review",
                }
                for r in page_rows
            ]
        )

        if display_df.empty:
            table_slot.info("No escalations match this filter.")
        else:
            table_slot.dataframe(
                display_df,
                hide_index=True,
                column_config={
                    "Action": st.column_config.ButtonColumn(
                        "Review",
                        on_click=_toggle_review,
                        key="esc_review_btn",
                    )
                },
                alt="Recent escalated requests with model path, reason, quality improvement, and review status",
            )
else:
    client = get_active_api_client()
    filters = st.session_state.get("live_filters", {})
    quality, qual_err = client.get_quality(**filters)
    escalations, esc_err = client.get_escalations(**filters)
    summary, sum_err = client.get_summary(**filters)
    requests_list, req_err = client.get_requests(limit=300, **filters)

    for err_msg in (qual_err, esc_err, sum_err, req_err):
        if err_msg:
            st.warning(err_msg)

    esc_data = escalations or {}
    qual_data = quality or {}
    sum_data = summary or {}
    esc_rows = [r for r in (requests_list or []) if r.get("escalated")]

    with st.grid(5, gap="medium"):
        st.metric(
            "Escalations",
            f"{esc_data.get('escalated_count', 0)}",
            f"of {esc_data.get('total_requests', 0):,} requests",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Escalation rate",
            f"{esc_data.get('escalation_rate', 0.0) * 100:.1f}%",
            "Target is under 8%",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Verification pass",
            f"{qual_data.get('pass_rate', 0.0) * 100:.1f}%",
            f"{qual_data.get('passed_count', 0)} passed",
            border=True,
            height="stretch",
        )
        st.metric(
            "Failed requests",
            f"{esc_data.get('failed_count', 0)}",
            f"{esc_data.get('fallback_count', 0)} fallbacks",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total spend",
            f"${sum_data.get('total_cost_usd', 0.0):.4f}",
            f"Saved ${sum_data.get('estimated_savings_usd', 0.0):.4f}",
            border=True,
            height="stretch",
        )

    st.space("small")
    render_quality_and_escalations(qual_data, esc_data)

    st.space("small")
    with st.container(border=True):
        st.subheader("Recent escalated requests")
        if not esc_rows:
            st.info("No escalated requests recorded in the selected window.")
        else:
            by_day: dict[str, int] = defaultdict(int)
            for row in esc_rows:
                day = str(row.get("created_at", ""))[:10] or "unknown"
                by_day[day] += 1
            live_esc_df = pd.DataFrame(
                [
                    {
                        "Request": r["id"],
                        "Created": str(r.get("created_at", ""))[:19],
                        "Complexity": r.get("complexity", ""),
                        "Selected Model": r.get("selected_model") or "-",
                        "Escalation Model": r.get("escalation_model") or "-",
                        "Verification": r.get("verification_status", ""),
                        "Cost (USD)": float(r.get("actual_cost_usd") or 0.0),
                    }
                    for r in esc_rows
                ]
            )
            st.download_button(
                "Export CSV",
                data=live_esc_df.to_csv(index=False),
                file_name="live-escalations.csv",
                mime="text/csv",
                icon=":material/download:",
                key="live_esc_export",
            )
            st.dataframe(
                live_esc_df,
                hide_index=True,
                alt="Live escalated requests from FastAPI backend",
            )

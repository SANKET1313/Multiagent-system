"""Routing rules, escalation policy, classifier thresholds, and model catalog page."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.demo_data import (
    CLASSIFIER_OPTIONS,
    MODEL_CATALOG,
    MODEL_OPTIONS,
    TIER_ORDER,
    compute_tier_split,
    get_model_roles,
)
from dashboard.state import get_active_api_client, get_current_scenario, tier_badge_markdown

demo_enabled: bool = bool(st.session_state.get("demo_enabled", True))
scenario = get_current_scenario()

def _sync_rc_widget_keys(cfg: dict[str, Any]) -> None:
    """Push routing config values into widget session-state keys cleanly."""
    for tier in TIER_ORDER:
        rule = cfg["tier_rules"][tier]
        st.session_state[f"rc_primary_{tier}"] = rule["primary_model"]
        st.session_state[f"rc_esc_{tier}"] = rule["escalation_model"]
        st.session_state[f"rc_floor_{tier}"] = float(rule["quality_floor"])
        st.session_state[f"rc_max_cost_{tier}"] = float(rule["max_cost_per_request"])
        st.session_state[f"rc_active_{tier}"] = bool(rule["active"])

    ep = cfg["escalation_policy"]
    st.session_state["rc_ep_below_floor"] = bool(ep["escalate_below_floor"])
    st.session_state["rc_ep_retry"] = bool(ep["retry_on_errors"])
    st.session_state["rc_ep_low_conf"] = bool(ep["escalate_low_confidence"])
    st.session_state["rc_ep_notify"] = bool(ep["notify_unresolved"])
    st.session_state["rc_ep_steps"] = int(ep["max_escalation_steps"])

    cls_cfg = cfg["classifier"]
    st.session_state["rc_cls_mode"] = cls_cfg["mode"]
    st.session_state["rc_cls_mod_thresh"] = float(cls_cfg["moderate_threshold"])
    st.session_state["rc_cls_comp_thresh"] = float(cls_cfg["complex_threshold"])


if "rc_draft" not in st.session_state:
    st.session_state.rc_draft = deepcopy(st.session_state.routing_config)
if "rc_primary_Simple" not in st.session_state:
    _sync_rc_widget_keys(st.session_state.rc_draft)
if "rc_saved_notice" not in st.session_state:
    st.session_state.rc_saved_notice = False


def _on_discard_changes() -> None:
    reset_cfg = deepcopy(st.session_state.routing_config)
    st.session_state.rc_draft = reset_cfg
    st.session_state.rc_saved_notice = False
    _sync_rc_widget_keys(reset_cfg)


def _on_save_changes() -> None:
    st.session_state.routing_config = deepcopy(st.session_state.rc_draft)
    st.session_state.rc_saved_notice = True


draft: dict[str, Any] = st.session_state.rc_draft
is_dirty = draft != st.session_state.routing_config

with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Routing config", anchor=False)
        st.caption(
            "Choose which model handles each complexity tier and when a response is sent up to a stronger one."
        )
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        if st.session_state.rc_saved_notice and not is_dirty:
            st.markdown(":green[:material/check_circle: Saved]")
        st.button(
            "Discard changes",
            disabled=not is_dirty,
            on_click=_on_discard_changes,
            key="rc_discard_btn",
        )
        st.button(
            "Save routing rules",
            type="primary",
            icon=":material/save:",
            on_click=_on_save_changes,
            key="rc_save_btn",
        )

base_split = {
    item["tier"]: int(item["percentage"])
    for item in scenario["traffic_by_tier"]
}
split = compute_tier_split(
    draft["classifier"]["moderate_threshold"],
    draft["classifier"]["complex_threshold"],
    base_split,
)

with st.container(border=True):
    st.subheader("Tier rules")
    st.caption(
        "Each request is classified, sent to the primary model, scored, then moved to the escalation model if the score is under the floor."
    )

    esc_options = ["None", *MODEL_OPTIONS]

    for tier in TIER_ORDER:
        rule = draft["tier_rules"][tier]
        cols = st.columns([1.2, 1.0, 2.0, 2.0, 1.3, 1.4, 1.0], vertical_alignment="center")

        with cols[0]:
            st.markdown(tier_badge_markdown(tier))
        with cols[1]:
            st.markdown(f"**{split[tier]}%** share")
        with cols[2]:
            primary_choice = st.selectbox(
                f"{tier} primary model",
                options=MODEL_OPTIONS,
                key=f"rc_primary_{tier}",
                label_visibility="collapsed",
            )
            rule["primary_model"] = primary_choice
        with cols[3]:
            esc_choice = st.selectbox(
                f"{tier} escalation model",
                options=esc_options,
                format_func=lambda v: "None (top tier)" if v == "None" else v,
                key=f"rc_esc_{tier}",
                label_visibility="collapsed",
            )
            rule["escalation_model"] = esc_choice
        with cols[4]:
            rule["quality_floor"] = float(
                st.number_input(
                    f"{tier} quality floor",
                    min_value=0.50,
                    max_value=0.99,
                    step=0.01,
                    format="%.2f",
                    key=f"rc_floor_{tier}",
                    label_visibility="collapsed",
                )
            )
        with cols[5]:
            rule["max_cost_per_request"] = float(
                st.number_input(
                    f"{tier} max cost per request",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.001,
                    format="%.3f",
                    key=f"rc_max_cost_{tier}",
                    label_visibility="collapsed",
                )
            )
        with cols[6]:
            rule["active"] = st.toggle(
                f"{tier} active",
                key=f"rc_active_{tier}",
            )

st.space("small")

policy_col, cls_col = st.columns(2, gap="large")

with policy_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Escalation policy")
        ep = draft["escalation_policy"]

        ep["escalate_below_floor"] = st.toggle(
            "Escalate when quality is below the floor",
            help="Re-run on the escalation model and keep the better answer",
            key="rc_ep_below_floor",
        )
        st.caption("Re-run on the escalation model and keep the better answer")

        ep["retry_on_errors"] = st.toggle(
            "Retry on provider errors and timeouts",
            help="Fall back to the next model after 8 seconds without a reply",
            key="rc_ep_retry",
        )
        st.caption("Fall back to the next model after 8 seconds without a reply")

        ep["escalate_low_confidence"] = st.toggle(
            "Escalate on low classifier confidence",
            help="When the tier guess is under 0.60, start one tier higher",
            key="rc_ep_low_conf",
        )
        st.caption("When the tier guess is under 0.60, start one tier higher")

        ep["notify_unresolved"] = st.toggle(
            "Notify me about unresolved escalations",
            help="Flag requests that are still under the floor after escalating",
            key="rc_ep_notify",
        )
        st.caption("Flag requests that are still under the floor after escalating")

        ep["max_escalation_steps"] = int(
            st.selectbox(
                "Maximum escalation steps",
                options=[1, 2, 3],
                key="rc_ep_steps",
            )
        )

with cls_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Complexity classifier")
        cls_cfg = draft["classifier"]

        cls_cfg["mode"] = st.selectbox(
            "Classifier",
            options=CLASSIFIER_OPTIONS,
            key="rc_cls_mode",
        )

        mod_val = st.slider(
            "Moderate starts at complexity score",
            min_value=0.10,
            max_value=0.65,
            step=0.01,
            key="rc_cls_mod_thresh",
        )
        comp_val = st.slider(
            "Complex starts at complexity score",
            min_value=0.40,
            max_value=0.95,
            step=0.01,
            key="rc_cls_comp_thresh",
        )
        if mod_val >= comp_val - 0.05:
            comp_val = min(0.95, round(mod_val + 0.05, 2))
        cls_cfg["moderate_threshold"] = round(mod_val, 2)
        cls_cfg["complex_threshold"] = round(comp_val, 2)

        st.caption(f"Resulting split on the last {scenario['window_days']} days")
        split_df = pd.DataFrame(
            [
                {
                    "Label": "Traffic split",
                    "Simple": split["Simple"],
                    "Moderate": split["Moderate"],
                    "Complex": split["Complex"],
                }
            ]
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "legend": {"bottom": 0},
                "grid": {"top": 10, "bottom": 32, "left": 8, "right": 8},
                "dataset": {"source": split_df},
                "xAxis": {"type": "value", "max": 100, "show": False},
                "yAxis": {"type": "category", "show": False},
                "series": [
                    {
                        "type": "bar",
                        "name": f"Simple {split['Simple']}%",
                        "stack": "total",
                        "barWidth": 18,
                        "itemStyle": {"color": "#2a7de1"},
                        "encode": {"x": "Simple", "y": "Label"},
                    },
                    {
                        "type": "bar",
                        "name": f"Moderate {split['Moderate']}%",
                        "stack": "total",
                        "barWidth": 18,
                        "itemStyle": {"color": "#f37330"},
                        "encode": {"x": "Moderate", "y": "Label"},
                    },
                    {
                        "type": "bar",
                        "name": f"Complex {split['Complex']}%",
                        "stack": "total",
                        "barWidth": 18,
                        "itemStyle": {"color": "#00b894"},
                        "encode": {"x": "Complex", "y": "Label"},
                    },
                ],
            },
            height=90,
            key="rc_split_chart",
            alt=(
                f"Projected tier split: {split['Simple']}% Simple, "
                f"{split['Moderate']}% Moderate, {split['Complex']}% Complex"
            ),
        )

st.space("small")

with st.container(border=True):
    st.subheader("Model catalog")
    catalog_rows = [
        {
            "Model": item["model"],
            "Provider": item["provider"],
            "Input per 1M tokens": item["input_per_1m"],
            "Output per 1M tokens": item["output_per_1m"],
            "Avg quality": item["avg_quality"],
            "Role": get_model_roles(item["model"], draft["tier_rules"]),
        }
        for item in MODEL_CATALOG
    ]
    st.dataframe(
        pd.DataFrame(catalog_rows),
        hide_index=True,
        column_config={
            "Input per 1M tokens": st.column_config.NumberColumn("Input per 1M tokens", format="$%.2f"),
            "Output per 1M tokens": st.column_config.NumberColumn("Output per 1M tokens", format="$%.2f"),
            "Avg quality": st.column_config.NumberColumn("Avg quality", format="%.2f"),
            "Role": st.column_config.MultiselectColumn(
                "Role",
                options=[
                    "Simple primary",
                    "Moderate primary",
                    "Complex primary",
                    "Simple primary, baseline",
                    "Moderate primary, baseline",
                    "Complex primary, baseline",
                    "Baseline",
                    "Spare",
                ],
                color="auto",
            ),
        },
        alt="Model catalog pricing, average quality, and assigned routing roles",
    )

if not demo_enabled:
    st.space("small")
    with st.container(border=True):
        st.subheader("Live backend YAML routing configuration (`config/routing.yaml`)")
        client = get_active_api_client()
        live_cfg, cfg_err = client.get_routing_config()
        live_models, mod_err = client.get_models()

        if cfg_err:
            st.warning(f"Could not fetch live routing config: {cfg_err}")
        elif live_cfg:
            with st.form("live_routing_form"):
                c1, c2, c3, c4 = st.columns(4)
                w_cap = c1.number_input(
                    "Capability weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(live_cfg["scoring_weights"]["capability"]),
                    step=0.05,
                )
                w_cost = c2.number_input(
                    "Cost weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(live_cfg["scoring_weights"]["cost"]),
                    step=0.05,
                )
                w_lat = c3.number_input(
                    "Latency weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(live_cfg["scoring_weights"]["latency"]),
                    step=0.05,
                )
                w_avail = c4.number_input(
                    "Availability weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(live_cfg["scoring_weights"]["availability"]),
                    step=0.05,
                )

                v1, v2, v3 = st.columns(3)
                q_thresh = v1.slider(
                    "Backend verification quality threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(live_cfg["verification"]["quality_threshold"]),
                    step=0.01,
                )
                esc_enabled = v2.toggle(
                    "Backend escalation enabled",
                    value=bool(live_cfg["escalation"]["enabled"]),
                )
                max_esc = v3.number_input(
                    "Backend max escalations/req",
                    min_value=0,
                    max_value=5,
                    value=int(live_cfg["escalation"]["max_escalations_per_request"]),
                    step=1,
                )

                save_live = st.form_submit_button("Push config to FastAPI backend", type="primary")
                if save_live:
                    updated_payload = deepcopy(live_cfg)
                    updated_payload["scoring_weights"] = {
                        "capability": w_cap,
                        "cost": w_cost,
                        "latency": w_lat,
                        "availability": w_avail,
                    }
                    updated_payload["verification"]["quality_threshold"] = q_thresh
                    updated_payload["escalation"]["enabled"] = esc_enabled
                    updated_payload["escalation"]["max_escalations_per_request"] = int(max_esc)
                    admin_key = st.session_state.get("admin_api_key", "")
                    _, save_err = client.update_routing_config(
                        updated_payload,
                        admin_api_key=admin_key,
                        persist=True,
                    )
                    if save_err:
                        st.error(
                            f"Failed to update backend routing config: {save_err}. "
                            "Provide a valid Admin API Key in the sidebar.",
                            icon=":material/error:",
                        )
                    else:
                        st.success("Backend routing configuration updated.", icon=":material/check_circle:")

        if mod_err:
            st.warning(f"Could not fetch live model registry: {mod_err}")
        elif live_models:
            st.caption("Live backend model registry (`/api/v1/models`)")
            st.dataframe(
                pd.DataFrame(live_models),
                hide_index=True,
                alt="Registered models from the FastAPI backend",
            )

"""Complexity & Routing analytics dashboard and live prompt routing simulator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.demo_data import MODEL_CATALOG, get_escalations_overview
from dashboard.state import get_active_api_client, get_current_scenario, tier_badge_markdown


@st.cache_resource
def _get_local_tier_router():
    """Load local TF-IDF classifier and LiteLLM YAML routing config for offline/demo previews."""
    from classifier.model import ComplexityClassifier
    from router.config import load_litellm_routing_config
    from router.litellm_router import TierRouter

    cfg = load_litellm_routing_config(Path("config/routing.yaml"))
    clf = ComplexityClassifier(confidence_threshold=cfg.confidence_threshold)
    return TierRouter(config=cfg, classifier=clf)


def _compute_demo_complexity_routing(scenario: dict[str, Any], routing_config: dict[str, Any]) -> dict[str, Any]:
    """Derive Complexity & Routing analytics deterministically from active demo scenario."""
    requests = scenario["requests"]
    kpis = scenario["kpis"]
    total = len(requests)

    tier_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    confidences: list[float] = []

    strongest = max(MODEL_CATALOG, key=lambda m: float(m["output_per_1m"]))
    actual_cost_sum = 0.0
    baseline_cost_sum = 0.0
    fallback_count = 0

    for idx, req in enumerate(requests):
        raw_tier = str(req.get("tier", "Simple")).strip().lower()
        tier_key = "medium" if raw_tier == "moderate" else raw_tier
        tier_counts[tier_key] += 1
        model_counts[str(req.get("model", "unknown"))] += 1

        cost = float(req.get("cost", 0.0) or 0.0)
        actual_cost_sum += cost
        if tier_key == "simple":
            base_c = 0.0028
        elif tier_key == "medium":
            base_c = max(cost * 5.0, float(strongest["output_per_1m"]) * 0.0003)
        else:
            base_c = max(cost, 0.009)
        baseline_cost_sum += base_c

        qual = float(req.get("quality", 0.85) or 0.85)
        if req.get("status") == "Escalated":
            conf = round(max(0.35, min(0.59, 0.42 + (idx % 17) * 0.01)), 3)
            if idx % 3 == 0:
                fallback_count += 1
        else:
            conf = round(max(0.62, min(0.99, qual + ((idx % 7) - 3) * 0.025)), 3)
        confidences.append(conf)

    # Align top-line savings with scenario KPI totals so Overview and Complexity & Routing match.
    actual_total = round(float(kpis["actual_spend"]), 4)
    est_savings = round(float(kpis["est_savings"]), 4)
    baseline_total = round(actual_total + est_savings, 4)
    savings_pct = float(kpis["savings_percent"])

    esc_overview = get_escalations_overview(scenario, routing_config)
    esc_count = int(esc_overview["total_escalations"])
    esc_rate = round(esc_count / total, 4) if total else 0.0
    fb_rate = round(fallback_count / total, 4) if total else 0.0

    bins = []
    for i in range(10):
        lo, hi = i * 0.1, (i + 1) * 0.1
        cnt = (
            sum(1 for c in confidences if lo <= c <= 1.0)
            if hi >= 1.0
            else sum(1 for c in confidences if lo <= c < hi)
        )
        bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt})

    recent = []
    for r in requests[:50]:
        t = str(r.get("tier", "Simple")).strip().lower()
        t_norm = "medium" if t == "moderate" else t
        recent.append(
            {
                "request_id": r["id"],
                "tier": t_norm,
                "routed_model": r["model"],
                "confidence": 0.54 if r["status"] == "Escalated" else round(min(0.98, float(r["quality"]) + 0.05), 3),
                "fallback_used": r["status"] == "Escalated",
                "escalated": r["status"] == "Escalated",
                "cost_usd": round(float(r["cost"]), 5),
                "status": r["status"],
            }
        )

    return {
        "total_requests": total,
        "tier_distribution": dict(tier_counts),
        "model_distribution": dict(model_counts),
        "actual_cost_usd": actual_total,
        "baseline_cost_usd": baseline_total,
        "cost_saved_usd": est_savings,
        "savings_pct": savings_pct,
        "avg_confidence": round(sum(confidences) / total, 4) if total else 0.0,
        "escalation_count": esc_count,
        "escalation_rate": esc_rate,
        "fallback_count": fallback_count,
        "fallback_rate": fb_rate,
        "confidence_histogram": bins,
        "recent_requests": recent,
    }


def _normalize_live_metrics(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or "total_requests" not in payload:
        return None
    return payload


st.title("Complexity & Routing", anchor=False)
st.caption(
    "Difficulty classification split, model routing, baseline cost savings, confidence calibration, and fallback health."
)

demo_enabled: bool = bool(st.session_state.get("demo_enabled", True))
client = get_active_api_client()

metrics_data: dict[str, Any] | None = None
source_label = "Demo scenario"

if not demo_enabled:
    filters = st.session_state.get("live_filters", {})
    raw_cr, err_cr = client.get_complexity_routing_metrics(**filters)
    metrics_data = _normalize_live_metrics(raw_cr)
    if metrics_data is not None and not err_cr:
        source_label = "Live SQLite backend"
    else:
        raw_summary, err_sum = client.get_summary(**filters)
        if isinstance(raw_summary, dict) and not err_sum:
            comp_dist = raw_summary.get("complexity_distribution") or {}
            tier_dist = {
                ("medium" if k == "moderate" else k): v for k, v in comp_dist.items()
            }
            actual_c = float(raw_summary.get("total_cost_usd") or 0.0)
            saved_c = float(raw_summary.get("estimated_savings_usd") or 0.0)
            metrics_data = {
                "total_requests": int(raw_summary.get("total_requests") or 0),
                "tier_distribution": tier_dist,
                "model_distribution": raw_summary.get("model_distribution") or {},
                "actual_cost_usd": actual_c,
                "baseline_cost_usd": round(actual_c + saved_c, 6),
                "cost_saved_usd": saved_c,
                "savings_pct": float(raw_summary.get("estimated_savings_pct") or 0.0),
                "avg_confidence": 0.85,
                "escalation_rate": float(raw_summary.get("escalation_rate") or 0.0),
                "fallback_rate": float(raw_summary.get("fallback_rate") or 0.0),
                "confidence_histogram": [],
                "recent_requests": [],
            }
            source_label = "Live backend summary"
        elif err_cr:
            st.warning(f"Unable to load live Complexity & Routing metrics ({err_cr}); showing demo snapshot.")

if metrics_data is None:
    scenario = get_current_scenario()
    metrics_data = _compute_demo_complexity_routing(scenario, st.session_state.routing_config)
    source_label = f"Demo scenario ({scenario['name']})"

st.caption(f"Data source: {source_label}")

total_reqs = int(metrics_data.get("total_requests") or 0)
cost_saved = float(metrics_data.get("cost_saved_usd") or 0.0)
savings_pct = float(metrics_data.get("savings_pct") or 0.0)
actual_spend = float(metrics_data.get("actual_cost_usd") or 0.0)
baseline_spend = float(metrics_data.get("baseline_cost_usd") or 0.0)
avg_conf = float(metrics_data.get("avg_confidence") or 0.0)
esc_rate_pct = float(metrics_data.get("escalation_rate") or 0.0) * 100.0
fb_rate_pct = float(metrics_data.get("fallback_rate") or 0.0) * 100.0

with st.grid(5, gap="medium"):
    st.metric("Routed requests", f"{total_reqs:,}", border=True, height="stretch")
    st.metric(
        "Cost saved vs baseline",
        f"${cost_saved:.4f}" if cost_saved < 1.0 else f"${cost_saved:.2f}",
        f"{savings_pct:.1f}% saved",
        border=True,
        height="stretch",
    )
    st.metric(
        "Spend / Baseline",
        f"${actual_spend:.4f}" if actual_spend < 1.0 else f"${actual_spend:.2f}",
        f"vs ${baseline_spend:.4f}" if baseline_spend < 1.0 else f"vs ${baseline_spend:.2f}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric("Avg confidence", f"{avg_conf * 100:.1f}%", border=True, height="stretch")
    st.metric(
        "Escalation / Fallback",
        f"{esc_rate_pct:.1f}% / {fb_rate_pct:.1f}%",
        border=True,
        height="stretch",
    )

st.space("small")

# Row 1: Tier distribution + Model usage
row1_left, row1_right = st.columns([6, 6], gap="large")

with row1_left:
    with st.container(border=True):
        st.subheader("Tier distribution")
        tier_dist: dict[str, int] = metrics_data.get("tier_distribution") or {}
        if not tier_dist:
            st.info("No tier classification records yet. Send prompts to `/v1/chat/completions` to populate.")
        else:
            ordered_tiers = ["simple", "medium", "complex"]
            tier_rows = [
                {"Tier": t.capitalize(), "Requests": int(tier_dist.get(t, 0))}
                for t in ordered_tiers
                if int(tier_dist.get(t, 0)) > 0
            ]
            for extra_k, extra_v in tier_dist.items():
                if extra_k not in ordered_tiers and int(extra_v) > 0:
                    tier_rows.append({"Tier": str(extra_k).capitalize(), "Requests": int(extra_v)})
            tier_df = pd.DataFrame(tier_rows)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": tier_df},
                    "color": ["#2a7de1", "#c95d22", "#169c65"],
                    "series": [
                        {
                            "type": "pie",
                            "name": "Requests",
                            "radius": ["45%", "72%"],
                            "label": {"formatter": "{b}: {c} ({d}%)"},
                            "encode": {"itemName": "Tier", "value": "Requests"},
                        }
                    ],
                },
                height=300,
                alt="Prompt complexity tier distribution across simple, medium, and complex requests",
            )

with row1_right:
    with st.container(border=True):
        st.subheader("Model usage")
        model_dist: dict[str, int] = metrics_data.get("model_distribution") or {}
        if not model_dist:
            st.info("No routed model records yet.")
        else:
            model_df = pd.DataFrame(
                [{"Model": str(k), "Requests": int(v)} for k, v in model_dist.items()]
            ).sort_values("Requests", ascending=False)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": "4%", "right": "4%", "bottom": "18%", "containLabel": True},
                    "dataset": {"source": model_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                    "yAxis": {"type": "value", "name": "Requests"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Requests",
                            "itemStyle": {"color": "#7c6cf0", "borderRadius": [6, 6, 0, 0]},
                            "encode": {"x": "Model", "y": "Requests"},
                        }
                    ],
                },
                height=300,
                alt="Request counts handled by each concrete LLM model",
            )

# Row 2: Classifier confidence histogram + Cost vs always-strongest baseline
row2_left, row2_right = st.columns([6, 6], gap="large")

with row2_left:
    with st.container(border=True):
        st.subheader("Classifier confidence histogram")
        hist_rows = metrics_data.get("confidence_histogram") or []
        if not hist_rows:
            st.info("No confidence histogram samples available yet.")
        else:
            hist_df = pd.DataFrame(
                [{"Bin": str(row["bin"]), "Count": int(row["count"])} for row in hist_rows]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": hist_df},
                    "xAxis": {"type": "category", "name": "Confidence bin"},
                    "yAxis": {"type": "value", "name": "Requests"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Requests",
                            "itemStyle": {"color": "#2a7de1", "borderRadius": [4, 4, 0, 0]},
                            "encode": {"x": "Bin", "y": "Count"},
                        }
                    ],
                },
                height=290,
                alt="Histogram of prompt complexity classifier confidence scores",
            )

with row2_right:
    with st.container(border=True):
        st.subheader("Spend vs always-strongest baseline")
        cost_df = pd.DataFrame(
            [
                {"Strategy": "Routed (Autopilot)", "USD": round(actual_spend, 6)},
                {"Strategy": "Always strongest baseline", "USD": round(baseline_spend, 6)},
            ]
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "$%.5f"},
                "dataset": {"source": cost_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "$%.3f"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Total Cost (USD)",
                        "barWidth": "45%",
                        "itemStyle": {"color": "#169c65", "borderRadius": [6, 6, 0, 0]},
                        "encode": {"x": "Strategy", "y": "USD"},
                    }
                ],
            },
            height=290,
            alt="Actual routed spend compared against always-strongest model baseline cost",
        )

st.space("small")

# Interactive "Try a prompt" live routing inspector
with st.container(border=True):
    st.subheader("Try a prompt")
    st.caption(
        "Test how the Complexity Classifier + Tier Router classifies a prompt, picks a model alias, and explains the routing decision."
    )

    try_prompt = st.text_area(
        "Prompt to inspect",
        value="Design a distributed rate limiter in Python with Redis and prove its fairness under contention.",
        height=100,
        key="cr_try_prompt",
    )
    opt_c1, opt_c2, opt_c3 = st.columns([2, 2, 2], gap="medium")
    with opt_c1:
        max_cost_choice = st.selectbox(
            "max_cost_tier constraint",
            options=["None", "1 (simple)", "2 (medium)", "3 (complex)"],
            key="cr_try_max_cost",
        )
    with opt_c2:
        mode_choice = st.selectbox(
            "Routing mode",
            options=["classifier", "litellm_auto"],
            key="cr_try_mode",
        )
    with opt_c3:
        st.space("small")
        run_preview = st.button(
            "Predict tier & route",
            type="primary",
            icon=":material/alt_route:",
            width="stretch",
            key="cr_try_submit",
        )

    if run_preview or "cr_last_preview" not in st.session_state:
        cap_val = None if max_cost_choice == "None" else int(max_cost_choice.split(" ", 1)[0])
        clean_prompt = try_prompt.strip() or "What is 2 + 2?"
        preview_payload = {
            "prompt": clean_prompt,
            "max_cost_tier": cap_val,
            "routing_mode": mode_choice,
        }
        preview_res: dict[str, Any] | None = None
        if not demo_enabled:
            api_preview, api_err = client.preview_routing(preview_payload)
            if isinstance(api_preview, dict) and "tier" in api_preview and not api_err:
                preview_res = api_preview
        if preview_res is None:
            local_router = _get_local_tier_router()
            dec = local_router.classify_and_select(
                prompt=clean_prompt,
                max_cost_tier=cap_val,
                mode_override=mode_choice,
            )
            preview_res = {
                "tier": dec.tier,
                "score": dec.score,
                "confidence": dec.confidence,
                "escalated": dec.escalated,
                "classifier_latency_ms": dec.classifier_latency_ms,
                "routing_mode_used": dec.routing_mode_used,
                "target_alias": dec.selection.target_alias,
                "chosen_model": dec.selection.primary_model,
                "fallback_models": dec.selection.fallback_models,
                "reason": dec.reason,
                "features": dec.features,
            }
        st.session_state["cr_last_preview"] = preview_res

    last_preview: dict[str, Any] | None = st.session_state.get("cr_last_preview")
    if isinstance(last_preview, dict):
        p_tier = str(last_preview["tier"])
        st.markdown(f"**Predicted tier:** {tier_badge_markdown(p_tier)}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chosen model", str(last_preview["chosen_model"]))
        m2.metric("Tier alias", str(last_preview["target_alias"]))
        m3.metric("Confidence", f"{float(last_preview['confidence']) * 100:.1f}%")
        m4.metric(
            "Complexity score",
            f"{float(last_preview['score']):.2f}",
            f"{float(last_preview.get('classifier_latency_ms', 0.0)):.2f} ms",
        )
        st.info(f"**Reason:** {last_preview['reason']}")
        fb_list = last_preview.get("fallback_models") or []
        if fb_list:
            st.caption(f"Fallback chain: {' -> '.join(fb_list)}")

recent_rows = metrics_data.get("recent_requests") or []
if recent_rows:
    with st.container(border=True):
        st.subheader("Recent routed requests")
        recent_df = pd.DataFrame(recent_rows)
        st.dataframe(
            recent_df,
            width="stretch",
            hide_index=True,
            alt="Recent routed requests with tier, model, confidence, fallback flag, and cost metrics",
        )

st.space("small")

# Playground 4-Tier Prompt Complexity & Intelligent Routing Analytics (prompt_execution_logs)
with st.container(border=True):
    st.subheader("Playground 4-tier complexity & cost analytics")
    st.caption(
        "Tracks SIMPLE, MEDIUM, COMPLEX, and REASONING prompts from the Playground, separating pre-call estimated cost from actual provider usage cost."
    )

    pg_analytics: dict[str, Any] | None = None
    pg_source = "Live SQLite (prompt_execution_logs)"
    if not demo_enabled and callable(getattr(client, "get_playground_analytics", None)):
        pg_res = client.get_playground_analytics()
        if isinstance(pg_res, tuple) and len(pg_res) == 2:
            raw_pg, err_pg = pg_res
            if isinstance(raw_pg, dict) and "total_classified_prompts" in raw_pg and not err_pg:
                pg_analytics = raw_pg

    if pg_analytics is None:
        pg_source = "Local Playground session telemetry"
        session_runs: list[dict[str, Any]] = list(st.session_state.get("pg_session_analytics") or [])
        s_comp: Counter[str] = Counter({"SIMPLE": 0, "MEDIUM": 0, "COMPLEX": 0, "REASONING": 0})
        s_models: Counter[str] = Counter()
        s_providers: dict[str, dict[str, Any]] = {}
        in_sum = 0
        out_sum = 0
        est_sum = 0.0
        act_sum = 0.0
        lat_vals: list[float] = []
        fb_cnt = 0
        clf_fail = 0
        for run in session_runs:
            cat = str(run.get("complexity_level") or "MEDIUM").upper()
            s_comp[cat] = s_comp.get(cat, 0) + 1
            mdl = str(run.get("selected_model") or "unknown")
            prv = str(run.get("provider") or "unknown").lower()
            s_models[mdl] += 1
            pb = s_providers.setdefault(
                prv,
                {
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "actual_cost_usd": 0.0,
                },
            )
            ri = int(run.get("input_tokens") or 0)
            ro = int(run.get("output_tokens") or 0)
            re_c = float(run.get("estimated_cost") or 0.0)
            ra_c = float(run.get("actual_cost") or 0.0)
            pb["requests"] += 1
            pb["input_tokens"] += ri
            pb["output_tokens"] += ro
            pb["estimated_cost_usd"] = round(pb["estimated_cost_usd"] + re_c, 8)
            pb["actual_cost_usd"] = round(pb["actual_cost_usd"] + ra_c, 8)
            in_sum += ri
            out_sum += ro
            est_sum += re_c
            act_sum += ra_c
            if float(run.get("execution_time_ms") or 0.0) > 0:
                lat_vals.append(float(run["execution_time_ms"]))
            if run.get("fallback_used"):
                fb_cnt += 1
            if run.get("classification_failed"):
                clf_fail += 1
        n_runs = len(session_runs)
        pg_analytics = {
            "total_classified_prompts": n_runs,
            "complexity_distribution": dict(s_comp),
            "model_selection_frequency": dict(s_models),
            "provider_usage": s_providers,
            "total_input_tokens": in_sum,
            "total_output_tokens": out_sum,
            "total_estimated_cost_usd": round(est_sum, 8),
            "total_actual_cost_usd": round(act_sum, 8),
            "avg_execution_time_ms": round(sum(lat_vals) / len(lat_vals), 2) if lat_vals else 0.0,
            "fallback_frequency": round(fb_cnt / n_runs, 4) if n_runs else 0.0,
            "classification_failure_count": clf_fail,
            "routing_failure_count": 0,
        }

    st.caption(f"Playground telemetry source: {pg_source}")
    pg_total = int(pg_analytics.get("total_classified_prompts") or 0)
    with st.grid(6, gap="small"):
        st.metric("Classified prompts", f"{pg_total:,}", border=True, height="stretch")
        st.metric(
            "Input / Output tokens",
            f"{int(pg_analytics.get('total_input_tokens') or 0):,} / {int(pg_analytics.get('total_output_tokens') or 0):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Estimated cost",
            f"${float(pg_analytics.get('total_estimated_cost_usd') or 0.0):.5f}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Actual cost",
            f"${float(pg_analytics.get('total_actual_cost_usd') or 0.0):.5f}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg latency / Fallback",
            f"{float(pg_analytics.get('avg_execution_time_ms') or 0.0):.0f} ms · {float(pg_analytics.get('fallback_frequency') or 0.0) * 100:.1f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "Clf / Route failures",
            f"{int(pg_analytics.get('classification_failure_count') or 0)} / {int(pg_analytics.get('routing_failure_count') or 0)}",
            border=True,
            height="stretch",
        )

    pg_c1, pg_c2 = st.columns([6, 6], gap="large")
    with pg_c1:
        comp_map = pg_analytics.get("complexity_distribution") or {}
        model_freq = pg_analytics.get("model_selection_frequency") or {}
        comp_rows = [
            {
                "Complexity": cat,
                "Prompts": int(comp_map.get(cat, 0)),
                "Share": (
                    f"{(int(comp_map.get(cat, 0)) / pg_total * 100):.1f}%"
                    if pg_total
                    else "0.0%"
                ),
            }
            for cat in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")
        ]
        st.dataframe(
            pd.DataFrame(comp_rows),
            width="stretch",
            hide_index=True,
            alt="Playground prompt distribution across SIMPLE, MEDIUM, COMPLEX, and REASONING categories",
        )
        if model_freq:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Selected model": mdl, "Selections": int(cnt)}
                        for mdl, cnt in sorted(model_freq.items(), key=lambda x: -x[1])
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Model selection frequency across Playground executions",
            )

    with pg_c2:
        prov_map = pg_analytics.get("provider_usage") or {}
        if prov_map:
            prov_df = pd.DataFrame(
                [
                    {
                        "Provider": str(p).upper(),
                        "Requests": int(info.get("requests", 0)),
                        "Input tokens": int(info.get("input_tokens", 0)),
                        "Output tokens": int(info.get("output_tokens", 0)),
                        "Est. cost ($)": round(float(info.get("estimated_cost_usd", 0.0)), 6),
                        "Actual cost ($)": round(float(info.get("actual_cost_usd", 0.0)), 6),
                    }
                    for p, info in prov_map.items()
                ]
            )
            st.dataframe(
                prov_df,
                width="stretch",
                hide_index=True,
                alt="Provider usage showing requests, tokens, estimated cost, and actual cost",
            )
        else:
            st.info("Submit prompts in the Playground with Auto Routing enabled to populate 4-tier execution logs.")

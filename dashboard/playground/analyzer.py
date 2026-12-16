"""Prompt Complexity Analyzer UI component for the Streamlit Playground."""

from __future__ import annotations

import html
from typing import Any, Mapping

import streamlit as st

COMPLEXITY_VISUALS: dict[str, dict[str, str]] = {
    "SIMPLE": {
        "label": "SIMPLE",
        "tag": "Economical / Fast",
        "description": "Basic questions, definitions and straightforward tasks",
        "accent": "#38bdf8",
        "bg": "rgba(56, 189, 248, 0.14)",
        "border": "rgba(56, 189, 248, 0.45)",
        "icon": "⚡",
    },
    "MEDIUM": {
        "label": "MEDIUM",
        "tag": "Balanced",
        "description": "Explanations, moderate coding and standard analysis",
        "accent": "#fbbf24",
        "bg": "rgba(251, 191, 36, 0.14)",
        "border": "rgba(251, 191, 36, 0.45)",
        "icon": "⚖️",
    },
    "COMPLEX": {
        "label": "COMPLEX",
        "tag": "Advanced",
        "description": "Multi-step tasks, advanced programming and technical analysis",
        "accent": "#a78bfa",
        "bg": "rgba(167, 139, 250, 0.16)",
        "border": "rgba(167, 139, 250, 0.48)",
        "icon": "🧩",
    },
    "REASONING": {
        "label": "REASONING",
        "tag": "High-Reasoning",
        "description": "Difficult logical problems, advanced reasoning and complex problem-solving",
        "accent": "#34d399",
        "bg": "rgba(52, 211, 153, 0.14)",
        "border": "rgba(52, 211, 153, 0.45)",
        "icon": "🧠",
    },
}


def format_usd(value: float | None) -> str:
    if value is None:
        return "—"
    amt = float(value)
    if amt == 0.0:
        return "$0.0000"
    if amt < 0.01:
        return f"${amt:.6f}"
    return f"${amt:.4f}"


def build_analyzer_card_html(analysis: Mapping[str, Any]) -> str:
    """Render accessible, high-contrast HTML summary card for Prompt Complexity Analyzer."""
    cls_block = analysis.get("classification") or {}
    complexity = str(
        analysis.get("complexity_level") or cls_block.get("complexity") or "MEDIUM"
    ).upper()
    vis = COMPLEXITY_VISUALS.get(complexity, COMPLEXITY_VISUALS["MEDIUM"])

    confidence = float(
        analysis.get("classification_confidence")
        if analysis.get("classification_confidence") is not None
        else cls_block.get("confidence", 0.0)
    )
    selected_model = str(analysis.get("selected_model") or "unknown")
    provider = str(analysis.get("provider") or "unknown").upper()
    auto_routed = bool(analysis.get("auto_routed", True))
    exec_status = str(analysis.get("execution_status") or "completed").lower()
    fallback_used = bool(analysis.get("fallback_used", False))
    fallback_reason = str(analysis.get("fallback_reason") or "").strip()
    cls_failed = bool(analysis.get("classification_failed", False))

    in_tokens = analysis.get("input_tokens")
    out_tokens = analysis.get("output_tokens")
    est_cost = analysis.get("estimated_cost")
    act_cost = analysis.get("actual_cost")
    exec_ms = analysis.get("execution_time_ms")
    routing_reason = str(analysis.get("routing_reason") or cls_block.get("reason") or "").strip()

    factors = cls_block.get("factors") or {}
    factor_pills: list[str] = []
    if factors:
        factor_pairs = [
            ("Reasoning", factors.get("reasoning")),
            ("Tech", factors.get("technical_difficulty")),
            ("Tasks", factors.get("task_count")),
            ("Context", factors.get("context_requirement")),
        ]
        for k, v in factor_pairs:
            if v is not None:
                factor_pills.append(
                    f'<span class="pg-an-factor">{html.escape(k)}: <strong>{html.escape(str(v))}</strong></span>'
                )

    status_badge = ""
    if exec_status == "failed":
        status_badge = '<span class="pg-an-status pg-an-status-err">Execution failed</span>'
    elif fallback_used:
        status_badge = '<span class="pg-an-status pg-an-status-warn">Fallback routed</span>'
    elif cls_failed:
        status_badge = '<span class="pg-an-status pg-an-status-warn">Classifier fallback</span>'

    mode_label = "Auto Routing" if auto_routed else "Manual Model"
    tokens_text = (
        f"{int(in_tokens or 0):,} in / {int(out_tokens or 0):,} out"
        if in_tokens is not None or out_tokens is not None
        else "Pending"
    )
    est_cost_str = format_usd(float(est_cost)) if est_cost is not None else "—"
    act_cost_str = (
        format_usd(float(act_cost))
        if act_cost is not None and exec_status != "failed"
        else ("—" if exec_status == "failed" else est_cost_str)
    )
    time_str = f"{float(exec_ms):.0f} ms" if exec_ms is not None else "—"

    fallback_html = ""
    if fallback_used and fallback_reason:
        fallback_html = (
            f'<div class="pg-an-note">Fallback reason: {html.escape(fallback_reason)}</div>'
        )
    reason_html = ""
    if routing_reason:
        reason_html = f'<div class="pg-an-reason">{html.escape(routing_reason)}</div>'

    factors_html = (
        f'<div class="pg-an-factors">{"".join(factor_pills)}</div>' if factor_pills else ""
    )

    return f"""
<div class="pg-analyzer-card" role="region" aria-label="Prompt Complexity Analyzer results"
     style="border-left: 3px solid {vis['accent']};">
  <div class="pg-an-top">
    <div class="pg-an-badge"
         style="color: {vis['accent']}; background: {vis['bg']}; border: 1px solid {vis['border']};"
         title="{html.escape(vis['description'])}">
      <span>{vis['icon']}</span>
      <span>{html.escape(vis['label'])}</span>
      <span class="pg-an-conf">· {confidence * 100:.0f}%</span>
    </div>
    <span class="pg-an-mode">{html.escape(mode_label)}</span>
    {status_badge}
    <span class="pg-an-model">Model: <code>{html.escape(selected_model)}</code> ({html.escape(provider)})</span>
  </div>
  <div class="pg-an-metrics">
    <div class="pg-an-metric"><span>Est. cost</span><strong>{html.escape(est_cost_str)}</strong></div>
    <div class="pg-an-metric"><span>Actual tokens</span><strong>{html.escape(tokens_text)}</strong></div>
    <div class="pg-an-metric"><span>Actual cost</span><strong>{html.escape(act_cost_str)}</strong></div>
    <div class="pg-an-metric"><span>Latency</span><strong>{html.escape(time_str)}</strong></div>
  </div>
  {factors_html}
  {reason_html}
  {fallback_html}
</div>
""".strip()


def render_prompt_complexity_analyzer(
    analysis: Mapping[str, Any] | None,
    *,
    show_empty_state: bool = False,
) -> None:
    """Render the Prompt Complexity Analyzer panel inside the Playground workspace."""
    if not analysis:
        if show_empty_state:
            st.caption(
                "Prompt Complexity Analyzer ready — prompts are classified into SIMPLE, MEDIUM, "
                "COMPLEX, or REASONING before model routing and execution."
            )
        return
    st.markdown(build_analyzer_card_html(analysis), unsafe_allow_html=True)

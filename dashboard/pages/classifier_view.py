"""Classifier performance and benchmark comparison view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import AutopilotAPIClient


def render_classifier_performance(client: AutopilotAPIClient) -> None:
    st.subheader("Prompt Complexity Classifier Performance")
    status_data, err = client.get_classifier_status()
    if err:
        st.error(err)
        return
    if not status_data:
        st.info("No classifier status available.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Loaded", "Yes" if status_data.get("model_loaded") else "Fallback Only")
    c2.metric("Active Model", str(status_data.get("active_model_name") or "none"))
    c3.metric("Version", str(status_data.get("version") or "-"))
    metrics = status_data.get("metrics") or {}
    c4.metric("Validation Accuracy", f"{metrics.get('accuracy', 0.0) * 100:.1f}%")

    comparison = status_data.get("comparison") or {}
    if comparison:
        st.markdown("#### Model Comparison (Logistic Regression vs Random Forest)")
        comp_rows = []
        for model_name, info in comparison.items():
            val = info.get("validation_metrics", {})
            comp_rows.append(
                {
                    "model": model_name,
                    "cv_macro_f1": info.get("cv_macro_f1", 0.0),
                    "accuracy": val.get("accuracy", 0.0),
                    "macro_f1": val.get("macro_f1", 0.0),
                    "weighted_f1": val.get("weighted_f1", 0.0),
                }
            )
        st.dataframe(
            pd.DataFrame(comp_rows),
            width="stretch",
            hide_index=True,
            alt="Classifier model comparison metrics",
        )

    cm_info = metrics.get("confusion_matrix") or {}
    if cm_info.get("matrix") and cm_info.get("labels"):
        st.markdown("#### Validation Confusion Matrix")
        labels = cm_info["labels"]
        fig = px.imshow(
            cm_info["matrix"],
            x=labels,
            y=labels,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        )
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch", alt="Classifier validation confusion matrix")

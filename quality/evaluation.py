"""Clearly sourced, preliminary model evaluation summary supplied with the checkpoint."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st


def render_quality_evaluation() -> None:
    st.warning(
        "Preliminary proof-of-concept evaluation on a self-generated 40-image dataset. "
        "These values are not industrial validation and must not be interpreted as production performance.",
        icon="⚠️",
    )
    left, right = st.columns([1.2, 1], gap="large")
    with left, st.container(border=True):
        st.markdown("**Repeated grouped cross-validation · mean ± standard deviation**")
        cv = pd.DataFrame([
            {"Metric": "ROC-AUC", "Mean": 0.808, "Std dev": 0.018},
            {"Metric": "PR-AUC", "Mean": 0.895, "Std dev": 0.014},
            {"Metric": "NOT OK recall", "Mean": 0.625, "Std dev": 0.042},
            {"Metric": "NOT OK precision", "Mean": 0.937, "Std dev": 0.004},
            {"Metric": "OK recall", "Mean": 0.938, "Std dev": 0.000},
            {"Metric": "Accuracy", "Mean": 0.750, "Std dev": 0.025},
        ])
        st.dataframe(cv, hide_index=True, use_container_width=True, column_config={
            "Mean": st.column_config.NumberColumn(format="%.1%"),
            "Std dev": st.column_config.NumberColumn(format="± %.1%"),
        })
        st.caption("Pooled out-of-fold: ROC-AUC 0.818 · PR-AUC 0.901. These pooled values are reported separately from repeated-fold averages.")
    with right, st.container(border=True):
        st.markdown("**Operating threshold comparison**")
        st.caption("Rows use the supplied out-of-fold confusion counts (TN, FP, FN, TP).")
        thresholds = pd.DataFrame([
            {"Preset": "Balanced / Default", "NOT OK threshold": 0.50, "NOT OK recall": 0.625, "NOT OK precision": 0.938, "OK recall": 0.938, "Accuracy": 0.750, "TN": 15, "FP": 1, "FN": 9, "TP": 15},
            {"Preset": "High Defect Detection", "NOT OK threshold": 0.0397, "NOT OK recall": 0.958, "NOT OK precision": 0.639, "OK recall": 0.188, "Accuracy": 0.650, "TN": 3, "FP": 13, "FN": 1, "TP": 23},
        ])
        st.dataframe(thresholds, hide_index=True, use_container_width=True, column_config={
            "NOT OK threshold": st.column_config.NumberColumn(format="%.2%"),
            "NOT OK recall": st.column_config.NumberColumn(format="%.1%"),
            "NOT OK precision": st.column_config.NumberColumn(format="%.1%"),
            "OK recall": st.column_config.NumberColumn(format="%.1%"),
            "Accuracy": st.column_config.NumberColumn(format="%.1%"),
        })
        comparison = thresholds.melt(
            id_vars="Preset",
            value_vars=["NOT OK recall", "NOT OK precision", "OK recall", "Accuracy"],
            var_name="Metric",
            value_name="Score",
        )
        chart = alt.Chart(comparison).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Metric:N", sort=["NOT OK recall", "NOT OK precision", "OK recall", "Accuracy"], axis=alt.Axis(labelAngle=-18, title=None)),
            xOffset="Preset:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", title=None)),
            color=alt.Color("Preset:N", scale=alt.Scale(domain=["Balanced / Default", "High Defect Detection"], range=["#5789f5", "#ed9b46"]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["Preset:N", "Metric:N", alt.Tooltip("Score:Q", format=".1%")],
        ).properties(height=220)
        st.altair_chart(chart, use_container_width=True)
        st.info("High Defect Detection prioritizes catching NOT OK samples; its supplied results show many more false rejections. Confirm the tradeoff with production owners before use.", icon="ℹ️")
    st.caption("Source: quality-model task report and checkpoint metadata. The application does not recompute these evaluation values from production history.")

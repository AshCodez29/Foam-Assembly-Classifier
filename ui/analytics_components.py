"""Reusable KPI, chart, and system-monitoring UI components."""

from __future__ import annotations

from collections.abc import Callable

import altair as alt
import pandas as pd
import streamlit as st

from ui.components import render_placeholder, render_status


def render_kpi(label: str, value: str | int, detail: str) -> None:
    """Render a compact production KPI card."""
    st.metric(label, value, help=detail)


def _period_bucket(timestamp: pd.Series, period: str) -> pd.Series:
    frequencies = {"Daily": "D", "Monthly": "M", "Yearly": "Y"}
    local_time = pd.to_datetime(timestamp, errors="coerce", utc=True).dt.tz_localize(None)
    return local_time.dt.to_period(frequencies.get(period, "D")).dt.start_time


def _base_chart(data: pd.DataFrame, height: int = 220) -> alt.Chart:
    return alt.Chart(data).properties(height=height).configure_view(stroke=None).configure_axis(
        labelColor="#92939e",
        titleColor="#92939e",
        gridColor="#292a31",
        domainColor="#393a42",
        tickColor="#393a42",
    )


def build_inspection_volume_chart(records: pd.DataFrame, period: str) -> alt.Chart:
    data = records.dropna(subset=["timestamp"]).copy()
    data["period"] = _period_bucket(data["timestamp"], period)
    grouped = data.groupby("period", as_index=False).size().rename(columns={"size": "inspections"})
    return _base_chart(grouped).mark_line(color="#8067ff", strokeWidth=2.5, point=True).encode(
        x=alt.X("period:T", title=None),
        y=alt.Y("inspections:Q", title="Inspections", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("period:T", title="Period"), alt.Tooltip("inspections:Q", title="Inspections")],
    )


def build_quality_distribution_chart(records: pd.DataFrame) -> alt.Chart:
    grouped = records.dropna(subset=["quality_result"]).groupby("quality_result", as_index=False).size()
    return _base_chart(grouped, 220).mark_arc(innerRadius=62, cornerRadius=4).encode(
        theta=alt.Theta("size:Q"),
        color=alt.Color("quality_result:N", title=None, scale=alt.Scale(
            domain=["OK", "NOT OK"], range=["#00bd8b", "#f05d70"]
        )),
        tooltip=[alt.Tooltip("quality_result:N", title="Quality"), alt.Tooltip("size:Q", title="Components")],
    )


def build_component_distribution_chart(records: pd.DataFrame) -> alt.Chart:
    grouped = records.dropna(subset=["component_prediction"]).groupby("component_prediction", as_index=False).size()
    return _base_chart(grouped, 220).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("component_prediction:N", title=None, sort=["LH", "RH"]),
        y=alt.Y("size:Q", title="Components", scale=alt.Scale(zero=True)),
        color=alt.Color("component_prediction:N", legend=None, scale=alt.Scale(
            domain=["LH", "RH"], range=["#8067ff", "#4ea2ff"]
        )),
        tooltip=[alt.Tooltip("component_prediction:N", title="Class"), alt.Tooltip("size:Q", title="Components")],
    )


def build_rejection_trend_chart(records: pd.DataFrame, period: str) -> alt.Chart:
    data = records.dropna(subset=["timestamp"]).copy()
    data["period"] = _period_bucket(data["timestamp"], period)
    data["rejections"] = data["quality_result"].eq("NOT OK").astype(int)
    rejections = data.groupby("period", as_index=False)["rejections"].sum()
    rejections = rejections.rename(columns={"rejections": "count"}).assign(measure="rejections")
    defects = data.dropna(subset=["defect_count"]).copy()
    defects["defect_count"] = pd.to_numeric(defects["defect_count"], errors="coerce")
    defects = defects.groupby("period", as_index=False)["defect_count"].sum()
    defects = defects.rename(columns={"defect_count": "count"}).assign(measure="defects")
    long = pd.concat([rejections, defects], ignore_index=True)
    return _base_chart(long).mark_line(strokeWidth=2.2, point=True).encode(
        x=alt.X("period:T", title=None),
        y=alt.Y("count:Q", title="Count", scale=alt.Scale(zero=True)),
        color=alt.Color("measure:N", title=None, scale=alt.Scale(
            domain=["rejections", "defects"], range=["#f05d70", "#efad4e"]
        )),
        tooltip=[alt.Tooltip("period:T", title="Period"), alt.Tooltip("measure:N", title="Measure"), alt.Tooltip("count:Q", title="Count")],
    )


def build_inference_time_chart(records: pd.DataFrame, period: str) -> alt.Chart:
    data = records.dropna(subset=["timestamp", "inference_time_ms"]).copy()
    data["period"] = _period_bucket(data["timestamp"], period)
    grouped = data.groupby("period", as_index=False)["inference_time_ms"].mean()
    return _base_chart(grouped).mark_line(color="#4ea2ff", strokeWidth=2.5, point=True).encode(
        x=alt.X("period:T", title=None),
        y=alt.Y("inference_time_ms:Q", title="Milliseconds", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("period:T", title="Period"), alt.Tooltip("inference_time_ms:Q", title="Average ms", format=".1f")],
    )


def build_camera_distribution_chart(records: pd.DataFrame) -> alt.Chart:
    grouped = records.dropna(subset=["camera"]).groupby("camera", as_index=False).size()
    return _base_chart(grouped, 220).mark_bar(cornerRadiusEnd=4, color="#8067ff").encode(
        y=alt.Y("camera:N", title=None, sort="-x"),
        x=alt.X("size:Q", title="Components", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("camera:N", title="Camera"), alt.Tooltip("size:Q", title="Components")],
    )


def render_chart_card(
    title: str,
    description: str,
    records: pd.DataFrame,
    chart_builder: Callable[[], alt.Chart],
    empty_message: str,
    *,
    height: int = 220,
) -> None:
    """Render a chart in a consistent card, with explicit no-record state."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(description)
        if records.empty:
            render_placeholder("No inspection data", empty_message, height)
        else:
            st.altair_chart(chart_builder(), use_container_width=True)


def render_monitor_card(title: str, detail: str, status: str = "PENDING") -> None:
    """Render a labeled system component state without asserting live health."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(detail)
        render_status(status, "pending")

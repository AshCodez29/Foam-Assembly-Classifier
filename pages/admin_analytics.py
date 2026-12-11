"""SQLite-backed production and test inspection analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from inspection.analytics_data import (
    RECORD_DTYPES,
    filter_inspection_records,
    load_inspection_records,
    summarize_inspections,
)
from inspection.database import InspectionDatabaseError
from model.component_service import component_model_status
from quality.service import quality_model_status
from quality.evaluation import render_quality_evaluation
from ui.analytics_components import (
    build_camera_distribution_chart,
    build_component_distribution_chart,
    build_inference_time_chart,
    build_inspection_volume_chart,
    build_quality_distribution_chart,
    build_rejection_trend_chart,
    render_chart_card,
    render_kpi,
    render_monitor_card,
)
from ui.components import render_header


database_error: str | None = None
try:
    records = load_inspection_records()
except InspectionDatabaseError as exc:
    records = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in RECORD_DTYPES.items()})
    database_error = str(exc)

render_header(
    "Production monitoring",
    "Admin Analytics",
    "Production and Test inspection records, verified classifications, model latency, and status trends.",
    "DB ERROR" if database_error else ("DATA AVAILABLE" if not records.empty else "NO RECORDS"),
    "neutral" if database_error or records.empty else "ready",
)
if database_error:
    st.error(f"Inspection database is unavailable: {database_error}")
elif records.empty:
    st.caption("No inspection records yet · production and test totals are zero; model outcomes are unavailable.")

with st.container(border=True):
    st.markdown("**Inspection filters**")
    filter_row_one = st.columns([1.4, 1, 1, 1])
    with filter_row_one[0]:
        selected_date_range = st.date_input(
            "Date range", value=(), format="YYYY-MM-DD", key="analytics_date_range",
            help="Choose a start and end date. Leave blank to include all dates.",
        )
    with filter_row_one[1]:
        selected_camera = st.selectbox("Camera", ["All cameras", "Camera 1", "Camera 2"], key="analytics_camera")
    with filter_row_one[2]:
        selected_quality = st.selectbox("Quality result", ["All results", "OK", "NOT OK"], key="analytics_quality")
    with filter_row_one[3]:
        selected_component = st.selectbox("LH/RH result", ["All classes", "LH", "RH"], key="analytics_component")

    filter_row_two = st.columns([1, 1, 1.4, 1])
    with filter_row_two[0]:
        selected_source = st.selectbox(
            "Inspection source", ["All sources", "Production", "Test upload"], index=0,
            key="analytics_source", help="Test uploads are never included in Production totals.",
        )
    source_for_batches = records
    if selected_source != "All sources":
        source_for_batches = records.loc[records["inspection_source"].eq(selected_source).fillna(False)]
    batch_values = sorted(source_for_batches["batch_id"].dropna().astype(str).unique().tolist())
    with filter_row_two[1]:
        selected_batch = st.selectbox("Batch ID", ["All batches", *batch_values], key="analytics_batch")
    with filter_row_two[2]:
        selected_period = st.segmented_control("Trend interval", ["Daily", "Monthly", "Yearly"], default="Monthly", key="analytics_period")
    with filter_row_two[3]:
        selected_component_id = st.text_input("Component ID", key="analytics_component_id")

normalized_date_range: tuple[date, ...]
if isinstance(selected_date_range, tuple):
    normalized_date_range = tuple(value for value in selected_date_range if isinstance(value, date))
elif isinstance(selected_date_range, date):
    normalized_date_range = (selected_date_range,)
else:
    normalized_date_range = ()

filter_args = {
    "date_range": normalized_date_range,
    "camera": selected_camera,
    "quality_result": selected_quality,
    "component_prediction": selected_component,
    "batch_id": selected_batch,
    "component_id": selected_component_id,
}
source_totals_records = filter_inspection_records(records, **filter_args, inspection_source="All sources")
filtered_records = filter_inspection_records(records, **filter_args, inspection_source=selected_source)
metrics = summarize_inspections(filtered_records)
source_metrics = summarize_inspections(source_totals_records)

if selected_source == "Production":
    st.caption("Production view · Test uploads are excluded from all filtered metrics and charts.")
elif selected_source == "Test upload":
    st.caption("Test view · these records remain separately labeled and excluded from Production totals.")
else:
    st.caption("All sources selected · Production and Test inspections are counted separately in the KPI cards.")

export_col, _ = st.columns([1, 5])
with export_col:
    st.download_button(
        "Export report", data=filtered_records.to_csv(index=False),
        file_name="foam_inspection_analytics.csv", mime="text/csv",
        disabled=filtered_records.empty, width="stretch",
    )

quality_count_detail = (
    "Recorded Camera 2 outcomes only; pending images are not counted as OK."
    if metrics["quality_available"]
    else "Unavailable: no OK / NOT OK predictions have been recorded yet."
)
verification_detail = (
    "Only verified records with an actual LH/RH ground-truth label are included."
    if metrics["verified_accuracy"] is not None
    else "Unavailable: no verified component predictions have an actual ground-truth label."
)

st.markdown('<div class="section-label">Inspection KPIs</div>', unsafe_allow_html=True)
kpi_rows = [
    [
        ("Production inspections", source_metrics["production_inspections"], "Production category only; Test records are excluded."),
        ("Test inspections", source_metrics["test_inspections"], "Test uploads are tracked separately from Production."),
        ("Inspections matching filters", metrics["total_inspections"], "Unique inspection IDs after the selected filters."),
        ("OK components", metrics["ok_count"] if metrics["ok_count"] is not None else "—", quality_count_detail),
    ],
    [
        ("NOT OK components", metrics["not_ok_count"] if metrics["not_ok_count"] is not None else "—", quality_count_detail),
        ("LH components", metrics["lh_count"], "Recorded Camera 1 LH predictions."),
        ("RH components", metrics["rh_count"], "Recorded Camera 1 RH predictions."),
        ("Verified correct predictions", metrics["verified_correct_count"] if metrics["verified_correct_count"] is not None else "—", verification_detail),
    ],
    [
        ("Verified incorrect predictions", metrics["verified_incorrect_count"] if metrics["verified_incorrect_count"] is not None else "—", verification_detail),
        ("Verified prediction accuracy", f"{metrics['verified_accuracy']:.1%}" if metrics["verified_accuracy"] is not None else "—", verification_detail),
        ("Avg Camera 1 inference", f"{metrics['average_camera1_inference_ms']:.1f} ms" if metrics["average_camera1_inference_ms"] is not None else "—", "Mean of recorded Camera 1 LH/RH-model inference times."),
        ("Avg Camera 2 inference", f"{metrics['average_camera2_inference_ms']:.1f} ms" if metrics["average_camera2_inference_ms"] is not None else "—", "Mean of recorded Camera 2 quality-model inference times."),
    ],
    [
        ("Rejected inspections", metrics["reject_count"], "Records with a final REJECT decision."),
        ("Inspections on HOLD", metrics["hold_count"], "Pending, uncertain, or failed workflow records."),
    ],
]
for row in kpi_rows:
    metric_columns = st.columns(len(row))
    for column, (label, value, detail) in zip(metric_columns, row):
        with column:
            render_kpi(label, value, detail)

st.markdown('<div class="section-label">Inspection trends</div>', unsafe_allow_html=True)
has_timestamp = filtered_records["timestamp"].notna().any()
has_quality = metrics["quality_available"]
has_components = filtered_records["component_prediction"].notna().any()
has_inference = filtered_records[["camera1_inference_time_ms", "camera2_inference_time_ms"]].notna().any().any()
has_camera_events = filtered_records[["camera1_inspected", "camera2_inspected"]].fillna(False).any().any()
chart_rows = [
    [
        ("Inspections over time", "Unique inspections by selected interval and source.", lambda: build_inspection_volume_chart(filtered_records, selected_period or "Monthly"), "No timestamped inspections are available for this selection.", has_timestamp),
        ("OK vs NOT OK distribution", "Only recorded Camera 2 predictions are included.", lambda: build_quality_distribution_chart(filtered_records), "No quality predictions are available for this selection.", has_quality),
    ],
    [
        ("LH vs RH distribution", "Recorded Camera 1 predictions.", lambda: build_component_distribution_chart(filtered_records), "No LH/RH predictions are available for this selection.", has_components),
        ("REJECT and HOLD trends", "Recorded final decisions by selected interval.", lambda: build_rejection_trend_chart(filtered_records, selected_period or "Monthly"), "No timestamped workflow decisions are available.", has_timestamp),
    ],
    [
        ("Camera inference time", "Separate average latency series for Camera 1 and Camera 2.", lambda: build_inference_time_chart(filtered_records, selected_period or "Monthly"), "Inference-time metrics are unavailable until a model result is recorded.", has_inference),
        ("Camera-wise inspection distribution", "Counts Camera 1 and Camera 2 station visits independently.", lambda: build_camera_distribution_chart(filtered_records), "No camera station visits are recorded for this selection.", has_camera_events),
    ],
]
for row in chart_rows:
    chart_columns = st.columns(2)
    for column, (title, description, builder, empty_message, available) in zip(chart_columns, row):
        with column:
            render_chart_card(title, description, filtered_records, builder, empty_message, available=bool(available))

st.markdown('<div class="section-label">Inspection history</div>', unsafe_allow_html=True)
history = filtered_records.rename(columns={
    "inspection_id": "Inspection ID",
    "component_id": "Component ID",
    "timestamp": "Timestamp",
    "image_name": "Image name",
    "quality_result": "Quality result",
    "camera2_confidence": "Camera 2 confidence",
    "component_prediction": "LH/RH prediction",
    "camera1_confidence": "Camera 1 confidence",
    "camera1_inference_time_ms": "Camera 1 inference (ms)",
    "camera2_inference_time_ms": "Camera 2 inference (ms)",
    "final_status": "Final status",
    "inspection_source": "Source",
    "batch_id": "Batch ID",
    "verification_status": "Verification",
})[[
    "Inspection ID", "Component ID", "Timestamp", "Image name", "Source", "Batch ID",
    "Quality result", "Camera 2 confidence", "LH/RH prediction", "Camera 1 confidence",
    "Camera 1 inference (ms)", "Camera 2 inference (ms)", "Final status", "Verification",
]]
if history.empty:
    st.caption("No inspection records match the selected filters.")
st.dataframe(
    history, width="stretch", hide_index=True,
    column_config={
        "Timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
        "Camera 1 confidence": st.column_config.NumberColumn("Camera 1 confidence", format="percent"),
        "Camera 2 confidence": st.column_config.NumberColumn("Camera 2 confidence", format="percent"),
        "Camera 1 inference (ms)": st.column_config.NumberColumn("Camera 1 inference (ms)", format="%.1f ms"),
        "Camera 2 inference (ms)": st.column_config.NumberColumn("Camera 2 inference (ms)", format="%.1f ms"),
    },
)

st.markdown('<div class="section-label">System monitoring</div>', unsafe_allow_html=True)
camera1_count = int(filtered_records["camera1_inspected"].fillna(False).sum())
camera2_count = int(filtered_records["camera2_inspected"].fillna(False).sum())
monitor_columns = st.columns(4)
monitor_items = [
    ("Camera 1 · LH/RH station", f"{camera1_count} station visits in the filtered records.", "RECORDED" if camera1_count else "NO DATA"),
    ("Camera 2 · quality station", f"{camera2_count} station visits in the filtered records.", "RECORDED" if camera2_count else "NO DATA"),
    ("LH/RH model", component_model_status(), "AVAILABLE" if component_model_status().startswith("Available") else "MISSING"),
    ("OK/NOT OK model", quality_model_status(), "PENDING" if "pending" in quality_model_status().lower() else "AVAILABLE"),
]
for column, (title, detail, status) in zip(monitor_columns, monitor_items):
    with column:
        render_monitor_card(title, detail, status)

st.markdown('<div class="section-label">Model performance &amp; evaluation</div>', unsafe_allow_html=True)
render_quality_evaluation()

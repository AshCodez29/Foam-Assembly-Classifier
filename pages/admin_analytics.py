"""Production monitoring frontend backed by the inspection record source."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from inspection.analytics_data import (
    RECORD_DTYPES,
    filter_inspection_records,
    load_inspection_records,
    verified_component_accuracy,
)
from inspection.database import InspectionDatabaseError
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
    "Production inspections, quality outcomes, classification, and system health.",
    "NO RECORDS",
    "neutral",
)
if records.empty and not database_error:
    st.info("No inspection records are stored yet. Counts show zero; charts and history remain empty.", icon="ℹ️")
if database_error:
    st.error(f"Inspection database is unavailable: {database_error}")

with st.container(border=True):
    st.markdown("**Inspection filters**")
    filter_row_one = st.columns([1.4, 1, 1, 1])
    with filter_row_one[0]:
        selected_date_range = st.date_input(
            "Date range",
            value=(),
            format="YYYY-MM-DD",
            key="analytics_date_range",
            help="Choose a start and end date. Leave blank to include all dates.",
        )
    with filter_row_one[1]:
        selected_camera = st.selectbox(
            "Camera",
            ["All cameras", "Camera 1", "Camera 2"],
            key="analytics_camera",
        )
    with filter_row_one[2]:
        selected_quality = st.selectbox(
            "Quality result",
            ["All results", "OK", "NOT OK"],
            key="analytics_quality",
        )
    with filter_row_one[3]:
        selected_component = st.selectbox(
            "LH/RH result",
            ["All classes", "LH", "RH"],
            key="analytics_component",
        )

    filter_row_two = st.columns([1, 1, 1.4, 1])
    with filter_row_two[0]:
        selected_source = st.selectbox(
            "Inspection source",
            ["Production", "Test upload", "All sources"],
            key="analytics_source",
            help="Production and test uploads remain separately filterable.",
        )
    source_for_batches = records
    if selected_source != "All sources":
        source_for_batches = records.loc[records["inspection_source"].eq(selected_source).fillna(False)]
    batch_values = sorted(source_for_batches["batch_id"].dropna().astype(str).unique().tolist())
    with filter_row_two[1]:
        selected_batch = st.selectbox(
            "Batch ID",
            ["All batches", *batch_values],
            key="analytics_batch",
        )
    with filter_row_two[2]:
        selected_period = st.segmented_control(
            "Trend interval",
            ["Daily", "Monthly", "Yearly"],
            default="Monthly",
            key="analytics_period",
        )

normalized_date_range: tuple[date, ...]
if isinstance(selected_date_range, tuple):
    normalized_date_range = tuple(value for value in selected_date_range if isinstance(value, date))
elif isinstance(selected_date_range, date):
    normalized_date_range = (selected_date_range,)
else:
    normalized_date_range = ()

filtered_records = filter_inspection_records(
    records,
    date_range=normalized_date_range,
    camera=selected_camera,
    quality_result=selected_quality,
    component_prediction=selected_component,
    batch_id=selected_batch,
    inspection_source=selected_source,
)

if selected_source == "Production":
    st.caption("Production view · test uploads are excluded.")
elif selected_source == "Test upload":
    st.caption("Test upload view · these records remain separate from production inspections.")
else:
    st.caption("All sources selected · use the Source column to distinguish test uploads from production inspections.")
export_col, _ = st.columns([1, 5])
with export_col:
    st.download_button(
        "Export report",
        data=filtered_records.to_csv(index=False),
        file_name="foam_inspection_analytics.csv",
        mime="text/csv",
        disabled=filtered_records.empty,
        use_container_width=True,
    )

verified_accuracy = verified_component_accuracy(filtered_records)
avg_inference = pd.to_numeric(filtered_records["inference_time_ms"], errors="coerce").mean()

st.markdown('<div class="section-label">Production KPIs</div>', unsafe_allow_html=True)
kpi_rows = [
    [
        ("Total components inspected", len(filtered_records), "Count of records matching the selected filters."),
        ("OK components", int(filtered_records["quality_result"].eq("OK").sum()), "Recorded OK quality outcomes."),
        ("NOT OK components", int(filtered_records["quality_result"].eq("NOT OK").sum()), "Recorded NOT OK quality outcomes."),
        ("LH components", int(filtered_records["component_prediction"].eq("LH").sum()), "Recorded LH classifications."),
    ],
    [
        ("RH components", int(filtered_records["component_prediction"].eq("RH").sum()), "Recorded RH classifications."),
        ("Verified prediction accuracy", f"{verified_accuracy:.1%}" if verified_accuracy is not None else "—", "Calculated only for records with both LH/RH prediction and ground-truth label."),
        ("Average inference time", f"{avg_inference:.1f} ms" if pd.notna(avg_inference) else "—", "Mean of recorded inference durations."),
    ],
]
for row in kpi_rows:
    metric_columns = st.columns(len(row))
    for column, (label, value, detail) in zip(metric_columns, row):
        with column:
            render_kpi(label, value, detail)

st.markdown('<div class="section-label">Inspection trends</div>', unsafe_allow_html=True)
chart_rows = [
    [
        ("Components inspected over time", "Volume by selected interval.", lambda: build_inspection_volume_chart(filtered_records, selected_period or "Monthly"), "No inspection volume is available for this selection."),
        ("OK vs NOT OK distribution", "Recorded quality outcomes.", lambda: build_quality_distribution_chart(filtered_records), "Quality outcomes will appear when inspections are recorded."),
    ],
    [
        ("LH vs RH distribution", "Recorded component classifications.", lambda: build_component_distribution_chart(filtered_records), "LH/RH outcomes will appear when classifications are recorded."),
        ("Defect and rejection trends", "Recorded NOT OK outcomes and defect counts.", lambda: build_rejection_trend_chart(filtered_records, selected_period or "Monthly"), "Defect and rejection trends require inspection records."),
    ],
    [
        ("Model inference time", "Mean recorded latency by selected interval.", lambda: build_inference_time_chart(filtered_records, selected_period or "Monthly"), "Inference timings will appear when model results are recorded."),
        ("Camera-wise distribution", "Inspections by camera station.", lambda: build_camera_distribution_chart(filtered_records), "Camera distribution will appear when camera inspections are recorded."),
    ],
]
for row in chart_rows:
    chart_columns = st.columns(2)
    for column, (title, description, builder, empty_message) in zip(chart_columns, row):
        with column:
            render_chart_card(title, description, filtered_records, builder, empty_message)

st.markdown('<div class="section-label">Inspection history</div>', unsafe_allow_html=True)
history_columns = [
    "Inspection ID",
    "Timestamp",
    "Image name",
    "Quality result",
    "LH/RH prediction",
    "Confidence",
    "Inference time (ms)",
    "Final status",
    "Source",
]
history = filtered_records.rename(columns={
    "inspection_id": "Inspection ID",
    "timestamp": "Timestamp",
    "image_name": "Image name",
    "quality_result": "Quality result",
    "component_prediction": "LH/RH prediction",
    "confidence": "Confidence",
    "inference_time_ms": "Inference time (ms)",
    "final_status": "Final status",
    "inspection_source": "Source",
})[history_columns]
if history.empty:
    st.info("No inspection records match the selected filters. This view contains no demonstration data.", icon="ℹ️")
st.dataframe(
    history,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
        "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
        "Inference time (ms)": st.column_config.NumberColumn("Inference time (ms)", format="%.1f ms"),
    },
)

st.markdown('<div class="section-label">System monitoring</div>', unsafe_allow_html=True)
monitor_columns = st.columns(4)
monitor_items = [
    ("Camera 1 · LH/RH station", "Camera capture is not connected yet."),
    ("Camera 2 · quality station", "Camera capture is not connected yet."),
    ("LH/RH model", "Trained checkpoint is available; app inference integration is pending."),
    ("OK/NOT OK model", "Model has not been trained or connected."),
]
for column, (title, detail) in zip(monitor_columns, monitor_items):
    with column:
        render_monitor_card(title, detail)

"""Component identity, event history, rejection review, and sorting traceability."""

from __future__ import annotations

import json
from io import BytesIO

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inspection.database import (
    InspectionDatabaseError,
    get_component_trace,
    list_component_inspections,
    list_components,
    rejection_analytics,
    resolve_image_reference,
)
from inspection.hardware import hardware_status
from ui.components import render_header, render_placeholder, render_status

REASONS = {
    "Q01": "Incorrect positioning",
    "Q02": "Misalignment",
    "Q03": "Deformation / abnormal geometry",
    "Q04": "Visible surface defect",
    "Q05": "Dimensional deviation",
    "Q06": "Incorrect component orientation",
    "Q07": "Other / unidentified defect",
}
EVENT_LABELS = {
    "IDENTIFIED": "Component identified",
    "QUALITY": "Camera 2 · quality inspection",
    "CLASSIFICATION": "Camera 1 · LH/RH classification",
    "REJECTION_REVIEW": "Operator rejection review",
    "REJECTION_PENDING": "Rejection verification pending",
    "SORTING": "Mechanical sorting status",
}


def _preview(reference: str | None, label: str) -> None:
    if not reference:
        render_placeholder("Image not available", label, 170)
        return
    try:
        path = resolve_image_reference(reference)
        if path.is_file():
            try:
                with Image.open(path) as image:
                    image.verify()
                st.image(str(path), caption=label, width="stretch")
            except (UnidentifiedImageError, OSError, ValueError):
                render_placeholder("Stored image is invalid", label, 170)
        else:
            render_placeholder("Image not available", label, 170)
    except InspectionDatabaseError:
        render_placeholder("Image reference unavailable", label, 170)


def _component_export(components: list[dict]) -> pd.DataFrame:
    rows = []
    for component in components:
        try:
            reasons = [REASONS.get(code, code) for code in json.loads(component.get("rejection_reason_codes", "[]"))]
        except (TypeError, ValueError):
            reasons = []
        rows.append({
            "Component ID": component["component_id"],
            "Manufacturing barcode / QR": component.get("barcode_value"),
            "Identification method": component.get("identification_method"),
            "Entry timestamp": component.get("entry_timestamp"),
            "Source": component.get("source_category"),
            "Camera 1 image reference": component.get("camera1_image_reference"),
            "Camera 2 image reference": component.get("camera2_image_reference"),
            "Quality": component.get("quality_classification"),
            "OK probability": component.get("ok_probability"),
            "NOT OK probability": component.get("not_ok_probability"),
            "Quality threshold": component.get("quality_threshold"),
            "Rejection reasons": "; ".join(reasons),
            "Reason verification": component.get("rejection_verification_status"),
            "Operator remarks": component.get("operator_remarks"),
            "LH/RH": component.get("lh_rh_classification"),
            "Classification confidence": component.get("classification_confidence"),
            "Sorting command": component.get("sorting_command"),
            "Sorting execution": component.get("sorting_execution_status"),
            "Final status": component.get("final_status"),
        })
    return pd.DataFrame(rows)


render_header(
    "Component genealogy",
    "Component Traceability",
    "Search a component’s identity, inspection evidence, operator review, and final disposition.",
    "PROTOTYPE · HARDWARE OFFLINE",
    "neutral",
)
hardware = hardware_status()
st.caption(f"{hardware.mode} · Physical device signals are not connected.")

search_col, qr_col = st.columns([3, 1], vertical_alignment="bottom")
with search_col:
    query = st.text_input("Component ID or manufacturing barcode / QR", key="traceability_search")
try:
    matches = list_components(query=query)
except InspectionDatabaseError as exc:
    st.error(f"Traceability database is unavailable: {exc}")
    matches = []

selected_component = None
if matches:
    option_ids = [str(item["component_id"]) for item in matches]
    selected_id = st.selectbox(
        "Matching components",
        option_ids,
        format_func=lambda value: next(
            f"{row['component_id']} · {row.get('barcode_value') or row.get('identification_method')} · {row.get('final_status')}"
            for row in matches if row["component_id"] == value
        ),
        label_visibility="collapsed" if query else "visible",
        key="traceability_selected_component",
    )
    try:
        selected_component = get_component_trace(selected_id)
    except InspectionDatabaseError as exc:
        st.error(f"Could not load component history: {exc}")
else:
    render_placeholder("No matching component", "New components appear here after image intake.", 140)

if selected_component:
    component = selected_component["component"]
    st.divider()
    st.subheader(component["component_id"])
    id_col, quality_col, class_col, final_col = st.columns(4)
    id_col.metric("Identification", component["identification_method"].title())
    id_col.caption(f"Manufacturing ID · {component.get('barcode_value') or 'Not supplied'}")
    quality_col.metric("Quality", component.get("quality_classification") or "Pending")
    class_col.metric("LH / RH", component.get("lh_rh_classification") or "Pending")
    final_col.metric("Final status", component.get("final_status", "HOLD"))

    with qr_col:
        if st.button("Generate Component QR", key=f"qr_{component['component_id']}", width="stretch"):
            try:
                import qrcode
                qr_image = qrcode.make(component["component_id"])
                output = BytesIO()
                qr_image.save(output, format="PNG")
                st.image(output.getvalue(), caption="Prototype label · Component ID only", width=180)
                st.download_button(
                    "Download QR label", output.getvalue(),
                    file_name=f"{component['component_id']}.png", mime="image/png",
                    key=f"download_qr_{component['component_id']}",
                )
            except ImportError:
                st.caption("QR generation is unavailable until the optional qrcode package is installed.")

    details_col, sort_col = st.columns([1.4, 1], gap="large")
    with details_col, st.container(border=True):
        st.markdown("**Component record**")
        st.write("Entry timestamp", component.get("entry_timestamp"))
        st.write("Identification method", component.get("identification_method"))
        st.write("Source category", str(component.get("source_category", "test")).title())
        st.write("Quality decision", component.get("quality_decision") or "Pending")
        st.write("OK probability", f"{component['ok_probability']:.1%}" if component.get("ok_probability") is not None else "—")
        st.write("NOT OK probability", f"{component['not_ok_probability']:.1%}" if component.get("not_ok_probability") is not None else "—")
        st.write("Quality threshold", f"{component['quality_threshold']:.2%}" if component.get("quality_threshold") is not None else "—")
        status = component.get("rejection_verification_status", "NOT_REQUIRED")
        if component.get("quality_classification") == "NOT OK":
            render_status("Operator confirmed" if status == "OPERATOR_CONFIRMED" else "Rejection reason pending verification", "ready" if status == "OPERATOR_CONFIRMED" else "neutral")
    with sort_col, st.container(border=True):
        st.markdown("**Mechanical sorting**")
        st.write("Proposed command", component.get("sorting_command") or "Not prepared")
        st.write("Execution status", "NOT CONNECTED" if component.get("sorting_execution_status") == "NOT_CONNECTED" else component.get("sorting_execution_status"))
        st.caption("No command has been sent to physical sorting hardware.")
        st.markdown("**Rejection reasons**")
        try:
            codes = json.loads(component.get("rejection_reason_codes") or "[]")
        except (TypeError, ValueError):
            codes = []
        st.write("; ".join(f"{code} · {REASONS.get(code, code)}" for code in codes) or "Pending operator selection")
        st.write("Operator remarks", component.get("operator_remarks") or "—")

    image_cols = st.columns(2, gap="large")
    with image_cols[0], st.container(border=True):
        st.markdown("**Camera 1 · LH/RH image**")
        _preview(component.get("camera1_image_reference"), "Classification evidence")
    with image_cols[1], st.container(border=True):
        st.markdown("**Camera 2 · quality image**")
        _preview(component.get("camera2_image_reference"), "Quality evidence")

    st.markdown("**Inspection timeline**")
    timeline = selected_component.get("events", [])
    if timeline:
        for event in timeline:
            label = EVENT_LABELS.get(event["event_type"], event["event_type"].replace("_", " ").title())
            payload = event.get("event_data", {})
            status_text = payload.get("verification_status")
            suffix = f" · {status_text.replace('_', ' ').title()}" if status_text else ""
            with st.container(border=True):
                st.markdown(f"**{label}{suffix}**")
                st.caption(f"{event['event_timestamp']} · {event.get('inspection_id') or 'Component event'}")
                if payload.get("physical_association") == "UNVERIFIED":
                    st.caption("Software-assigned identity · physical association has not been verified.")
                if payload.get("prediction"):
                    st.write("Prediction", payload["prediction"])
                if payload.get("sorting_command"):
                    st.write("Proposed sort route", payload["sorting_command"], "· hardware not connected")
                if payload.get("execution_status"):
                    st.write("Controller status", payload["execution_status"])
                if payload.get("reason_codes"):
                    st.write("Reasons", "; ".join(f"{code} · {REASONS.get(code, code)}" for code in payload["reason_codes"]))
    else:
        render_placeholder("No inspection events", "This component has not completed an inspection stage.", 130)

    st.markdown("**Inspection records**")
    inspection_rows = [{
        "Inspection ID": row["inspection_id"], "Timestamp": row["timestamp"],
        "Image": row["image_name"], "Source": row["image_source"],
        "Quality": row.get("quality_prediction") or "Pending",
        "OK probability": row.get("quality_ok_probability"),
        "NOT OK probability": row.get("quality_not_ok_probability"),
        "Quality threshold": row.get("quality_threshold"),
        "LH/RH": row.get("component_prediction") or "Pending",
        "Classification confidence": row.get("component_confidence"),
        "Final status": row.get("final_status"),
    } for row in selected_component.get("inspections", [])]
    st.dataframe(inspection_rows, hide_index=True, width="stretch")

st.divider()
st.subheader("Rejection Analytics")
analytics_source_label = st.selectbox("Inspection source", ["All sources", "Production", "Test"], key="rejection_analytics_source")
analytics_source = {"All sources": "all", "Production": "production", "Test": "test"}[analytics_source_label]
try:
    stats = rejection_analytics(source_category=analytics_source)
except InspectionDatabaseError as exc:
    st.error(f"Rejection analytics are unavailable: {exc}")
    stats = {"total_components": 0, "rejected_components": 0, "rejection_percentage": None, "reason_counts": {}, "most_frequent_reason": None, "trend": {}, "operator_confirmed": 0, "pending_verification": 0}

analytics_cols = st.columns(5)
analytics_cols[0].metric("Components", stats["total_components"])
analytics_cols[1].metric("Rejected", stats["rejected_components"])
analytics_cols[2].metric("Rejection rate", f"{stats['rejection_percentage']:.1%}" if stats["rejection_percentage"] is not None else "—")
most = stats["most_frequent_reason"]
analytics_cols[3].metric("Most frequent reason", f"{most} · {REASONS.get(most, most)}" if most else "—")
analytics_cols[4].metric("Reasons confirmed", stats["operator_confirmed"], f"Pending verification · {stats['pending_verification']}")

chart_col, trend_col = st.columns(2, gap="large")
reason_rows = [{"Reason": f"{code} · {REASONS.get(code, code)}", "Components": count} for code, count in stats["reason_counts"].items()]
with chart_col, st.container(border=True):
    st.markdown("**Rejected components by reason**")
    if reason_rows:
        chart = alt.Chart(pd.DataFrame(reason_rows)).mark_bar(cornerRadiusEnd=4, color="#6681ff").encode(
            y=alt.Y("Reason:N", sort="-x", title=None),
            x=alt.X("Components:Q", title="Components"),
            tooltip=["Reason:N", "Components:Q"],
        ).properties(height=260)
        st.altair_chart(chart, width="stretch")
    else:
        render_placeholder("No recorded reasons", "Rejected components await operator review.", 160)
with trend_col, st.container(border=True):
    st.markdown("**Rejection trend**")
    if stats["trend"]:
        trend_frame = pd.DataFrame([{"Date": day, "Rejected": count} for day, count in stats["trend"].items()])
        trend = alt.Chart(trend_frame).mark_line(point=True, color="#6681ff").encode(
            x=alt.X("Date:T", title=None), y=alt.Y("Rejected:Q", title="Components"),
            tooltip=["Date:T", "Rejected:Q"],
        ).properties(height=260)
        st.altair_chart(trend, width="stretch")
    else:
        render_placeholder("No rejection trend", "No rejected components are recorded.", 160)

try:
    all_components = list_components()
    export_data = _component_export(all_components)
    inspection_export = pd.DataFrame(list_component_inspections())
except InspectionDatabaseError:
    export_data = pd.DataFrame()
    inspection_export = pd.DataFrame()
st.download_button(
    "Export component traceability CSV",
    data=export_data.to_csv(index=False),
    file_name="component_traceability.csv",
    mime="text/csv",
    disabled=export_data.empty,
    width="stretch",
)
st.download_button(
    "Export inspection records CSV",
    data=inspection_export.to_csv(index=False),
    file_name="component_inspection_records.csv",
    mime="text/csv",
    disabled=inspection_export.empty,
    width="stretch",
)

st.divider()
st.subheader("Hardware integration status")
hardware_columns = st.columns(5)
for column, (label, state) in zip(hardware_columns, [
    ("Barcode / QR reader", hardware.barcode_scanner),
    ("Proximity sensor", hardware.proximity_sensor),
    ("Conveyor encoder", hardware.conveyor_encoder),
    ("Microcontroller", hardware.microcontroller),
    ("Sorting controller", hardware.sorting_controller),
]):
    with column:
        render_status(f"{label} · {state}", "neutral")

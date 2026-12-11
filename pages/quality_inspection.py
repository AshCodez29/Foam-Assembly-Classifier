"""Camera 2 quality-inspection frontend with explicit operating thresholds."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite
from uuid import uuid4

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from inspection.image_io import open_image_bytes
from inspection.hardware import hardware_status
from inspection.database import (
    InspectionDatabaseError,
    create_or_update_inspection,
    ensure_component,
    find_component_by_barcode,
    generate_component_id,
    save_rejection_review,
    update_quality_result,
)
from quality.config import BALANCED_THRESHOLD, HIGH_DEFECT_DETECTION_THRESHOLD
from quality.service import (
    decide_quality,
    initial_threshold_preset,
    QualityInferenceError,
    QualityModelPending,
    QualityPrediction,
    custom_threshold,
    minimum_quality_confidence,
    predict_quality,
    quality_model_status,
)
from ui.components import render_header, render_placeholder, render_status
from ui.workflow import render_inspection_workflow


SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
SUPPORTED_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]
REJECTION_REASONS = {
    "Q01": "Incorrect positioning",
    "Q02": "Misalignment",
    "Q03": "Deformation / abnormal geometry",
    "Q04": "Visible surface defect",
    "Q05": "Dimensional deviation",
    "Q06": "Incorrect component orientation",
    "Q07": "Other / unidentified defect",
}


def _decode_image(payload: bytes) -> tuple[Image.Image | None, tuple[int, int] | None, str | None]:
    """Validate image content and decode an orientation-corrected RGB preview."""
    if not payload:
        return None, None, "The selected file is empty."
    try:
        with open_image_bytes(payload) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()
        if image_format not in SUPPORTED_FORMATS:
            return None, None, "This image format is not supported. Use JPG, PNG, BMP, or WEBP."
        with open_image_bytes(payload) as source:
            if source.width <= 0 or source.height <= 0:
                return None, None, "The image dimensions are invalid."
            preview = ImageOps.exif_transpose(source).convert("RGB")
        return preview, preview.size, None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None, None, "This file could not be decoded as a valid image. Choose another file."
    except Exception:
        return None, None, "Image validation failed. Choose another image file."


def _new_inspection(
    payload: bytes,
    file_name: str,
    image_source: str,
    environment: str,
    identity: str,
    threshold: float,
    batch_id: str | None = None,
    barcode_value: str | None = None,
) -> dict[str, object]:
    """Create or retrieve a stable session record for the current input item."""
    identity_to_id: dict[str, str] = st.session_state.setdefault("quality_identity_to_id", {})
    inspections: dict[str, dict[str, object]] = st.session_state.setdefault("quality_inspections", {})
    inspection_id = identity_to_id.get(identity)
    if inspection_id is None:
        inspection_id = f"QI-{uuid4().hex[:12].upper()}"
        identity_to_id[identity] = inspection_id
        inspections[inspection_id] = {
            "inspection_id": inspection_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image_name": file_name,
            "image_source": image_source,
            "inspection_environment": environment,
            "quality_result": None,
            "confidence": None,
            "decision": None,
            "ok_probability": None,
            "not_ok_probability": None,
            "threshold": threshold,
            "inference_time_ms": None,
            "final_status": "HOLD",
            "model_status": quality_model_status(),
            "error": None,
        }
    record = inspections[inspection_id]
    component_ids: dict[str, str] = st.session_state.setdefault("quality_component_ids", {})
    identity_was_assigned = bool(record.get("component_id") or component_ids.get(inspection_id))
    record["image_bytes"] = payload
    record["image_name"] = file_name
    record["image_source"] = image_source
    record["inspection_environment"] = environment
    record["batch_id"] = batch_id
    component_id = record.get("component_id") or component_ids.get(inspection_id)
    existing_component = None
    if not component_id:
        existing_component = find_component_by_barcode(barcode_value) if barcode_value else None
        component_id = str(existing_component["component_id"]) if existing_component else generate_component_id()
        component_ids[inspection_id] = str(component_id)
    record["component_id"] = str(component_id)
    if existing_component:
        record["barcode_value"] = existing_component.get("barcode_value")
        record["identification_method"] = existing_component.get("identification_method")
    elif barcode_value:
        record["barcode_value"] = barcode_value
        record["identification_method"] = "MANUAL"
    elif not identity_was_assigned:
        record["barcode_value"] = None
        record["identification_method"] = "GENERATED"

    preview, dimensions, validation_error = _decode_image(payload)
    record["image_dimensions"] = dimensions
    record["validation_error"] = validation_error
    if validation_error:
        record["final_status"] = "HOLD"
        record["error"] = validation_error
    else:
        record["error"] = None
        # Allow operators to change the operating threshold without re-running
        # a cached inference; the model probabilities remain the source result.
        if record.get("not_ok_probability") is not None:
            record.update(_decision_from_probability(float(record["not_ok_probability"]), threshold))
        if record.get("quality_result") is None:
            try:
                prediction = predict_quality(preview, threshold=threshold)
                record.update(_apply_prediction(prediction))
            except QualityModelPending as exc:
                record["model_status"] = quality_model_status()
                record["final_status"] = "HOLD"
                record["error"] = str(exc)
            except QualityInferenceError as exc:
                record["model_status"] = "Error"
                record["final_status"] = "HOLD"
                record["error"] = str(exc)
            except Exception:
                record["model_status"] = "Error"
                record["final_status"] = "HOLD"
                record["error"] = "Unexpected quality-model error."

    try:
        saved = create_or_update_inspection(
            inspection_id=str(record["inspection_id"]),
            timestamp=str(record["timestamp"]),
            image_name=str(record["image_name"]),
            image_source=str(record["image_source"]),
            source_category=environment,
            image_bytes=payload,
            batch_id=batch_id,
            camera_station="Camera 2",
        )
        record["image_reference"] = saved["image_reference"]
        ensure_component(
            str(component_id),
            barcode_value=str(record["barcode_value"]) if record.get("barcode_value") else None,
            identification_method=str(record["identification_method"]),
            entry_timestamp=str(record["timestamp"]),
            inspection_id=str(record["inspection_id"]),
            image_reference=str(saved["image_reference"]),
            source_category=environment,
        )
        update_quality_result(
            str(record["inspection_id"]),
            prediction=str(record["quality_result"]) if record.get("quality_result") else None,
            confidence=float(record["confidence"]) if record.get("confidence") is not None else None,
            inference_time_ms=float(record["inference_time_ms"]) if record.get("inference_time_ms") is not None else None,
            ok_probability=float(record["ok_probability"]) if record.get("ok_probability") is not None else None,
            not_ok_probability=float(record["not_ok_probability"]) if record.get("not_ok_probability") is not None else None,
            threshold=float(record["threshold"]) if record.get("threshold") is not None else None,
            decision=str(record["decision"]) if record.get("decision") else None,
            min_confidence=minimum_quality_confidence(),
            model_version=str(record["model_version"]) if record.get("model_version") else None,
            reason=str(record["error"]) if record.get("error") else None,
        )
        record.pop("database_error", None)
    except InspectionDatabaseError as exc:
        record["database_error"] = str(exc)
    return record


def _apply_prediction(prediction: QualityPrediction) -> dict[str, object]:
    """Map a future model output to a safe workflow state."""
    result = prediction.quality_result.strip().upper()
    confidence = float(prediction.confidence)
    inference_time = float(prediction.inference_time_ms)
    if (
        result not in {"OK", "NOT OK"}
        or not isfinite(confidence)
        or not 0.0 <= confidence <= 1.0
        or not isfinite(inference_time)
        or inference_time < 0
    ):
        return {
            "quality_result": None,
            "confidence": None,
            "inference_time_ms": None,
            "final_status": "HOLD",
            "model_status": "Error",
            "error": "The quality model returned an invalid result.",
        }
    final_status = {"ACCEPT": "PROCEED", "REJECT": "REJECT"}.get(prediction.decision, "HOLD")
    return {
        "quality_result": result,
        "confidence": confidence,
        "decision": prediction.decision,
        "ok_probability": prediction.ok_probability,
        "not_ok_probability": prediction.not_ok_probability,
        "threshold": prediction.threshold,
        "model_version": prediction.model_version,
        "inference_time_ms": inference_time,
        "final_status": final_status,
        "model_status": "Ready",
        "error": None,
    }


def _decision_from_probability(probability: float, threshold: float) -> dict[str, object]:
    result, decision, confidence = decide_quality(probability, threshold=threshold)
    return {
        "quality_result": result,
        "decision": decision,
        "confidence": confidence,
        "threshold": threshold,
        "final_status": {"ACCEPT": "PROCEED", "REJECT": "REJECT"}.get(decision, "HOLD"),
    }


def _record_identity(image_source: str, file_name: str, payload: bytes, position: int, environment: str) -> str:
    digest = sha256(payload).hexdigest()
    return f"{environment}:{image_source}:{position}:{file_name}:{digest}"


def _proceed_to_classification(record: dict[str, object]) -> None:
    """Transfer the exact validated image and inspection metadata to Page 3."""
    st.session_state["active_quality_inspection"] = {
        "inspection_id": record["inspection_id"],
        "component_id": record.get("component_id"),
        "timestamp": record["timestamp"],
        "image_name": record["image_name"],
        "image_bytes": record["image_bytes"],
        "image_source": record["image_source"],
        "inspection_environment": record["inspection_environment"],
        "batch_id": record.get("batch_id"),
        "quality_result": record["quality_result"],
        "quality_decision": record.get("decision"),
        "quality_ok_probability": record.get("ok_probability"),
        "quality_not_ok_probability": record.get("not_ok_probability"),
        "quality_threshold": record.get("threshold"),
        "confidence": record["confidence"],
        "inference_time_ms": record.get("inference_time_ms"),
    }
    st.switch_page("pages/component_classification.py")


def _render_inspection(record: dict[str, object], preview: Image.Image | None) -> None:
    """Render a single independent inspection record and its safe decision state."""
    with st.container(border=True):
        preview_col, detail_col = st.columns([1.05, .95], gap="large")
        with preview_col:
            st.markdown("**Image preview**")
            if preview is not None:
                width, height = record["image_dimensions"]
                st.image(preview, caption=f"{record['image_name']} · {width} × {height}", width="stretch")
            else:
                st.error(f"{record['image_name']}: {record.get('validation_error')}")
        with detail_col:
            st.markdown("**Inspection details**")
            st.write("Inspection ID", f"`{record['inspection_id']}`")
            st.write("Component ID", f"`{record.get('component_id', '—')}`")
            st.write("Identification", f"{str(record.get('identification_method', 'GENERATED')).title()} · hardware scan not connected")
            st.write("Timestamp", str(record["timestamp"]))
            st.write("Image source", f"{record['image_source']} · {record['inspection_environment']}")
            status_label = str(record.get("final_status", "HOLD"))
            status_tone = "ready" if status_label == "PROCEED" else ("neutral" if status_label == "REJECT" else "pending")
            render_status(status_label, status_tone)

            st.markdown("**Quality result**")
            result = record.get("quality_result")
            if result == "NOT OK" and record.get("decision") == "REJECT":
                st.error("REJECT · NOT OK", icon="⛔")
            elif result == "NOT OK":
                render_status("HOLD · Manual review", "neutral")
            elif result == "OK" and status_label == "PROCEED":
                st.success("OK · eligible to proceed", icon="✅")
            elif result == "OK":
                render_status("HOLD · Review required", "neutral")
            else:
                st.markdown("### Pending")
            metric_cols = st.columns(2)
            confidence = record.get("confidence")
            inference_time = record.get("inference_time_ms")
            metric_cols[0].metric("Confidence", f"{confidence:.1%}" if confidence is not None else "—")
            metric_cols[1].metric("Inference time", f"{inference_time:.1f} ms" if inference_time is not None else "—")
            if record.get("ok_probability") is not None:
                st.caption(
                    f"P(OK) {float(record['ok_probability']):.1%} · "
                    f"P(NOT OK) {float(record['not_ok_probability']):.1%} · "
                    f"NOT OK threshold {float(record['threshold']):.2%}"
                )
            st.caption(f"Camera 2 · quality model: {record.get('model_status', 'Pending Integration')}")
            if record.get("validation_error"):
                st.error(str(record["validation_error"]))
            elif record.get("error"):
                st.caption(str(record["error"]))
            if record.get("database_error"):
                st.error(f"Inspection record was not saved: {record['database_error']}")

        if record.get("quality_result") == "NOT OK":
            st.markdown("**Rejection reason · operator input**")
            with st.form(f"rejection_review_{record['inspection_id']}"):
                selected_codes = st.multiselect(
                    "Applicable reason codes",
                    options=list(REJECTION_REASONS),
                    default=record.get("rejection_reason_codes", []),
                    format_func=lambda code: f"{code} · {REJECTION_REASONS[code]}",
                    key=f"reason_codes_{record['inspection_id']}",
                )
                remarks = st.text_area(
                    "Operator remarks (optional)", value=str(record.get("operator_remarks") or ""),
                    key=f"reason_remarks_{record['inspection_id']}",
                )
                confirmed = st.checkbox(
                    "I confirm these reasons after visual review",
                    value=record.get("rejection_verification_status") == "OPERATOR_CONFIRMED",
                    disabled=not selected_codes,
                    key=f"reason_confirmed_{record['inspection_id']}",
                )
                submitted = st.form_submit_button("Save rejection review", type="primary", width="stretch")
            if submitted:
                try:
                    review = save_rejection_review(
                        str(record["component_id"]), str(record["inspection_id"]),
                        reason_codes=selected_codes, operator_remarks=remarks, confirmed=confirmed,
                    )
                    record["rejection_reason_codes"] = review["reason_codes"]
                    record["operator_remarks"] = review["operator_remarks"]
                    record["rejection_verification_status"] = review["verification_status"]
                except InspectionDatabaseError as exc:
                    st.error(f"Could not save rejection review: {exc}")
            review_status = str(record.get("rejection_verification_status", "PENDING_VERIFICATION"))
            render_status(
                "Operator confirmed" if review_status == "OPERATOR_CONFIRMED" else "Reason verification pending",
                "ready" if review_status == "OPERATOR_CONFIRMED" else "neutral",
            )

        can_proceed = (
            preview is not None
            and record.get("quality_result") == "OK"
            and record.get("decision") == "ACCEPT"
            and record.get("final_status") == "PROCEED"
            and record.get("confidence") is not None
        )
        if st.button(
            "Proceed to Component Classification",
            type="primary",
            disabled=not can_proceed,
            key=f"proceed_{record['inspection_id']}",
            width="stretch",
        ):
            _proceed_to_classification(record)


render_header(
    "Camera station 02",
    "Quality Inspection",
    "Validate foam-part quality before sending an accepted component to classification.",
    "CHECKPOINT FOUND" if "checkpoint found" in quality_model_status().lower() else "MODEL UNAVAILABLE",
    "ready" if "checkpoint found" in quality_model_status().lower() else "neutral",
)
st.caption("ResNet18 quality classifier · Camera 2 · preliminary proof-of-concept evaluation")
render_inspection_workflow("quality", quality_state="Ready · decision pending", component_state="Waiting for quality ACCEPT")

threshold_col, confidence_col = st.columns([1, 1])
with threshold_col:
    threshold_preset = st.selectbox(
        "Quality operating threshold",
        ["Balanced / Default", "High Defect Detection", "Custom"],
        index=["Balanced / Default", "High Defect Detection", "Custom"].index(initial_threshold_preset()),
        key="quality_threshold_preset",
        help="Lower NOT OK thresholds can catch more defects while increasing false rejections.",
    )
    if threshold_preset == "Balanced / Default":
        active_threshold = BALANCED_THRESHOLD
    elif threshold_preset == "High Defect Detection":
        active_threshold = HIGH_DEFECT_DETECTION_THRESHOLD
    else:
        active_threshold = st.slider("Custom NOT OK threshold", 0.0, 1.0, custom_threshold(), 0.001, key="quality_custom_threshold_widget")
with confidence_col:
    st.metric("Manual review confidence floor", f"{minimum_quality_confidence():.0%}")
    st.caption("Lower confidence results are held for manual review.")

input_col, context_col = st.columns([1.4, .8], gap="large")
with input_col:
    with st.container(border=True):
        st.markdown("**Image acquisition · Camera 2**")
        input_mode = st.radio(
            "Input selection",
            ["Single image upload", "Batch image upload", "Camera capture"],
            horizontal=True,
            key="quality_input_mode",
        )
        barcode_value = None
        st.markdown("**Component identification**")
        if input_mode != "Batch image upload":
            barcode_value = st.text_input(
                "Manufacturing ID / barcode / QR value (optional)",
                key="quality_manufacturing_id",
                help="Prototype manual entry. Scanner and proximity sensor signals are not connected.",
            ).strip() or None
        inspection_environment = st.radio(
            "Inspection environment",
            ["Test", "Production"],
            horizontal=True,
            index=0,
            key="quality_environment",
            help="Uploads default to Test. Select Production only for an intended production inspection.",
        )
        payloads: list[tuple[str, bytes, int]] = []
        if input_mode == "Single image upload":
            uploaded = st.file_uploader(
                "Choose one image",
                type=SUPPORTED_EXTENSIONS,
                accept_multiple_files=False,
                key="quality_single_upload",
            )
            if uploaded is not None:
                payloads.append((uploaded.name, uploaded.getvalue(), 0))
        elif input_mode == "Batch image upload":
            uploaded_files = st.file_uploader(
                "Choose multiple images",
                type=SUPPORTED_EXTENSIONS,
                accept_multiple_files=True,
                key="quality_batch_upload",
                help="Each file receives its own inspection ID and independent status.",
            )
            for index, uploaded in enumerate(uploaded_files or []):
                payloads.append((uploaded.name, uploaded.getvalue(), index))
        else:
            camera_capture = st.camera_input("Capture a Camera 2 image", key="quality_camera_capture")
            if camera_capture is not None:
                payloads.append(("camera-capture.jpg", camera_capture.getvalue(), 0))

with context_col:
    with st.container(border=True):
        st.markdown("**Inspection panel**")
        st.write("Camera 2 status", "Image received" if payloads else "Awaiting image")
        st.write("Component identity", "Manual ID received" if barcode_value else "Generated at image intake")
        connected = hardware_status()
        st.write("Barcode / QR reader", connected.barcode_scanner)
        st.write("Proximity sensor", connected.proximity_sensor)
        st.write("Quality model status", quality_model_status())
        st.write("NOT OK threshold", f"{active_threshold:.2%}")
        st.caption("Inspection records and image references are saved to the local SQLite store. Uploads are tagged Test by default; select Production only for intended production inspection.")

if not payloads:
    render_placeholder(
        "Ready for image input",
        "Upload a supported image or capture a Camera 2 still. The configured ResNet18 checkpoint will evaluate the image.",
        200,
    )
else:
    batch_id: str | None = None
    if input_mode == "Batch image upload":
        signature = sha256((inspection_environment + "\0" + "".join(
            f"{name}:{sha256(payload).hexdigest()}:{position};"
            for name, payload, position in payloads
        )).encode()).hexdigest()
        batch_ids: dict[str, str] = st.session_state.setdefault("quality_batch_ids", {})
        batch_id = batch_ids.setdefault(signature, f"BATCH-{uuid4().hex[:10].upper()}")
    for file_name, payload, position in payloads:
        image_source = {
            "Single image upload": "Single image upload",
            "Batch image upload": "Batch image upload",
            "Camera capture": "Camera 2 camera capture",
        }[input_mode]
        identity = _record_identity(image_source, file_name, payload, position, inspection_environment)
        record = _new_inspection(
            payload, file_name, image_source, inspection_environment, identity, active_threshold,
            batch_id, barcode_value if input_mode != "Batch image upload" else None,
        )
        preview, _, validation_error = _decode_image(payload)
        if validation_error:
            preview = None
        _render_inspection(record, preview)

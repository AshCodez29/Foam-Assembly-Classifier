"""Camera 1 component classification using the existing LH/RH checkpoint."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from inspection.image_io import open_image_bytes
from model.component_service import (
    ClassificationError,
    component_model_status,
    configured_weights_path,
    minimum_component_confidence,
    predict_component,
)
from ui.components import render_header, render_placeholder


SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
SUPPORTED_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]
CLASS_COLORS = {"LH": "#58a6ff", "RH": "#f2a65a", "Uncertain": "#929aa5"}


def _decode(payload: bytes) -> tuple[Image.Image | None, str | None]:
    """Decode supported image bytes and return a safe RGB image or error."""
    if not payload:
        return None, "The selected image is empty."
    try:
        with open_image_bytes(payload) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
        if fmt not in SUPPORTED_FORMATS:
            return None, "Unsupported image format. Use JPG, PNG, BMP, or WEBP."
        with open_image_bytes(payload) as source:
            if source.width <= 0 or source.height <= 0:
                return None, "The image dimensions are invalid."
            return ImageOps.exif_transpose(source).convert("RGB"), None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None, "This file could not be decoded as a valid image."
    except Exception:
        return None, "Image validation failed. Choose another image."


def _decision(quality: object, class_name: str, error: str | None) -> str:
    if str(quality or "").strip().upper() == "NOT OK":
        return "REJECT"
    if error or class_name not in {"LH", "RH"}:
        return "HOLD"
    if str(quality or "").strip().upper() == "OK":
        return "PROCEED"
    return "HOLD"


def _inspect(
    *,
    payload: bytes,
    name: str,
    source: str,
    quality: object,
    inspection_id: str | None = None,
    timestamp: str | None = None,
    environment: str = "Test",
    slot: int = 0,
) -> dict[str, object]:
    """Retrieve or create one stable session result for this exact image."""
    identity = sha256((source + "\0" + name + "\0" + str(slot) + "\0").encode() + payload).hexdigest()
    identities: dict[str, str] = st.session_state.setdefault("component_identity_to_id", {})
    results: dict[str, dict[str, object]] = st.session_state.setdefault("component_inspections", {})
    # Page 2's inspection ID is authoritative for a transferred image.
    key = f"handoff:{inspection_id}" if inspection_id else identity
    record_id = inspection_id or identities.get(key)
    if record_id is None:
        record_id = f"CI-{uuid4().hex[:12].upper()}"
        identities[key] = record_id
    record = results.get(record_id)
    if record is None:
        record = {
            "inspection_id": record_id,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image_name": name,
            "image_source": source,
            "inspection_environment": environment,
            "quality_result": quality,
            "image_bytes": payload,
            "prediction": "Pending",
            "confidence": None,
            "inference_time_ms": None,
            "model_status": component_model_status(),
            "error": None,
            "final_status": "HOLD",
            "identity": identity,
        }
        results[record_id] = record

    # Update the handoff context while preserving already-computed inference.
    record.update({
        "image_name": name,
        "image_source": source,
        "inspection_environment": environment,
        "quality_result": quality,
        "image_bytes": payload,
    })
    if record.get("identity") == identity and record.get("prediction") != "Pending":
        record["final_status"] = _decision(quality, str(record["prediction"]), record.get("error"))
        return record

    image, validation_error = _decode(payload)
    if validation_error or image is None:
        record.update({"prediction": "Uncertain", "error": validation_error or "Invalid image.", "model_status": "Image error", "final_status": "HOLD", "identity": identity})
        return record

    if str(quality or "").strip().upper() == "NOT OK":
        record.update({"prediction": "Not run", "error": None, "model_status": component_model_status(), "final_status": "REJECT", "identity": identity})
        return record

    try:
        outcome = predict_component(image)
        record.update({
            "prediction": outcome.class_name,
            "confidence": outcome.confidence,
            "inference_time_ms": outcome.inference_time_ms,
            "minimum_confidence": outcome.minimum_confidence,
            "model_status": "Ready",
            "error": None if outcome.is_valid else f"Below confidence threshold ({outcome.minimum_confidence:.0%}).",
            "identity": identity,
        })
    except ClassificationError as exc:
        record.update({"prediction": "Uncertain", "error": str(exc), "model_status": "Unavailable / error", "identity": identity})
    except Exception:
        record.update({"prediction": "Uncertain", "error": "Unexpected classifier error.", "model_status": "Unavailable / error", "identity": identity})
    record["final_status"] = _decision(quality, str(record["prediction"]), record.get("error") if record["prediction"] != "Uncertain" else "inference unavailable")
    return record


def _class_text(class_name: str) -> None:
    color = CLASS_COLORS.get(class_name, CLASS_COLORS["Uncertain"])
    st.markdown(
        f'<div class="class-result" style="color:{color};border-color:{color}55">'
        f'<span class="class-dot" style="background:{color}"></span>{class_name}</div>',
        unsafe_allow_html=True,
    )


def _render_record(record: dict[str, object], image: Image.Image | None) -> None:
    class_name = str(record.get("prediction", "Uncertain"))
    name = str(record.get("image_name", "Inspection image"))
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Camera 1 input**")
            if image is not None:
                st.image(image, caption=f"{name} · {image.width} × {image.height}", use_container_width=True)
            else:
                st.warning(str(record.get("error") or "Preview unavailable."))
            st.caption(f"Source: {record.get('image_source', '—')} · {record.get('inspection_environment', 'Test')}")
    with right:
        with st.container(border=True):
            st.markdown("**Inspection result**")
            st.caption(f"Inspection ID · `{record.get('inspection_id', '—')}`")
            st.caption(f"Timestamp · {record.get('timestamp', '—')}")
            quality = record.get("quality_result")
            st.write("Camera 2 quality result", quality or "Pending / not available")
            st.write("Model status", record.get("model_status", "Pending"))
            _class_text(class_name)
            conf = record.get("confidence")
            value_col, time_col = st.columns(2)
            value_col.metric("Confidence", f"{float(conf):.1%}" if conf is not None else "—")
            elapsed = record.get("inference_time_ms")
            time_col.metric("Inference time", f"{float(elapsed):.1f} ms" if elapsed is not None else "—")
            status = str(record.get("final_status", "HOLD"))
            if status == "PROCEED":
                st.success("PROCEED · Both inspections are valid.")
            elif status == "REJECT":
                st.error("REJECT · Camera 2 quality result is NOT OK.")
            else:
                st.warning("HOLD · A quality pass and valid LH/RH result are required.")
            if record.get("error"):
                st.caption(str(record["error"]))


render_header(
    "Camera station 01",
    "Component Classification",
    "Classify accepted foam components with the existing LH / RH vision model.",
    "CHECKPOINT FOUND" if component_model_status().startswith("Available") else "MODEL UNAVAILABLE",
    "pending" if component_model_status().startswith("Available") else "neutral",
)

weights_path = configured_weights_path()
st.caption(
    f"Checkpoint: `{weights_path}` · confidence threshold: {minimum_component_confidence():.0%} "
    "(configure with `LH_RH_MIN_CONFIDENCE`)."
)

handoff = st.session_state.get("active_quality_inspection")
options = ["Single image upload", "Batch image upload", "Camera capture"]
if isinstance(handoff, dict) and handoff.get("image_bytes"):
    options.insert(0, "Page 2 handoff")

with st.container(border=True):
    st.markdown("**Image acquisition · Camera 1**")
    mode = st.radio("Input source", options, horizontal=True, key="component_input_mode")
    environment = st.radio(
        "Inspection environment", ["Test", "Production"], horizontal=True, index=0,
        key="component_environment", help="Independent uploads default to Test.",
    )
    inputs: list[dict[str, object]] = []
    if mode == "Page 2 handoff" and isinstance(handoff, dict):
        inputs.append({
            "payload": handoff.get("image_bytes"),
            "name": handoff.get("image_name", "Camera 2 image"),
            "source": str(handoff.get("image_source", "Page 2 handoff")),
            "quality": handoff.get("quality_result"),
            "id": handoff.get("inspection_id"),
            "timestamp": handoff.get("timestamp"),
            "environment": handoff.get("inspection_environment", environment),
        })
    elif mode == "Single image upload":
        uploaded = st.file_uploader("Choose an image", type=SUPPORTED_EXTENSIONS, key="component_upload")
        if uploaded:
            inputs.append({"payload": uploaded.getvalue(), "name": uploaded.name, "source": "Single image upload", "quality": None, "environment": environment})
    elif mode == "Batch image upload":
        uploads = st.file_uploader("Choose images", type=SUPPORTED_EXTENSIONS, accept_multiple_files=True, key="component_batch_upload")
        for index, item in enumerate(uploads or []):
            inputs.append({"payload": item.getvalue(), "name": item.name, "source": "Batch image upload", "quality": None, "environment": environment, "slot": index})
    else:
        captured = st.camera_input("Capture a Camera 1 image", key="component_camera_capture")
        if captured:
            inputs.append({"payload": captured.getvalue(), "name": "camera-capture.jpg", "source": "Camera 1 camera capture", "quality": None, "environment": environment})

if not inputs:
    render_placeholder(
        "Awaiting image input",
        "A Page 2 handoff preserves its exact image and inspection ID. You can also upload one image, upload a batch, or capture an image here.",
        210,
    )
else:
    records: list[dict[str, object]] = []
    for item in inputs:
        payload = item.get("payload")
        if not isinstance(payload, bytes):
            payload = b""
        record = _inspect(
            payload=payload,
            name=str(item.get("name", "inspection-image")),
            source=str(item.get("source", mode)),
            quality=item.get("quality"),
            inspection_id=str(item["id"]) if item.get("id") else None,
            timestamp=str(item["timestamp"]) if item.get("timestamp") else None,
            environment=str(item.get("environment", environment)),
            slot=int(item.get("slot", 0)),
        )
        records.append(record)
        image, _ = _decode(payload)
        if len(inputs) == 1:
            _render_record(record, image)
        else:
            with st.expander(f"{record['image_name']} · {record['inspection_id']} · {record['final_status']}", expanded=True):
                _render_record(record, image)

    if len(records) > 1:
        st.subheader("Batch classification results")
        st.dataframe(
            [
                {
                    "Inspection ID": row["inspection_id"],
                    "Filename": row["image_name"],
                    "Predicted class": row["prediction"],
                    "Confidence": f"{float(row['confidence']):.1%}" if row.get("confidence") is not None else "—",
                    "Inference time (ms)": round(float(row["inference_time_ms"]), 1) if row.get("inference_time_ms") is not None else "—",
                    "Quality": row.get("quality_result") or "Pending / missing",
                    "Final status": row["final_status"],
                }
                for row in records
            ],
            use_container_width=True,
            hide_index=True,
        )

st.markdown(
    "<style>.class-result{display:inline-flex;align-items:center;gap:.55rem;margin:.45rem 0 .8rem;"
    "padding:.45rem .8rem;border:1px solid;border-radius:999px;font-size:1.15rem;font-weight:700}"
    ".class-dot{width:.65rem;height:.65rem;border-radius:50%;display:inline-block}</style>",
    unsafe_allow_html=True,
)

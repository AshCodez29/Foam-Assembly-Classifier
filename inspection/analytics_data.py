"""Typed inspection-record source and reusable filtering for Admin Analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd

from inspection.database import list_inspections


RECORD_DTYPES: dict[str, str] = {
    "inspection_id": "string",
    "timestamp": "datetime64[ns, UTC]",
    "image_name": "string",
    "quality_result": "string",
    "component_prediction": "string",
    "confidence": "Float64",
    "inference_time_ms": "Float64",
    "final_status": "string",
    "camera": "string",
    "batch_id": "string",
    "inspection_source": "string",
    "ground_truth_component": "string",
    "verification_status": "string",
    "defect_count": "Int64",
}


def load_inspection_records() -> pd.DataFrame:
    """Load SQLite records into the analytics shape without mixing test and production labels."""
    rows = list_inspections()
    if not rows:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in RECORD_DTYPES.items()})

    normalized: list[dict[str, object]] = []
    for row in rows:
        camera1_time = row.get("camera1_inference_time_ms")
        camera2_time = row.get("camera2_inference_time_ms")
        times = [float(value) for value in (camera1_time, camera2_time) if value is not None]
        component_prediction = row.get("camera1_component_prediction")
        quality_prediction = row.get("camera2_quality_prediction")
        normalized.append({
            "inspection_id": row.get("inspection_id"),
            "timestamp": row.get("timestamp"),
            "image_name": row.get("image_name"),
            "quality_result": quality_prediction,
            "component_prediction": component_prediction,
            "confidence": row.get("camera1_confidence") if row.get("camera1_confidence") is not None else row.get("camera2_confidence"),
            "inference_time_ms": sum(times) / len(times) if times else None,
            "final_status": row.get("final_status"),
            "camera": "Camera 1" if component_prediction else "Camera 2",
            "batch_id": row.get("batch_id"),
            "inspection_source": "Production" if row.get("source_category") == "production" else "Test upload",
            "ground_truth_component": row.get("ground_truth_component"),
            "verification_status": row.get("verification_status", "UNVERIFIED"),
            "defect_count": None,
        })
    records = pd.DataFrame(normalized)
    records["timestamp"] = pd.to_datetime(records["timestamp"], errors="coerce", utc=True)
    return records


def filter_inspection_records(
    records: pd.DataFrame,
    *,
    date_range: tuple[date, ...] = (),
    camera: str = "All cameras",
    quality_result: str = "All results",
    component_prediction: str = "All classes",
    batch_id: str = "All batches",
    inspection_source: str = "Production",
) -> pd.DataFrame:
    """Filter records without changing the source frame or mixing source types."""
    filtered = records.copy()
    mask = pd.Series(True, index=filtered.index, dtype=bool)

    if inspection_source != "All sources":
        mask &= filtered["inspection_source"].eq(inspection_source).fillna(False)
    if camera != "All cameras":
        mask &= filtered["camera"].eq(camera).fillna(False)
    if quality_result != "All results":
        mask &= filtered["quality_result"].eq(quality_result).fillna(False)
    if component_prediction != "All classes":
        mask &= filtered["component_prediction"].eq(component_prediction).fillna(False)
    if batch_id != "All batches":
        mask &= filtered["batch_id"].eq(batch_id).fillna(False)

    if date_range:
        timestamps = pd.to_datetime(filtered["timestamp"], errors="coerce", utc=True)
        if len(date_range) == 2:
            start_date, end_date = date_range
            start = pd.Timestamp(start_date, tz="UTC")
            end_exclusive = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
            mask &= timestamps.ge(start) & timestamps.lt(end_exclusive)
        elif len(date_range) == 1:
            start = pd.Timestamp(date_range[0], tz="UTC")
            mask &= timestamps.ge(start)

    return filtered.loc[mask].reset_index(drop=True)


def verified_component_accuracy(records: pd.DataFrame) -> float | None:
    """Return accuracy only across records with both prediction and ground truth."""
    if "verification_status" not in records.columns:
        return None
    verified = records.loc[records["verification_status"].eq("VERIFIED").fillna(False)]
    labeled = verified.dropna(subset=["component_prediction", "ground_truth_component"])
    if labeled.empty:
        return None
    predicted = labeled["component_prediction"].astype("string").str.upper()
    truth = labeled["ground_truth_component"].astype("string").str.upper()
    return float(predicted.eq(truth).mean())

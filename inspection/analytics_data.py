"""Typed inspection-record source and reusable filtering for Admin Analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd

from inspection.database import list_inspections


RECORD_DTYPES: dict[str, str] = {
    "inspection_id": "string",
    "component_id": "string",
    "timestamp": "datetime64[ns, UTC]",
    "image_name": "string",
    "quality_result": "string",
    "component_prediction": "string",
    "confidence": "Float64",
    "inference_time_ms": "Float64",
    "camera1_inference_time_ms": "Float64",
    "camera2_inference_time_ms": "Float64",
    "camera1_confidence": "Float64",
    "camera2_confidence": "Float64",
    "final_status": "string",
    "camera": "string",
    "source_category": "string",
    "camera1_inspected": "boolean",
    "camera2_inspected": "boolean",
    "batch_id": "string",
    "inspection_source": "string",
    "ground_truth_component": "string",
    "verification_status": "string",
    "verified_correct": "boolean",
    "verified_incorrect": "boolean",
    "defect_count": "Int64",
}


def load_inspection_records() -> pd.DataFrame:
    """Load SQLite records into the analytics shape without mixing test and production labels."""
    rows = list_inspections()
    if not rows:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in RECORD_DTYPES.items()})

    normalized: list[dict[str, object]] = []
    for row in rows:
        # Generic columns represent current stations; legacy aliases retain
        # rows created before the station order was clarified.
        camera1_time = row.get("component_inference_time_ms") if row.get("component_inference_time_ms") is not None else row.get("camera1_inference_time_ms")
        camera2_time = row.get("quality_inference_time_ms") if row.get("quality_inference_time_ms") is not None else row.get("camera2_inference_time_ms")
        times = [float(value) for value in (camera1_time, camera2_time) if value is not None]
        component_prediction = row.get("component_prediction") or row.get("camera1_component_prediction")
        quality_prediction = row.get("quality_prediction") or row.get("camera2_quality_prediction")
        source_category = row.get("source_category")
        camera1_inspected = bool(row.get("camera1_inspected", False))
        camera2_inspected = bool(row.get("camera2_inspected", False))
        ground_truth = row.get("ground_truth_component")
        verified = row.get("verification_status") == "VERIFIED"
        has_verified_pair = bool(verified and component_prediction and ground_truth)
        verified_correct = (str(component_prediction).upper() == str(ground_truth).upper()) if has_verified_pair else None
        normalized.append({
            "inspection_id": row.get("inspection_id"),
            "component_id": row.get("component_id"),
            "timestamp": row.get("timestamp"),
            "image_name": row.get("image_name"),
            "quality_result": quality_prediction,
            "component_prediction": component_prediction,
            "confidence": row.get("camera1_confidence") if row.get("camera1_confidence") is not None else row.get("camera2_confidence"),
            "inference_time_ms": sum(times) / len(times) if times else None,
            "camera1_inference_time_ms": camera1_time,
            "camera2_inference_time_ms": camera2_time,
            "camera1_confidence": row.get("component_confidence") if row.get("component_confidence") is not None else row.get("camera1_confidence"),
            "camera2_confidence": row.get("quality_confidence") if row.get("quality_confidence") is not None else row.get("camera2_confidence"),
            "final_status": row.get("final_status"),
            "camera": "Camera 1" if camera1_inspected else ("Camera 2" if camera2_inspected else None),
            "camera1_inspected": camera1_inspected,
            "camera2_inspected": camera2_inspected,
            "batch_id": row.get("batch_id"),
            "source_category": source_category,
            "inspection_source": "Production" if source_category == "production" else "Test upload",
            "ground_truth_component": ground_truth,
            "verification_status": row.get("verification_status", "UNVERIFIED"),
            "verified_correct": verified_correct,
            "verified_incorrect": (not verified_correct) if verified_correct is not None else None,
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
    component_id: str = "",
) -> pd.DataFrame:
    """Filter records without changing the source frame or mixing source types."""
    filtered = records.copy()
    mask = pd.Series(True, index=filtered.index, dtype=bool)

    if inspection_source != "All sources":
        mask &= filtered["inspection_source"].eq(inspection_source).fillna(False)
    if camera != "All cameras":
        station_column = {"Camera 1": "camera1_inspected", "Camera 2": "camera2_inspected"}.get(camera)
        if station_column and station_column in filtered:
            mask &= filtered[station_column].fillna(False)
        else:
            mask &= filtered["camera"].eq(camera).fillna(False)
    if quality_result != "All results":
        mask &= filtered["quality_result"].eq(quality_result).fillna(False)
    if component_prediction != "All classes":
        mask &= filtered["component_prediction"].eq(component_prediction).fillna(False)
    if batch_id != "All batches":
        mask &= filtered["batch_id"].eq(batch_id).fillna(False)
    if component_id.strip():
        mask &= filtered["component_id"].astype("string").str.contains(component_id.strip(), case=False, na=False)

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
    if "verified_correct" in records.columns:
        outcomes = records["verified_correct"].dropna()
        if outcomes.empty:
            return None
        return float(outcomes.astype(bool).mean())
    verified = records.loc[records["verification_status"].eq("VERIFIED").fillna(False)]
    labeled = verified.dropna(subset=["component_prediction", "ground_truth_component"])
    if labeled.empty:
        return None
    predicted = labeled["component_prediction"].astype("string").str.upper()
    truth = labeled["ground_truth_component"].astype("string").str.upper()
    return float(predicted.eq(truth).mean())


def summarize_inspections(records: pd.DataFrame) -> dict[str, object]:
    """Calculate source, quality, class, verified-accuracy and latency metrics."""
    def count_equal(column: str, value: str) -> int:
        if column not in records:
            return 0
        return int(records[column].eq(value).fillna(False).sum())

    def mean_numeric(column: str) -> float | None:
        if column not in records:
            return None
        values = pd.to_numeric(records[column], errors="coerce").dropna()
        return float(values.mean()) if not values.empty else None

    quality_available = "quality_result" in records and records["quality_result"].notna().any()
    verified_pairs = records.get("verified_correct", pd.Series(dtype="boolean")).dropna()
    return {
        "total_inspections": int(len(records)),
        "production_inspections": count_equal("source_category", "production"),
        "test_inspections": count_equal("source_category", "test"),
        "quality_available": bool(quality_available),
        "ok_count": count_equal("quality_result", "OK") if quality_available else None,
        "not_ok_count": count_equal("quality_result", "NOT OK") if quality_available else None,
        "lh_count": count_equal("component_prediction", "LH"),
        "rh_count": count_equal("component_prediction", "RH"),
        "verified_correct_count": int(verified_pairs.astype(bool).sum()) if not verified_pairs.empty else None,
        "verified_incorrect_count": int((~verified_pairs.astype(bool)).sum()) if not verified_pairs.empty else None,
        "verified_accuracy": verified_component_accuracy(records),
        "average_camera1_inference_ms": mean_numeric("camera1_inference_time_ms"),
        "average_camera2_inference_ms": mean_numeric("camera2_inference_time_ms"),
        "reject_count": count_equal("final_status", "REJECT"),
        "hold_count": count_equal("final_status", "HOLD"),
    }

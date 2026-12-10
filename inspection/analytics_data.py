"""Typed inspection-record source and reusable filtering for Admin Analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd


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
    "defect_count": "Int64",
}


def load_inspection_records() -> pd.DataFrame:
    """Return current records; empty until a persistent source is connected."""
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in RECORD_DTYPES.items()})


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
    labeled = records.dropna(subset=["component_prediction", "ground_truth_component"])
    if labeled.empty:
        return None
    predicted = labeled["component_prediction"].astype("string").str.upper()
    truth = labeled["ground_truth_component"].astype("string").str.upper()
    return float(predicted.eq(truth).mean())

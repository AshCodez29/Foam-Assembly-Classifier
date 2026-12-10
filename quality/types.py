"""Small value types shared by the quality service and UI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityPrediction:
    quality_result: str
    decision: str
    ok_probability: float
    not_ok_probability: float
    confidence: float
    threshold: float
    minimum_confidence: float
    inference_time_ms: float
    model_version: str

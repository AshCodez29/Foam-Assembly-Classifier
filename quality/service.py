"""Stable quality-service API used by the Streamlit pages."""

from __future__ import annotations

from pathlib import Path

from quality.config import (
    BALANCED_THRESHOLD,
    HIGH_DEFECT_DETECTION_THRESHOLD,
    custom_threshold,
    initial_threshold_preset,
    minimum_prediction_confidence,
    model_path,
)
from quality.exceptions import QualityInferenceError, QualityModelError, QualityModelPending
from quality.types import QualityPrediction


def decide_quality(not_ok_probability: float, *, threshold: float = BALANCED_THRESHOLD, min_confidence: float | None = None) -> tuple[str, str, float]:
    """Lazily import the inference layer so UI imports stay lightweight."""
    from quality.inference import decide_quality as _decide_quality

    return _decide_quality(not_ok_probability, threshold=threshold, min_confidence=min_confidence)


def predict_quality(image: object, *, threshold: float = BALANCED_THRESHOLD, min_confidence: float | None = None) -> QualityPrediction:
    """Run the separate quality inference service on demand."""
    from quality.inference import predict_quality as _predict_quality

    return _predict_quality(image, threshold=threshold, min_confidence=min_confidence)


def quality_model_status() -> str:
    """Return checkpoint availability without fabricating runtime readiness."""
    path: Path = model_path()
    if not path.is_file():
        return "Missing weights"
    return "Checkpoint found · ResNet18"


def quality_model_version() -> str:
    """Load the checkpoint through the cached model loader and return its version."""
    from quality.model_loader import load_quality_model

    return load_quality_model().version


def minimum_quality_confidence() -> float:
    """Compatibility name for the configurable low-confidence review gate."""
    return minimum_prediction_confidence()


__all__ = [
    "BALANCED_THRESHOLD",
    "HIGH_DEFECT_DETECTION_THRESHOLD",
    "QualityInferenceError",
    "QualityModelError",
    "QualityModelPending",
    "QualityPrediction",
    "custom_threshold",
    "decide_quality",
    "initial_threshold_preset",
    "minimum_quality_confidence",
    "predict_quality",
    "quality_model_status",
    "quality_model_version",
]

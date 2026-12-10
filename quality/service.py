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
from quality.inference import QualityPrediction, decide_quality, predict_quality
from quality.model_loader import load_quality_model


def quality_model_status() -> str:
    """Return checkpoint availability without fabricating runtime readiness."""
    path: Path = model_path()
    if not path.is_file():
        return "Missing weights"
    return "Checkpoint found · ResNet18"


def quality_model_version() -> str:
    """Load the checkpoint through the cached model loader and return its version."""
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

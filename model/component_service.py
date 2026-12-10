"""Inference service for the existing Camera 1 LH/RH classifier."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

from PIL import Image

from model.classifier import (
    DEFAULT_WEIGHTS,
    ClassificationError,
    Prediction,
    get_classifier,
)


@dataclass(frozen=True)
class ComponentResult:
    """A thresholded classifier result plus timing and threshold metadata."""

    class_name: str
    confidence: float
    inference_time_ms: float
    minimum_confidence: float
    candidate_class: str

    @property
    def is_valid(self) -> bool:
        return self.class_name in {"LH", "RH"}


def minimum_component_confidence() -> float:
    """Read the valid class confidence threshold from the environment."""
    raw = os.environ.get("LH_RH_MIN_CONFIDENCE", "0.70")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.70
    return value if isfinite(value) and 0.0 <= value <= 1.0 else 0.70


def configured_weights_path() -> Path:
    """Return the configured checkpoint path without loading model weights."""
    return Path(os.environ.get("FOAM_LH_RH_WEIGHTS", str(DEFAULT_WEIGHTS))).expanduser()


def component_model_status() -> str:
    """Report checkpoint availability without claiming successful inference."""
    path = configured_weights_path()
    return "Available · checkpoint found" if path.is_file() else "Missing weights"


def component_model_version() -> str:
    """Describe the loaded checkpoint using its actual metadata and filename."""
    classifier = get_classifier()
    yaml_file = classifier.model.model.yaml.get("yaml_file", "YOLO classification")
    return f"{yaml_file} · {classifier.weights_path.name}"


def predict_component(image: Image.Image) -> ComponentResult:
    """Run one inference, converting low-confidence output to Uncertain."""
    threshold = minimum_component_confidence()
    classifier = get_classifier()
    started = perf_counter()
    prediction: Prediction = classifier.predict(image)
    elapsed_ms = (perf_counter() - started) * 1000.0
    class_name = prediction.class_name if prediction.confidence >= threshold else "Uncertain"
    return ComponentResult(
        class_name=class_name,
        confidence=prediction.confidence,
        inference_time_ms=elapsed_ms,
        minimum_confidence=threshold,
        candidate_class=prediction.class_name,
    )


__all__ = [
    "ClassificationError",
    "ComponentResult",
    "component_model_status",
    "component_model_version",
    "configured_weights_path",
    "minimum_component_confidence",
    "predict_component",
]

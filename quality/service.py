"""Quality-model service boundary, pending a trained OK/NOT OK checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

from PIL import Image


class QualityModelPending(RuntimeError):
    """Raised while the OK/NOT OK model has not been trained and configured."""


class QualityInferenceError(RuntimeError):
    """Raised when a configured quality model cannot produce a valid result."""


@dataclass(frozen=True)
class QualityPrediction:
    """Validated output contract for a future OK/NOT OK model adapter."""

    quality_result: str
    confidence: float
    inference_time_ms: float


def minimum_quality_confidence() -> float:
    """Read the HOLD threshold from environment with a safe default."""
    raw_value = os.getenv("QUALITY_MIN_CONFIDENCE", "0.80")
    try:
        value = float(raw_value)
    except ValueError:
        return 0.80
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else 0.80


def quality_model_status() -> str:
    """Return the current model state without attempting inference."""
    return "Pending Integration"


def predict_quality(image: Image.Image) -> QualityPrediction:
    """Run quality inference when a trained checkpoint is integrated.

    This implementation intentionally has no fallback or placeholder result.
    """
    if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
        raise QualityInferenceError("A valid decoded image is required for quality inference.")
    raise QualityModelPending("The OK/NOT OK model has not been trained or configured.")

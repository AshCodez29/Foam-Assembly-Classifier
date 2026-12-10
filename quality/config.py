"""Configuration for the trained foam OK / NOT OK classifier."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "Foam_Defect_Classification.v1i.folder" / "foam_okng_resnet18.pt"
MODEL_PATH_ENV = "FOAM_QUALITY_MODEL_PATH"
BALANCED_THRESHOLD = 0.50
HIGH_DEFECT_DETECTION_THRESHOLD = 0.0397
DEFAULT_MIN_PREDICTION_CONFIDENCE = 0.60
CLASS_TO_INDEX = {"OK": 0, "NOT OK": 1}
INDEX_TO_CLASS = {index: name for name, index in CLASS_TO_INDEX.items()}
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = (288, 224)


def model_path() -> Path:
    """Return the configured checkpoint path, resolved relative to cwd if needed."""
    return Path(os.environ.get(MODEL_PATH_ENV, str(DEFAULT_MODEL_PATH))).expanduser().resolve()


def minimum_prediction_confidence() -> float:
    """Confidence floor below which the inspection requires manual review."""
    try:
        configured = float(os.environ.get("QUALITY_MIN_PREDICTION_CONFIDENCE", str(DEFAULT_MIN_PREDICTION_CONFIDENCE)))
    except (TypeError, ValueError):
        return DEFAULT_MIN_PREDICTION_CONFIDENCE
    return configured if 0.0 <= configured <= 1.0 else DEFAULT_MIN_PREDICTION_CONFIDENCE


def initial_threshold_preset() -> str:
    """Read the startup preset while retaining Balanced as the normal default."""
    configured = os.environ.get("QUALITY_THRESHOLD_PRESET", "Balanced / Default")
    return configured if configured in {"Balanced / Default", "High Defect Detection", "Custom"} else "Balanced / Default"


def custom_threshold() -> float:
    try:
        configured = float(os.environ.get("QUALITY_CUSTOM_THRESHOLD", str(BALANCED_THRESHOLD)))
    except (TypeError, ValueError):
        return BALANCED_THRESHOLD
    return configured if 0.0 <= configured <= 1.0 else BALANCED_THRESHOLD

"""Safe, cached loading for the trained ResNet18 quality checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

from quality.config import INDEX_TO_CLASS, model_path
from quality.exceptions import QualityModelError, QualityModelPending


@dataclass(frozen=True)
class LoadedQualityModel:
    model: nn.Module
    device: torch.device
    image_size: tuple[int, int]
    classes: dict[int, str]
    checkpoint_threshold: float
    version: str


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _validate_classes(value: Any) -> dict[int, str]:
    if not isinstance(value, dict):
        raise QualityModelError("Checkpoint is missing its class-index mapping.")
    try:
        parsed = {int(index): str(name) for index, name in value.items()}
    except (TypeError, ValueError) as exc:
        raise QualityModelError("Checkpoint class mapping is invalid.") from exc
    if parsed != INDEX_TO_CLASS:
        raise QualityModelError(f"Unexpected quality class mapping: {parsed!r}")
    return parsed


@lru_cache(maxsize=2)
def load_quality_model(checkpoint: str | None = None) -> LoadedQualityModel:
    """Load the weights once per path using weights-only deserialization."""
    path = Path(checkpoint).expanduser().resolve() if checkpoint else model_path()
    if not path.is_file():
        raise QualityModelPending(f"Quality-model weights were not found: {path}")
    try:
        package = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise QualityModelError(f"Quality checkpoint could not be read safely: {exc}") from exc

    if not isinstance(package, dict) or not isinstance(package.get("state_dict"), dict):
        raise QualityModelError("Quality checkpoint does not contain a state_dict.")
    classes = _validate_classes(package.get("classes"))
    try:
        image_size = tuple(int(dimension) for dimension in package.get("img_size", ()))
        threshold = float(package["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise QualityModelError("Quality checkpoint is missing image-size or threshold metadata.") from exc
    if len(image_size) != 2 or min(image_size) <= 0 or not 0.0 <= threshold <= 1.0:
        raise QualityModelError("Quality checkpoint metadata is out of range.")

    try:
        # The notebook used torchvision ResNet18 with a single-logit head.
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
        model.load_state_dict(package["state_dict"], strict=True)
        device = _select_device()
        model.to(device).eval()
    except Exception as exc:
        raise QualityModelError(f"Quality model architecture or weights are incompatible: {exc}") from exc

    version = f"ResNet18 · {path.name}"
    return LoadedQualityModel(model, device, image_size, classes, threshold, version)

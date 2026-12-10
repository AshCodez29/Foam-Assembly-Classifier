"""Load and run the trained YOLOv8 foam handedness classifier."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageOps
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "foam_rh_lh" / "weights" / "best.pt"
EXPECTED_CLASSES = {"LH", "RH"}


class ClassificationError(RuntimeError):
    """Raised when model setup or image inference cannot be completed."""


@dataclass(frozen=True)
class Prediction:
    """Top prediction and class scores for one input image."""

    class_name: str
    class_index: int
    confidence: float
    class_probabilities: dict[str, float] | None


def _read_class_names(names: object) -> dict[int, str]:
    if isinstance(names, Mapping):
        try:
            parsed = {int(index): str(name) for index, name in names.items()}
        except (TypeError, ValueError) as exc:
            raise ClassificationError("The checkpoint has an invalid class mapping.") from exc
    elif isinstance(names, (list, tuple)):
        parsed = {index: str(name) for index, name in enumerate(names)}
    else:
        raise ClassificationError("The checkpoint does not expose a usable class mapping.")

    if not parsed or sorted(parsed) != list(range(len(parsed))):
        raise ClassificationError("The checkpoint class indices are not contiguous from zero.")
    if set(parsed.values()) != EXPECTED_CLASSES:
        raise ClassificationError(
            "Unexpected checkpoint classes: " + ", ".join(parsed[index] for index in sorted(parsed))
        )
    return parsed


class FoamClassifier:
    """A loaded YOLO classification model, ready for repeated predictions."""

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise ClassificationError(f"Model weights were not found: {self.weights_path}")

        try:
            self.model = YOLO(str(self.weights_path))
        except Exception as exc:
            raise ClassificationError(f"Could not load model weights: {exc}") from exc

        task = getattr(self.model, "task", None)
        if task != "classify":
            raise ClassificationError(
                f"Expected a YOLO classification model, but checkpoint task is {task!r}."
            )
        self.class_names = _read_class_names(getattr(self.model, "names", None))

    def predict(self, image: Image.Image) -> Prediction:
        """Classify a PIL image and return its top class and available scores."""
        if not isinstance(image, Image.Image):
            raise ClassificationError("Input must be a PIL.Image.Image instance.")
        if image.width <= 0 or image.height <= 0:
            raise ClassificationError("Input image has invalid dimensions.")

        try:
            prepared = ImageOps.exif_transpose(image).convert("RGB")
            result = self.model.predict(source=prepared, verbose=False)[0]
            probs = getattr(result, "probs", None)
            if probs is None:
                raise ClassificationError("The classification model returned no class probabilities.")

            class_index = int(probs.top1)
            if class_index not in self.class_names:
                raise ClassificationError(f"Model returned unknown class index {class_index}.")
            confidence = float(probs.top1conf)
            raw_scores = getattr(probs, "data", None)
            class_probabilities = None
            if raw_scores is not None:
                values = raw_scores.detach().cpu().tolist()
                if len(values) != len(self.class_names):
                    raise ClassificationError("Model scores do not match the checkpoint class mapping.")
                class_probabilities = {
                    self.class_names[index]: float(values[index])
                    for index in range(len(values))
                }

            return Prediction(
                class_name=self.class_names[class_index],
                class_index=class_index,
                confidence=confidence,
                class_probabilities=class_probabilities,
            )
        except ClassificationError:
            raise
        except Exception as exc:
            raise ClassificationError(f"Image inference failed: {exc}") from exc


@lru_cache(maxsize=1)
def get_classifier() -> FoamClassifier:
    """Return one process-cached classifier instance for repeated app calls."""
    weights_path = os.environ.get("FOAM_LH_RH_WEIGHTS", str(DEFAULT_WEIGHTS))
    return FoamClassifier(weights_path)


def predict_image(image: Image.Image) -> Prediction:
    """Classify a PIL image using the cached model instance."""
    return get_classifier().predict(image)

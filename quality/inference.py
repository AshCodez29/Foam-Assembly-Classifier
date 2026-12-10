"""Quality-model inference and configurable operating-threshold decisions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch
from PIL import Image

from quality.config import BALANCED_THRESHOLD, minimum_prediction_confidence
from quality.exceptions import QualityInferenceError, QualityModelError, QualityModelPending
from quality.model_loader import load_quality_model
from quality.preprocessing import evaluation_transform, prepare_image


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


def decide_quality(
    not_ok_probability: float,
    *,
    threshold: float = BALANCED_THRESHOLD,
    min_confidence: float | None = None,
) -> tuple[str, str, float]:
    """Apply the NOT OK threshold and keep low-confidence cases for review."""
    if not isfinite(not_ok_probability) or not 0.0 <= not_ok_probability <= 1.0:
        raise QualityInferenceError("The model returned an invalid NOT OK probability.")
    if not isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise QualityInferenceError("Quality threshold must be between zero and one.")
    confidence_floor = minimum_prediction_confidence() if min_confidence is None else min_confidence
    if not isfinite(confidence_floor) or not 0.0 <= confidence_floor <= 1.0:
        raise QualityInferenceError("Minimum prediction confidence must be between zero and one.")

    quality_result = "NOT OK" if not_ok_probability >= threshold else "OK"
    confidence = max(not_ok_probability, 1.0 - not_ok_probability)
    if confidence < confidence_floor:
        decision = "MANUAL REVIEW"
    else:
        decision = "REJECT" if quality_result == "NOT OK" else "ACCEPT"
    return quality_result, decision, confidence


def predict_quality(
    image: Image.Image,
    *,
    threshold: float = BALANCED_THRESHOLD,
    min_confidence: float | None = None,
) -> QualityPrediction:
    """Run the cached ResNet18 model and return both probabilities and decision."""
    try:
        bundle = load_quality_model()
    except QualityModelPending:
        raise
    except QualityModelError as exc:
        raise QualityInferenceError(str(exc)) from exc
    if not isinstance(image, Image.Image) or image.width < 1 or image.height < 1:
        raise QualityInferenceError("A valid decoded image is required for quality inference.")

    started = perf_counter()
    try:
        transform = evaluation_transform(bundle.image_size)
        tensor = prepare_image(image, transform).to(bundle.device)
        with torch.inference_mode():
            logit = bundle.model(tensor).reshape(-1)
            if logit.numel() != 1:
                raise QualityInferenceError("The quality model returned an unexpected output shape.")
            not_ok_probability = float(torch.sigmoid(logit[0]).detach().cpu().item())
        elapsed_ms = (perf_counter() - started) * 1000.0
        if not isfinite(not_ok_probability):
            raise QualityInferenceError("The quality model returned a non-finite probability.")
        quality_result, decision, confidence = decide_quality(
            not_ok_probability,
            threshold=threshold,
            min_confidence=min_confidence,
        )
        return QualityPrediction(
            quality_result=quality_result,
            decision=decision,
            ok_probability=1.0 - not_ok_probability,
            not_ok_probability=not_ok_probability,
            confidence=confidence,
            threshold=threshold,
            minimum_confidence=minimum_prediction_confidence() if min_confidence is None else min_confidence,
            inference_time_ms=elapsed_ms,
            model_version=bundle.version,
        )
    except QualityInferenceError:
        raise
    except Exception as exc:
        raise QualityInferenceError(f"Quality image inference failed: {exc}") from exc

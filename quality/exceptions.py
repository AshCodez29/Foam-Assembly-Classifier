"""Typed failures for quality-model setup and inference."""


class QualityModelPending(RuntimeError):
    """Raised when the configured quality checkpoint is unavailable."""


class QualityModelError(RuntimeError):
    """Raised when a checkpoint cannot be loaded or validated."""


class QualityInferenceError(RuntimeError):
    """Raised when an image cannot be processed or scored safely."""

"""Pillow decoding helpers that remain stable across Streamlit reruns."""

from __future__ import annotations

from io import BytesIO

from PIL import Image


# Ultralytics patches PIL.Image.open globally. Capture Pillow's opener when
# this module is first imported, before model.classifier imports Ultralytics.
_PIL_IMAGE_OPEN = Image.open


def open_image_bytes(image_bytes: bytes) -> Image.Image:
    """Open image bytes with Pillow's standard decoder."""
    return _PIL_IMAGE_OPEN(BytesIO(image_bytes))

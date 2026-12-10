"""Evaluation preprocessing copied from the quality-model training pipeline."""

from __future__ import annotations

from PIL import Image, ImageOps
from torchvision import transforms

from quality.config import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD


def evaluation_transform(image_size: tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Resize to (288, 224), tensorize, then apply ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])


def prepare_image(image: Image.Image, transform: transforms.Compose) -> "object":
    """Apply EXIF orientation, RGB conversion, and the notebook's eval transform."""
    if not isinstance(image, Image.Image) or image.width < 1 or image.height < 1:
        raise ValueError("A valid Pillow image is required.")
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    return transform(oriented).unsqueeze(0)

"""Traceable metric loading and safe metric derivation for the performance page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model_metrics(filename: str) -> dict[str, Any]:
    """Load a checked-in summary whose provenance is documented in the JSON."""
    if filename not in {"model1_metrics.json", "model2_metrics.json"}:
        raise ValueError("Unsupported evaluation summary.")
    with (PROJECT_ROOT / "evaluation" / filename).open(encoding="utf-8") as source:
        return json.load(source)


def artifact_path(value: str | None) -> Path | None:
    """Resolve a project-relative artifact path and return it only if present."""
    if not value:
        return None
    candidate = (PROJECT_ROOT / value).resolve()
    if not candidate.is_relative_to(PROJECT_ROOT) or not candidate.is_file():
        return None
    return candidate


def count_dataset_images(root: Path, classes: list[str]) -> dict[str, dict[str, int]]:
    """Count image files from split folders, excluding metadata/cache files."""
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    counts: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        split_path = root / split_name
        if not split_path.is_dir():
            split_path = root / ("valid" if split_name == "val" else split_name)
        if not split_path.is_dir():
            continue
        class_counts: dict[str, int] = {}
        class_directories = {path.name.strip().casefold().replace("_", " "): path for path in split_path.iterdir() if path.is_dir()}
        for class_name in classes:
            class_path = class_directories.get(class_name.strip().casefold().replace("_", " "))
            class_counts[class_name] = sum(
                item.is_file() and item.suffix.lower() in valid_extensions
                for item in class_path.iterdir()
            ) if class_path else 0
        counts[split_name] = class_counts
    return counts


def binary_threshold_metrics(matrix: list[list[int]]) -> dict[str, float | int]:
    """Calculate metrics with NOT_OK as positive from actual row/column counts."""
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Expected a 2 by 2 confusion matrix.")
    tp, fn = matrix[0]
    fp, tn = matrix[1]
    total = tp + fn + fp + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    ok_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "ok_recall": ok_recall,
        "accuracy": (tp + tn) / total if total else 0.0,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "total": total,
    }


def multiclass_metrics(matrix: list[list[int]], classes: list[str]) -> dict[str, Any]:
    """Derive per-class and macro metrics from an actual confusion matrix."""
    size = len(classes)
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("Confusion matrix size does not match its class list.")
    total = sum(sum(row) for row in matrix)
    per_class: dict[str, dict[str, float | int]] = {}
    for index, class_name in enumerate(classes):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(size))
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    macro = {
        metric: sum(float(scores[metric]) for scores in per_class.values()) / size
        for metric in ("precision", "recall", "f1")
    }
    return {
        "accuracy": sum(matrix[i][i] for i in range(size)) / total if total else 0.0,
        "evaluated_images": total,
        "per_class": per_class,
        "macro": macro,
    }


def load_training_history(value: str | None) -> pd.DataFrame:
    """Load real YOLO training history when the saved CSV exists."""
    path = artifact_path(value)
    if path is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeError):
        return pd.DataFrame()

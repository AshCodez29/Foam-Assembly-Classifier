"""Reusable, dark-theme Altair charts for model evaluation summaries."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd


def _chart(data: pd.DataFrame, height: int = 270) -> alt.Chart:
    return alt.Chart(data).properties(height=height).configure_view(stroke=None).configure_axis(
        labelColor="#a4a8b3",
        titleColor="#a4a8b3",
        gridColor="#2a303a",
        domainColor="#414957",
        tickColor="#414957",
    )


def confusion_heatmap(matrix: list[list[int]], labels: list[str], title: str) -> alt.Chart:
    rows = [
        {"Actual": labels[row], "Predicted": labels[column], "Count": matrix[row][column]}
        for row in range(len(labels))
        for column in range(len(labels))
    ]
    frame = pd.DataFrame(rows)
    color = alt.Color("Count:Q", title="Images", scale=alt.Scale(scheme="purples"), legend=None)
    base = alt.Chart(frame).properties(height=250)
    rect = base.mark_rect(cornerRadius=5, stroke="#202630", strokeWidth=2).encode(
        x=alt.X("Predicted:N", title="Predicted class", sort=labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", title="Actual class", sort=labels),
        color=color,
        tooltip=["Actual:N", "Predicted:N", "Count:Q"],
    )
    text = base.mark_text(fontSize=20, fontWeight="bold").encode(
        x=alt.X("Predicted:N", sort=labels),
        y=alt.Y("Actual:N", sort=labels),
        text=alt.Text("Count:Q"),
        color=alt.condition(alt.datum.Count > 0, alt.value("#ffffff"), alt.value("#c5cbd4")),
    )
    return (rect + text).properties(title=title).configure_view(stroke=None).configure_axis(
        labelColor="#a4a8b3", titleColor="#a4a8b3", gridColor="#2a303a", domainColor="#414957", tickColor="#414957"
    )


def dataset_distribution_chart(distribution: dict[str, dict[str, int]], classes: list[str]) -> alt.Chart:
    data = [
        {"Split": split.title(), "Class": class_name, "Images": counts.get(class_name, 0)}
        for split, counts in distribution.items()
        for class_name in classes
    ]
    frame = pd.DataFrame(data)
    return _chart(frame, 240).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Split:N", sort=["Train", "Validation", "Test"], title=None),
        y=alt.Y("Images:Q", title="Images", stack="zero"),
        color=alt.Color("Class:N", title=None, scale=alt.Scale(range=["#6d79ff", "#42a6cb"])),
        tooltip=["Split:N", "Class:N", "Images:Q"],
    )


def threshold_comparison_chart(thresholds: list[dict[str, Any]]) -> alt.Chart:
    rows = []
    for threshold in thresholds:
        scores = threshold["derived_metrics"]
        for metric, key in (("NOT_OK precision", "precision"), ("NOT_OK recall", "recall"), ("OK recall", "ok_recall"), ("Accuracy", "accuracy")):
            rows.append({"Operating point": threshold["name"], "Metric": metric, "Score": scores[key]})
    frame = pd.DataFrame(rows)
    return _chart(frame, 280).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Metric:N", sort=["NOT_OK recall", "NOT_OK precision", "OK recall", "Accuracy"], title=None, axis=alt.Axis(labelAngle=-20)),
        xOffset=alt.XOffset("Operating point:N"),
        y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("Operating point:N", title=None, scale=alt.Scale(range=["#6384ff", "#ee9d4a"])),
        tooltip=["Operating point:N", "Metric:N", alt.Tooltip("Score:Q", format=".1%")],
    )


def repeated_cv_chart(metrics: dict[str, dict[str, float]]) -> alt.Chart:
    rows = [
        {"Metric": name, "Mean": values["mean"], "Lower": max(0, values["mean"] - values["std"]), "Upper": min(1, values["mean"] + values["std"]), "Std dev": values["std"]}
        for name, values in metrics.items()
    ]
    frame = pd.DataFrame(rows)
    base = alt.Chart(frame).properties(height=290)
    bars = base.mark_bar(color="#647cff", cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=30).encode(
        x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=-24)),
        y=alt.Y("Mean:Q", title="Mean score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        tooltip=["Metric:N", alt.Tooltip("Mean:Q", format=".1%"), alt.Tooltip("Std dev:Q", format=".1%")],
    )
    errors = base.mark_rule(color="#e6eaf2", strokeWidth=2).encode(
        x=alt.X("Metric:N"),
        y=alt.Y("Lower:Q"),
        y2=alt.Y2("Upper:Q"),
    )
    return (bars + errors).configure_view(stroke=None).configure_axis(
        labelColor="#a4a8b3", titleColor="#a4a8b3", gridColor="#2a303a", domainColor="#414957", tickColor="#414957"
    )


def per_class_metric_chart(per_class: dict[str, dict[str, float | int]]) -> alt.Chart:
    frame = pd.DataFrame([
        {"Class": class_name, "Metric": label, "Score": values[key]}
        for class_name, values in per_class.items()
        for label, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"))
    ])
    return _chart(frame, 260).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Class:N", title=None, sort=list(per_class)),
        x=alt.X("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("Metric:N", title=None, scale=alt.Scale(range=["#6480ff", "#36b5a1", "#e9a149"])),
        yOffset=alt.YOffset("Metric:N"),
        tooltip=["Class:N", "Metric:N", alt.Tooltip("Score:Q", format=".1%")],
    )


def training_history_chart(history: pd.DataFrame, *, metric: str) -> alt.Chart:
    if metric == "accuracy" and "metrics/accuracy_top1" in history:
        accuracy = history[["epoch", "metrics/accuracy_top1"]].rename(columns={"metrics/accuracy_top1": "Value"})
        accuracy["Series"] = "Validation top-1 accuracy"
        series = accuracy
        y_title = "Validation accuracy"
    else:
        series = pd.DataFrame({
            "Epoch": history["epoch"],
            "Train loss": history["train/loss"],
            "Validation loss": history["val/loss"],
        }).melt("Epoch", var_name="Series", value_name="Value")
        y_title = "Loss"
    return _chart(series, 260).mark_line(strokeWidth=2.4, point=True).encode(
        x=alt.X("Epoch:Q", title="Epoch", scale=alt.Scale(zero=False)),
        y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(zero=True)),
        color=alt.Color("Series:N", title=None, scale=alt.Scale(range=["#6b86ff", "#e9a24a", "#42b99d"])),
        tooltip=["Epoch:Q", "Series:N", alt.Tooltip("Value:Q", format=".3f")],
    )

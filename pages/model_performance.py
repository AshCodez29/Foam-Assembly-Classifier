"""Dedicated, artifact-backed performance page for both foam classifiers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.performance_data import (
    PROJECT_ROOT,
    artifact_path,
    binary_threshold_metrics,
    count_dataset_images,
    load_model_metrics,
    load_training_history,
    multiclass_metrics,
)
from ui.components import render_header, render_placeholder
from ui.performance_charts import (
    confusion_heatmap,
    dataset_distribution_chart,
    per_class_metric_chart,
    repeated_cv_chart,
    threshold_comparison_chart,
    training_history_chart,
)


@st.cache_data(show_spinner=False)
def _model1_data() -> dict:
    return load_model_metrics("model1_metrics.json")


@st.cache_data(show_spinner=False)
def _model2_data() -> dict:
    return load_model_metrics("model2_metrics.json")


render_header(
    "Model assurance",
    "Model Performance & Evaluation",
    "Quantitative evaluation of the automotive foam inspection and orientation classification models.",
    "PRELIMINARY",
    "pending",
)
st.warning(
    "PRELIMINARY PROOF-OF-CONCEPT EVALUATION — SELF-GENERATED DATASET. "
    "These results demonstrate preliminary model feasibility. Industrial performance must be validated using representative production data supplied by the industry partner.",
    icon="⚠️",
)

model1 = _model1_data()
model2 = _model2_data()
matrix1_labels = model1["threshold_evaluations"][0]["matrix_class_order"]
model1_thresholds = [
    {**item, "derived_metrics": binary_threshold_metrics(item["confusion_matrix_actual_rows_predicted_columns"])}
    for item in model1["threshold_evaluations"]
]
matrix2 = model2["confusion_matrix_actual_rows_predicted_columns"]
model2_metrics = multiclass_metrics(matrix2, model2["confusion_matrix_class_order"])
model1_split_counts = count_dataset_images(PROJECT_ROOT / "Foam_Defect_Classification.v1i.folder", model1["classes"])
model2_split_counts = count_dataset_images(PROJECT_ROOT / "dataset", model2["classes"])
model2_history = load_training_history(model2.get("training_history_csv"))

overview_tab, quality_tab, component_tab, comparison_tab = st.tabs([
    "Overview",
    "Model 1 · Quality Inspection",
    "Model 2 · LH/RH Classification",
    "Comparative Analysis",
])

with overview_tab:
    st.subheader("Evaluation overview")
    overview_cols = st.columns(4)
    overview_cols[0].metric("Models", "2", "Two trained classifiers in the sequential workflow")
    overview_cols[1].metric("Quality dataset", f"{model1['dataset_size']} images", "Self-generated; repeated grouped cross-validation")
    overview_cols[2].metric("LH/RH dataset", f"{sum(sum(v.values()) for v in model2_split_counts.values())} images", "Counts read from the current train / val / test folders")
    overview_cols[3].metric("LH/RH test set", f"{model2_metrics['evaluated_images']} images", "Single held-out test evaluation recorded in Test.txt")

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("**Model 1 · Foam Quality Inspection**")
        st.write("Task", model1["task"])
        st.write("Architecture", model1["architecture"])
        st.write("Framework", model1["framework"])
        st.write("Evaluation", model1["evaluation_method"])
        st.caption("40 images total. Cross-validation and pooled out-of-fold metrics are presented separately below.")
    with right, st.container(border=True):
        st.markdown("**Model 2 · LH/RH Component Classification**")
        st.write("Task", model2["task"])
        st.write("Architecture", model2["architecture"])
        st.write("Framework", model2["framework"])
        st.write("Evaluation", model2["evaluation_method"])
        st.caption("The saved test evaluation covers 12 held-out images. Do not compare it as an equivalent methodology to Model 1 cross-validation.")

    st.markdown("**Industrial inspection sequence**")
    flow = st.columns([1, .35, 1, .35, 1, .35, 1])
    flow[0].metric("Stage 1 · Camera 2", "Quality", "OK / NOT_OK acceptance gate")
    flow[1].markdown("<div style='text-align:center;padding-top:1.8rem;color:#7c8cff;font-size:1.5rem'>→</div>", unsafe_allow_html=True)
    flow[2].metric("Accepted parts", "Continue", "NOT_OK parts are rejected; uncertain results are held")
    flow[3].markdown("<div style='text-align:center;padding-top:1.8rem;color:#7c8cff;font-size:1.5rem'>→</div>", unsafe_allow_html=True)
    flow[4].metric("Stage 2 · Camera 1", "LH / RH", "Orientation classification")
    flow[5].markdown("<div style='text-align:center;padding-top:1.8rem;color:#7c8cff;font-size:1.5rem'>→</div>", unsafe_allow_html=True)
    flow[6].metric("Line decision", "PROCEED / HOLD", "Mechanical sorting is not connected")

    st.caption("Method sources: task-supplied grouped-CV and threshold summaries for Model 1; Test.txt, the saved confusion-matrix image, training results.csv, and current split folders for Model 2.")

with quality_tab:
    st.subheader("Model 1 · Foam Quality Inspection")
    st.caption(f"{model1['architecture']} · {model1['dataset_size']} images · {model1['evaluation_method']}")
    balanced = model1_thresholds[0]["derived_metrics"]
    pooled = model1["pooled_out_of_fold"]
    cards = st.columns(5)
    cards[0].metric("Accuracy · threshold 0.50", f"{balanced['accuracy']:.1%}")
    cards[1].metric("NOT_OK precision", f"{balanced['precision']:.1%}")
    cards[2].metric("NOT_OK recall", f"{balanced['recall']:.1%}")
    cards[3].metric("Pooled OOF ROC-AUC", f"{pooled['ROC-AUC']:.3f}")
    cards[4].metric("Pooled OOF PR-AUC", f"{pooled['PR-AUC']:.3f}")
    st.caption("The first three cards are derived from the supplied threshold-0.50 pooled out-of-fold confusion counts. AUC cards are pooled out-of-fold summaries.")

    st.markdown("**Threshold confusion matrices · pooled out-of-fold counts**")
    matrix_cols = st.columns(2, gap="large")
    for column, item in zip(matrix_cols, model1_thresholds):
        with column, st.container(border=True):
            threshold = item["threshold"]
            st.markdown(f"**{item['name']} · NOT_OK threshold {threshold:g}**")
            st.altair_chart(
                confusion_heatmap(item["confusion_matrix_actual_rows_predicted_columns"], matrix1_labels, "Actual class × predicted class"),
                use_container_width=True,
            )
            metrics = item["derived_metrics"]
            st.caption(
                f"NOT_OK precision {metrics['precision']:.1%} · NOT_OK recall {metrics['recall']:.1%} · "
                f"OK recall {metrics['ok_recall']:.1%} · accuracy {metrics['accuracy']:.1%}"
            )
    if artifact_path(model1.get("original_confusion_matrix_image")) is None:
        st.info("No original Model 1 confusion-matrix image is present. The heatmaps above are recreated from the task-supplied numerical pooled out-of-fold counts.", icon="ℹ️")

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left, st.container(border=True):
        st.markdown("**Repeated grouped-CV metrics · mean ± standard deviation**")
        st.altair_chart(repeated_cv_chart(model1["repeated_grouped_cv"]), use_container_width=True)
        st.caption("Three repeated grouped evaluation runs. These means are distinct from pooled out-of-fold metrics and threshold counts.")
    with chart_right, st.container(border=True):
        st.markdown("**Operating threshold comparison**")
        st.altair_chart(threshold_comparison_chart(model1_thresholds), use_container_width=True)
        st.caption("Reducing the NOT_OK threshold catches more defects, while increasing false rejections of OK parts.")

    st.markdown("**Dataset distribution**")
    if model1_split_counts:
        actual_total = sum(sum(split.values()) for split in model1_split_counts.values())
        if actual_total != model1["dataset_size"]:
            st.warning(f"The checked-in task summary lists {model1['dataset_size']} images, while the current folders contain {actual_total}. The chart uses the files currently present.")
        dataset_col, balance_col = st.columns([1.3, 1], gap="large")
        with dataset_col, st.container(border=True):
            st.altair_chart(dataset_distribution_chart(model1_split_counts, model1["classes"]), use_container_width=True)
        with balance_col, st.container(border=True):
            st.markdown("**Observed split counts**")
            st.dataframe(pd.DataFrame([{"Split": split.title(), **counts, "Total": sum(counts.values())} for split, counts in model1_split_counts.items()]), hide_index=True, use_container_width=True)
    else:
        render_placeholder("Dataset unavailable", "Model 1 split folders were not found at the configured project path.")

    st.markdown("**Score-dependent curves**")
    st.info("ROC and precision-recall curve points are unavailable because prediction-level scores and labels were not supplied. AUC summaries are shown above; no curves are synthesized from those summary values.", icon="ℹ️")
    st.caption("PRELIMINARY PROOF-OF-CONCEPT · self-generated 40-image dataset · not industrial validation.")

with component_tab:
    st.subheader("Model 2 · LH/RH Component Classification")
    st.caption(f"{model2['architecture']} · {model2['framework']} · held-out test evaluation")
    macro = model2_metrics["macro"]
    cards = st.columns(5)
    cards[0].metric("Test accuracy", f"{model2_metrics['accuracy']:.1%}", "11 / 12 correct in the recorded held-out test evaluation")
    cards[1].metric("Macro precision", f"{macro['precision']:.1%}", "Derived from saved confusion-matrix counts")
    cards[2].metric("Macro recall", f"{macro['recall']:.1%}", "Derived from saved confusion-matrix counts")
    cards[3].metric("Macro F1", f"{macro['f1']:.1%}", "Derived from saved confusion-matrix counts")
    cards[4].metric("Evaluated images", str(model2_metrics["evaluated_images"]))

    matrix_path = artifact_path(model2.get("confusion_matrix_original_image"))
    original_col, recreated_col = st.columns(2, gap="large")
    with original_col, st.container(border=True):
        st.markdown("**Original saved YOLOv8 confusion matrix**")
        if matrix_path:
            st.image(str(matrix_path), caption="Original saved output · Test.txt records the test split and 12 evaluated images.", use_container_width=True)
        else:
            st.info("Original confusion-matrix image is unavailable.", icon="ℹ️")
    with recreated_col, st.container(border=True):
        st.markdown("**Interactive confusion matrix · counts read from original image**")
        st.altair_chart(confusion_heatmap(matrix2, model2["confusion_matrix_class_order"], "Actual class × predicted class"), use_container_width=True)
        st.caption("The original YOLO image labels true class on x and predicted class on y; this chart presents actual rows and predicted columns.")

    st.markdown("**Per-class performance**")
    perf_col, table_col = st.columns([1.15, 1], gap="large")
    with perf_col, st.container(border=True):
        st.altair_chart(per_class_metric_chart(model2_metrics["per_class"]), use_container_width=True)
    with table_col, st.container(border=True):
        rows = [{"Class": name, **values} for name, values in model2_metrics["per_class"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.1%"),
            "recall": st.column_config.NumberColumn("Recall", format="%.1%"),
            "f1": st.column_config.NumberColumn("F1-score", format="%.1%"),
            "support": st.column_config.NumberColumn("Test support", format="%d"),
        })
    st.caption("Per-class precision, recall, and F1 are calculated from the saved 2×2 test confusion matrix; they are not read from a separate classification report.")

    st.markdown("**Dataset and training history**")
    if model2_split_counts:
        actual_total = sum(sum(split.values()) for split in model2_split_counts.values())
        st.write(f"Current split folders contain {actual_total} images: train {sum(model2_split_counts.get('train', {}).values())}, validation {sum(model2_split_counts.get('val', {}).values())}, test {sum(model2_split_counts.get('test', {}).values())}.")
        st.altair_chart(dataset_distribution_chart(model2_split_counts, model2["classes"]), use_container_width=True)
    aug = model2["augmentation_documented"]
    st.caption(f"Documented augmentation: rotations ±{aug['degrees']}°, translation {aug['translate']}, scale {aug['scale']}, HSV saturation {aug['hsv_s']}, brightness {aug['hsv_v']}; horizontal and vertical flips disabled. Mirrored LH/RH pairs were grouped into the same split per the dataset-preparation script.")
    if not model2_history.empty and {"epoch", "train/loss", "val/loss"}.issubset(model2_history.columns):
        left, right = st.columns(2, gap="large")
        with left, st.container(border=True):
            st.markdown("**Training and validation loss**")
            st.altair_chart(training_history_chart(model2_history, metric="loss"), use_container_width=True)
        if "metrics/accuracy_top1" in model2_history:
            with right, st.container(border=True):
                st.markdown("**Validation top-1 accuracy by epoch**")
                st.altair_chart(training_history_chart(model2_history, metric="accuracy"), use_container_width=True)
                st.caption("Epoch history is validation data, not test accuracy. The test card above uses the separate held-out evaluation.")
    else:
        st.info("Training history is unavailable.", icon="ℹ️")

    st.markdown("**Error and confidence analysis**")
    off_diagonal = sum(matrix2[row][col] for row in range(2) for col in range(2) if row != col)
    st.info(f"The saved test matrix contains {off_diagonal} incorrect prediction. Per-image test filenames and confidence scores are not available, so the earlier reported LH example cannot be confirmed or illustrated here.", icon="ℹ️")
    st.info("ROC-AUC, PR-AUC, prediction-confidence distribution, and per-image error details are not available without saved prediction scores and labels.", icon="ℹ️")

with comparison_tab:
    st.subheader("Comparative Model Analysis")
    quality_default = model1_thresholds[0]["derived_metrics"]
    compare_rows = [
        ("Model name", model1["model_name"], model2["model_name"]),
        ("Task", model1["task"], model2["task"]),
        ("Classes", "OK / NOT_OK", "LH / RH"),
        ("Framework", model1["framework"], model2["framework"]),
        ("Dataset size", f"{model1['dataset_size']} images", f"{sum(sum(v.values()) for v in model2_split_counts.values())} images"),
        ("Architecture", model1["architecture"], model2["architecture"]),
        ("Evaluation methodology", "Repeated grouped CV + pooled OOF; default threshold point", "Held-out test split; one recorded test evaluation"),
        ("Evaluation sample", "40 images · grouped cross-validation", f"{model2_metrics['evaluated_images']} test images"),
        ("Accuracy", f"{quality_default['accuracy']:.1%} · OOF at threshold 0.50", f"{model2_metrics['accuracy']:.1%} · held-out test"),
        ("Precision", f"{quality_default['precision']:.1%} · NOT_OK, OOF threshold 0.50", f"{macro['precision']:.1%} · macro test"),
        ("Recall", f"{quality_default['recall']:.1%} · NOT_OK, OOF threshold 0.50", f"{macro['recall']:.1%} · macro test"),
        ("F1-score", f"{quality_default['f1']:.1%} · derived from OOF matrix", f"{macro['f1']:.1%} · macro test matrix"),
        ("ROC-AUC / PR-AUC", f"{model1['pooled_out_of_fold']['ROC-AUC']:.3f} / {model1['pooled_out_of_fold']['PR-AUC']:.3f} · pooled OOF", "Not available · no score-level test output"),
    ]
    compare = pd.DataFrame(compare_rows, columns=["Parameter", "Model 1 · Quality", "Model 2 · LH/RH"])
    st.dataframe(compare, hide_index=True, use_container_width=True)
    st.warning("This table is descriptive, not a head-to-head benchmark: Model 1 values use grouped cross-validation / pooled out-of-fold data, while Model 2 values use one 12-image held-out test split.", icon="⚠️")

    st.markdown("**Role in the industrial pipeline**")
    role_cols = st.columns(2, gap="large")
    with role_cols[0], st.container(border=True):
        st.markdown("**Model 1 · Quality acceptance**")
        st.write("Determines whether a foam component satisfies the quality acceptance criteria. It runs first; NOT_OK rejects, while low-confidence results require manual review.")
    with role_cols[1], st.container(border=True):
        st.markdown("**Model 2 · Orientation**")
        st.write("Runs only after a quality ACCEPT and determines whether the component is Left-Hand or Right-Hand. The mechanical sorter is not connected.")

    st.markdown("**Method and limitations**")
    st.markdown(
        "- Model 1 dataset counts and repeated-CV / threshold metrics come from values explicitly supplied with this task; split counts were also checked against the current files.\n"
        "- Model 2 test accuracy and model details come from `Test.txt`; its original confusion image is `runs/foam_rh_lh/confusion_matrix.png`. Per-class metrics are calculated from that saved matrix.\n"
        "- Model 2 split sizes are counted from the current image folders; training curves use the saved `runs/foam_rh_lh/results.csv`.\n"
        "- No score-level labels are available to reconstruct ROC/PR curves or confidence distributions."
    )
    st.error("These results demonstrate preliminary model feasibility. Industrial performance must be validated using representative production data supplied by the industry partner.")

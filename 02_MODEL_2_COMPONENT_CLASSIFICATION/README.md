# Model 2 · Component Classification

Logical home for RH / LH source images, dataset splits, the existing YOLOv8 classification checkpoints, and model utilities.

Dataset folders and checkpoint files in this structure are relative links to the existing root-level data and `runs/foam_rh_lh/weights/` artifacts. The underlying images and weights remain at their original paths and are unchanged. The application continues using the existing project-relative YOLO checkpoint configuration.

`metrics/results.csv` and `results/{confusion_matrix.png,results.png}` also link to the existing Ultralytics outputs under `runs/foam_rh_lh/`. Other metric and plot files in the reference layout are not present, so none were invented.

The checkpoint class names are read from model metadata at load time and validated as LH/RH. The low-confidence policy remains HOLD.

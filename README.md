# AI-Based Foam Component Inspection Dashboard

A Streamlit dashboard for automotive foam image inspection. The quality stage uses the supplied trained ResNet18 checkpoint for **OK/NOT OK**. The existing YOLOv8 checkpoint remains the **LH/RH** component classifier.

## Features

- Single-image upload with preview and classification confidence.
- Optional browser camera still capture.
- Multi-image batch classification with per-image results and progress.
- Camera 1 quality inspection with configurable decision thresholds and manual-review gating.
- Camera 2 single, batch, and camera capture LH/RH classification with confidence thresholding.
- Quality probabilities and operating decisions are stored with the selected threshold.
- SQLite inspection history shared across the quality and component-classification pages.
- Test and Production records are tagged separately; uploads default to Test.
- Ground-truth labels are stored separately from model predictions, and accuracy is limited to verified records.
- Image files are stored outside SQLite; database rows retain safe file references rather than image blobs.

## Setup

Use a Python environment supported by PyTorch and Ultralytics. From the project root, create and activate a virtual environment, then install the dashboard dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of the `source` command.

The application expects the trained weights at:

```text
runs/foam_rh_lh/weights/best.pt
```

The checkpoint is a YOLOv8n classification model. Its class mapping is read and validated when loaded; the currently discovered mapping is index `0` = `LH` and index `1` = `RH`. The dashboard does not train or alter the model.

The quality checkpoint defaults to `Foam_Defect_Classification.v1i.folder/foam_okng_resnet18.pt`. Override it with `FOAM_QUALITY_MODEL_PATH`. Its metadata is validated at load time (ResNet18 binary logit, index `0` = `OK`, index `1` = `NOT OK`; 288 × 224 evaluation input). PyTorch and torchvision must be installed for this model.

## Run

From the project root with the virtual environment active:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Use **Quality Inspection** first (Camera 1), then continue the same image and inspection ID to **Component Classification** (Camera 2). Independent classification-page inputs remain HOLD until a saved ACCEPT quality decision exists. Analytics reads the shared SQLite inspection store.

The default quality operating point is NOT OK threshold `0.50`. Select **High Defect Detection** (`0.0397`) to favor NOT OK recall, with a higher false-rejection tradeoff, or choose a custom threshold. Predictions below `QUALITY_MIN_PREDICTION_CONFIDENCE` (default `0.60`) are sent to manual review. These thresholds require validation against representative production data.

Camera capture uses Streamlit's [`st.camera_input`](https://docs.streamlit.io/develop/api-reference/widgets/st.camera_input) browser camera widget and requires browser permission. For remote hosting, camera access generally requires a secure HTTPS origin; localhost is suitable for local development. Camera capture is a still-image operation, not continuous video.

## Project structure

```text
app.py                                Streamlit dashboard
model/
  classifier.py                       Cached YOLOv8 loading and PIL inference
  component_service.py                 Camera 2 inference service and confidence threshold
inspection/
  image_io.py                          Safe Pillow decoding for dashboard inputs
  database.py                          Shared SQLite records and external image references
  analytics_data.py                    Database-backed analytics data and filters
quality/
  config.py                             Quality-model path and threshold configuration
  model_loader.py                       Cached, metadata-validated ResNet18 checkpoint loader
  inference.py                          Separate preprocessing/inference/decision service
  evaluation.py                         Supplied preliminary evaluation summary
ui/workflow.py                          Reusable inspection-line status graphic
requirements.txt                       Dashboard/runtime dependencies
runs/foam_rh_lh/weights/best.pt         Existing trained checkpoint
dataset/                               Existing train/validation/test images
train_classifier.py                    Existing training/evaluation script
prepare_dataset.py                     Existing dataset preparation script
```

Training and dataset-preparation scripts are listed for project context; they are not needed to run the dashboard. Do not run them as part of dashboard startup.

## History and data handling

Inspection records are stored in `data/inspections.sqlite3` by default. Image files are stored in the adjacent `data/inspection_images/` directory, and SQLite stores their paths rather than image blobs. Both paths can be configured with `FOAM_INSPECTION_DB` and `FOAM_INSPECTION_IMAGE_DIR`. Runtime database and image files are excluded from Git.

Camera 1 quality inspection creates the inspection ID and record. Camera 2 reuses that ID and image on a Page 2 handoff; independent Camera 2 uploads create records that remain on HOLD until quality ACCEPT exists. Batch items receive distinct inspection IDs and share a batch ID. The default Test category remains separate from Production in Admin Analytics. Ground-truth values are optional and never replace predictions; verified accuracy includes only verified records with an actual component label.

## Known limitations

- The model has only two outputs: LH and RH. Confidence is the model's class score, not a guarantee that the result is correct.
- The supplied quality-model evaluation is preliminary and based on a self-generated 40-image dataset; it does not establish real-world production performance. Its repeated grouped-CV summaries and pooled out-of-fold values are labelled separately in Admin Analytics.
- The dashboard and camera capture require installing the dependencies in `requirements.txt`. A physical camera must be available to the browser and permission must be granted.
- A live browser/device check was unavailable in the development environment used for the final audit; dashboard flows were exercised headlessly with real checkpoint inference.
- The quality model and LH/RH classifier are software inference stages. The mechanical sorter, physical cameras, and indicator lights/controllers are not connected.
- Before production use, validate both models and selected thresholds on representative production images with independent ground truth.

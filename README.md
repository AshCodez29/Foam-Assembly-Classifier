# AI-Based Foam Component Inspection Dashboard

A Streamlit dashboard for automotive foam image inspection. It uses the existing YOLOv8 checkpoint for **LH/RH** component classification. The OK/NOT OK quality model remains pending integration.

## Features

- Single-image upload with preview and classification confidence.
- Optional browser camera still capture.
- Multi-image batch classification with per-image results and progress.
- Camera 2 quality inspection frontend with explicit pending-model behavior.
- Camera 1 single, batch, and camera capture classification with confidence thresholding.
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

## Run

From the project root with the virtual environment active:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Use **Quality Inspection** for Camera 2 intake and **Component Classification** for the trained LH/RH model. Analytics reads the shared SQLite inspection store. The OK/NOT OK model is pending, so it produces no quality predictions and cannot enable the Page 2 continuation yet.

Camera capture uses Streamlit's [`st.camera_input`](https://docs.streamlit.io/develop/api-reference/widgets/st.camera_input) browser camera widget and requires browser permission. For remote hosting, camera access generally requires a secure HTTPS origin; localhost is suitable for local development. Camera capture is a still-image operation, not continuous video.

## Project structure

```text
app.py                                Streamlit dashboard
model/
  classifier.py                       Cached YOLOv8 loading and PIL inference
  __init__.py                          Classifier exports
inspection/
  image_io.py                          Safe Pillow decoding for dashboard inputs
  database.py                          Shared SQLite records and external image references
  analytics_data.py                    Database-backed analytics data and filters
model/
  component_service.py                 Camera 1 inference service and confidence threshold
requirements.txt                       Dashboard/runtime dependencies
runs/foam_rh_lh/weights/best.pt         Existing trained checkpoint
dataset/                               Existing train/validation/test images
train_classifier.py                    Existing training/evaluation script
prepare_dataset.py                     Existing dataset preparation script
```

Training and dataset-preparation scripts are listed for project context; they are not needed to run the dashboard. Do not run them as part of dashboard startup.

## History and data handling

Inspection records are stored in `data/inspections.sqlite3` by default. Image files are stored in the adjacent `data/inspection_images/` directory, and SQLite stores their paths rather than image blobs. Both paths can be configured with `FOAM_INSPECTION_DB` and `FOAM_INSPECTION_IMAGE_DIR`. Runtime database and image files are excluded from Git.

Camera 2 creates the inspection ID and record. Camera 1 uses that same ID for a Page 2 handoff; independent Camera 1 uploads create their own records. Batch items receive distinct inspection IDs and share a batch ID. The default Test category remains separate from Production in Admin Analytics. Ground-truth values are optional and never replace predictions; verified accuracy includes only verified records with an actual component label.

## Known limitations

- The model has only two outputs: LH and RH. Confidence is the model's class score, not a guarantee that the result is correct.
- The previously reported evaluation was 11 correct out of 12 test images (91.7%). The test set is small and LH images were synthetically mirrored, so this result does not establish real-world production performance.
- The dashboard and camera capture require installing the dependencies in `requirements.txt`. A physical camera must be available to the browser and permission must be granted.
- A live browser/device check was unavailable in the development environment used for the final audit; dashboard flows were exercised headlessly with real checkpoint inference.
- The OK/NOT OK model has not been trained or integrated, so quality outcomes remain pending and the workflow cannot claim a complete two-stage pass.
- No physical indicator lights or controllers are connected.

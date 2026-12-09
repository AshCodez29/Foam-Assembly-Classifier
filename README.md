# AI-Based Foam Component Inspection Dashboard

A Streamlit dashboard for classifying automotive foam component images as **LH** (left-hand) or **RH** (right-hand) with the project's existing YOLOv8 classification checkpoint.

The dashboard performs handedness classification only. It does not detect defects, inspect adhesive or alignment, or make accepted/rejected or other quality decisions.

## Features

- Single-image upload with preview and classification confidence.
- Optional browser camera still capture.
- Multi-image batch classification with per-image results and progress.
- Simulated LH and RH indicator lights that show the predicted class.
- Session-only inspection history with summary statistics and CSV exports.
- Per-image error handling and duplicate suppression across Streamlit reruns.
- Uploaded image bytes are not copied into inspection-history records or written to disk by the dashboard.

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

Open the local URL printed by Streamlit. In the Image input panel, choose **File upload** or **Camera capture**. Select or capture one image, then choose **Run Classification**. Use the Batch classification section for multiple JPG, JPEG, or PNG images. CSV buttons download the current batch or the session inspection history to the browser.

Camera capture uses Streamlit's [`st.camera_input`](https://docs.streamlit.io/develop/api-reference/widgets/st.camera_input) browser camera widget and requires browser permission. For remote hosting, camera access generally requires a secure HTTPS origin; localhost is suitable for local development. Camera capture is a still-image operation, not continuous video.

## Project structure

```text
app.py                                Streamlit dashboard
model/
  classifier.py                       Cached YOLOv8 loading and PIL inference
  __init__.py                          Classifier exports
inspection/
  image_io.py                          Safe Pillow decoding for dashboard inputs
requirements.txt                       Dashboard/runtime dependencies
runs/foam_rh_lh/weights/best.pt         Existing trained checkpoint
dataset/                               Existing train/validation/test images
train_classifier.py                    Existing training/evaluation script
prepare_dataset.py                     Existing dataset preparation script
```

Training and dataset-preparation scripts are listed for project context; they are not needed to run the dashboard. Do not run them as part of dashboard startup.

## History and data handling

Inspection history and batch result metadata live in the active Streamlit session. History is cleared when that session ends unless exported. Use **Export history CSV** or **Export batch results as CSV** to download a report. **Clear history** asks for confirmation before removing the session history. The app stores filenames, predictions, confidence values, timestamps, errors, and content hashes in session state; it does not retain uploaded image bytes in history records.

## Known limitations

- The model has only two outputs: LH and RH. Confidence is the model's class score, not a guarantee that the result is correct.
- The previously reported evaluation was 11 correct out of 12 test images (91.7%). The test set is small and LH images were synthetically mirrored, so this result does not establish real-world production performance.
- The dashboard and camera capture require installing the dependencies in `requirements.txt`. A physical camera must be available to the browser and permission must be granted.
- A live browser/device check was unavailable in the development environment used for the final audit; dashboard flows were exercised headlessly with real checkpoint inference.
- History is session-scoped, not a persistent database. A new session starts with an empty history.
- No physical indicator lights, controllers, defect detection, or quality acceptance/rejection logic are implemented.

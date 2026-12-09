# Automotive Foam Inspection Project Audit

Audit date: 2026-12-09

This was a read-only audit except for creating this document. No training, dataset preparation, image transformation, or inference scripts were run. The existing trained checkpoint was opened only to inspect its stored model metadata. No model or data files were changed.

## Existing project structure

```text
.
├── app.py                              Existing single-page Streamlit LH/RH UI
├── model/
│   ├── __init__.py                     Classifier exports
│   └── classifier.py                   YOLO loading and PIL image inference
├── inspection/
│   ├── __init__.py
│   └── image_io.py                     Pillow image-byte decoding helper
├── runs/
│   ├── foam_rh_lh/
│   │   ├── args.yaml                   Prior training configuration
│   │   ├── results.csv / results.png   Training artifacts
│   │   ├── confusion-matrix artifacts
│   │   └── weights/{best,last}.pt      Trained LH/RH checkpoints
│   └── classify/                       Prior prediction/validation artifacts
├── dataset/{train,val,test}/{LH,RH}/   Existing split LH/RH dataset
├── RH IMAges/                          RH source images
├── LH Images/                          LH images
├── external_inputs/                    Nine unlabelled sample images
├── Main.py                             Image mirroring/generation script
├── prepare_dataset.py                  Rebuilds the LH/RH dataset split
├── train_classifier.py                 Training and test-evaluation script
├── check.py                            Standalone test-set inference script
├── yolov8n-cls.pt                      Pretrained starting checkpoint
├── requirements.txt                    Runtime dependency declarations
├── README.md                           Existing app documentation
├── PROJECT_IMPLEMENTATION_SUMMARY.md   Prior project findings and limitations
└── Test.txt                            Prior training/evaluation console output
```

No Roboflow OK/NOT OK dataset folder was found under this repository during the audit. The user reports that the dataset exists separately, so its location and format still need to be connected/configured before that model can be trained or integrated. No database file, SQLite file, inspection log, or production record store was found. Existing history is held in Streamlit session state and can be exported as CSV.

## Model location and verified metadata

- Trained checkpoint: `runs/foam_rh_lh/weights/best.pt`
- Secondary trained checkpoint: `runs/foam_rh_lh/weights/last.pt`
- Pretrained starting weights: `yolov8n-cls.pt`
- Actual checkpoint task: `classify`
- Actual checkpoint model type: `ClassificationModel`
- Stored architecture metadata: `yolov8n-cls.yaml`, scale `n` (YOLOv8n classification)
- Verified class mapping from the trained checkpoint: `{0: LH, 1: RH}`

The trained model must be reused as-is. `best.pt` and `last.pt` are tracked repository assets. They must not be overwritten, moved, renamed, or retrained as part of frontend integration.

## Existing functionality

`app.py` currently provides a single Streamlit page for RH/LH classification:

- Single image upload and browser camera still capture.
- Image preview and one-image classification.
- Multi-image batch classification with per-file error handling and progress.
- Predicted LH/RH label, class confidence, and simulated class indicator lamps.
- Session-only summary and history, plus CSV export and a clear-history confirmation.
- Duplicate suppression using image content hashes.

`model/classifier.py` loads and caches the YOLO model, validates its task and class names, decodes a PIL image to RGB, runs classification, and returns the predicted class, confidence, and available class probabilities. It raises a domain error for missing weights, invalid class metadata, or inference failures. It does not return inference duration or enforce a confidence threshold.

The current UI explicitly describes the output as classification only. It does not make a quality acceptance/rejection decision.

## Missing functionality

- No separate OK/NOT OK model or quality inference adapter is present.
- No three-page navigation or Camera 2 → Camera 1 workflow is implemented.
- No cross-page transfer of an exact image and inspection ID exists.
- No REJECT / PROCEED / HOLD workflow or minimum-confidence policy exists.
- No SQLite database, durable inspection records, production/test separation, or persisted image-to-record linkage exists.
- No admin analytics page, production trends, inspection filters, or persisted quality/LH/RH distributions exist.
- No measured inference latency is returned by the model service.
- No verified accuracy metric is computed by the app from ground-truth labels.
- The separate Roboflow dataset is not present in the inspected repository, and its trained model does not exist yet.

Until the quality model is trained and configured, its interface should show a pending-model state and should not produce quality predictions. Analytics should remain based on real recorded observations; accuracy must remain unavailable without corresponding labels.

## Dependencies and Python environment

- Project virtual environment: `venv/`
- Python: `3.14.7` (also the host interpreter version)
- Installed in the project venv: Ultralytics `8.4.192`, PyTorch `2.15.0`, torchvision `0.29.2`, Pillow `13.0.0`
- **Streamlit is declared in `requirements.txt` (`streamlit>=1.40`) but is not installed in the inspected project venv.** The current `app.py` therefore cannot be launched from that venv until dependencies are installed.
- No `pyproject.toml`, lockfile, `.python-version`, Conda environment file, or project `.env` configuration was found. `venv/pyvenv.cfg` points to a Homebrew Python 3.14 installation.

Potential compatibility issue: Python 3.14 is a very recent runtime for the declared stack. Although Ultralytics, PyTorch, torchvision, and Pillow are installed in this environment, the project has no dependency lock or tested Streamlit installation here. Pin and validate a compatible environment before deployment rather than assuming every allowed `>=` version combination works.

Reading the checkpoint caused Ultralytics to try to update its user-level settings file outside the repository. The sandbox denied that write; the checkpoint metadata was still readable. No repository files were changed by that attempt.

## Paths and configuration

- `model/classifier.py` computes the default weight path from the module’s project root, so the application model path is project-relative and does not depend on the shell's working directory.
- `Main.py`, `prepare_dataset.py`, `train_classifier.py`, and `check.py` embed the absolute path `/Users/Ashanipatil/Projects/EDI SEM 3`. These scripts are machine-specific and are not portable without configuration changes.
- The training artifact `runs/foam_rh_lh/args.yaml` records absolute `data` and `project` paths from a previous run.
- `train_classifier.py` loads the pretrained checkpoint using the relative name `yolov8n-cls.pt` and writes into the existing `runs/foam_rh_lh` location (`exist_ok=True`). It is a training script and must not be used for app startup or integration.

Future model paths should come from configuration/environment variables, with a safe project-relative default for the existing checkpoint. Loading an app must never trigger training, dataset generation, or image writes.

## Recommended integration architecture

1. Preserve the existing checkpoint and adapt the existing `FoamClassifier` behind a model-service interface; keep all model loading/inference code outside Streamlit page code.
2. Add a separate quality-model service interface with an explicit unavailable/pending state. Connect it only after a quality checkpoint is trained and configured; do not emulate its result.
3. Add an inspection service that owns image validation, unique inspection IDs, timestamps, inference timing, confidence policy, and the REJECT / PROCEED / HOLD state transitions.
4. Add a SQLite repository for inspection metadata, ground-truth labels where available, environment (production vs test), model/version identifiers, and image references. Keep uploaded image data linked by inspection ID; define retention and storage before production deployment.
5. Add Streamlit pages for Admin Analytics, Quality Inspection (Camera 2), and Component Classification (Camera 1). Transfer the same validated image and inspection ID through session state or an inspection service. Camera 1 should not request a second upload.
6. Build analytics only from persisted records and labels. Do not treat confidence as accuracy, and do not show fabricated production totals or trends.
7. Keep the existing batch LH/RH path available as an independent capability while implementing the exact-image handoff workflow separately.

## Files and assets to protect

Treat these as read-only during dashboard implementation unless a later, explicitly approved task requires otherwise:

- `runs/foam_rh_lh/weights/best.pt`
- `runs/foam_rh_lh/weights/last.pt`
- `yolov8n-cls.pt`
- All source, split, and sample images under `RH IMAges/`, `LH Images/`, `dataset/`, and `external_inputs/`
- Existing training/inference artifacts under `runs/`
- `Main.py`, `prepare_dataset.py`, and `train_classifier.py`: do not run as app setup; the first two write images/dataset contents and the last trains and writes model artifacts

Also preserve existing `app.py`/`model/` behavior when introducing the new workflow; extend through modular services and pages rather than replacing the classifier implementation wholesale.

## Audit scope and limitations

The checkpoint was opened only to inspect embedded metadata; no prediction or evaluation was run. The separate Roboflow dataset could not be inspected because it is not present in this repository. Dependency availability was read from the existing venv without installing or changing packages. Git reported a clean working tree at audit start.

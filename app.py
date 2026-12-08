"""Single-image operator interface for RH/LH foam classification."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import streamlit as st
from PIL import Image

from model.classifier import ClassificationError, Prediction, predict_image


st.set_page_config(
    page_title="Foam Component Inspection",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp {
        background: radial-gradient(ellipse at 15% 0%, #172431 0, #101820 44%, #0b1117 100%);
        color: #e8eef3;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem; }
    .topline { color: #70c9d4; font: 700 0.74rem/1.2 sans-serif; letter-spacing: .19em;
               text-transform: uppercase; margin-bottom: .6rem; }
    .title { color: #f3f6f8; font: 650 clamp(1.8rem, 3vw, 2.65rem)/1.1 sans-serif;
             letter-spacing: -.035em; margin: 0; }
    .subtitle { color: #9caebb; font: 400 1rem/1.55 sans-serif; margin-top: .7rem; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(19, 29, 38, .88); border-color: #2a3945; border-radius: 14px;
    }
    .section-kicker { color: #91a5b3; font: 700 .72rem/1 sans-serif; letter-spacing: .15em;
                      text-transform: uppercase; margin: 0 0 1rem; }
    .result-label { color: #8fa2ae; font: 700 .72rem/1 sans-serif; letter-spacing: .14em;
                    text-transform: uppercase; margin: .4rem 0 .45rem; }
    .result-class { color: #f4f8fa; font: 750 clamp(3rem, 6vw, 5.3rem)/1 sans-serif;
                    letter-spacing: -.06em; margin: 0; }
    .confidence { color: #c6d3dc; font: 500 1.05rem/1.5 sans-serif; margin-top: .7rem; }
    .confidence strong { color: #70c9d4; font-size: 1.35rem; }
    .indicator-title { color: #c8d3db; font: 650 .9rem/1.3 sans-serif; margin-bottom: .5rem; }
    .indicator { display: flex; align-items: center; gap: .65rem; color: #9caebb;
                 font: 550 .9rem/1.3 sans-serif; margin: .6rem 0; }
    .lamp { width: 16px; height: 16px; border-radius: 50%; background: #394650;
            border: 1px solid #52616b; box-shadow: inset 0 1px 3px #1119; }
    .lamp.on-lh { background: #49d17d; border-color: #76f0a0;
                  box-shadow: 0 0 8px #49d17d99, 0 0 18px #49d17d55; }
    .lamp.on-rh { background: #f15f65; border-color: #ff9194;
                  box-shadow: 0 0 8px #f15f6599, 0 0 18px #f15f6555; }
    .scope-note { color: #82939e; font: 400 .82rem/1.5 sans-serif; margin-top: 1rem; }
    .empty-state { display: grid; place-items: center; min-height: 280px; color: #778a97;
                   border: 1px dashed #34434e; border-radius: 10px; text-align: center;
                   padding: 1.5rem; }
    div[data-testid="stFileUploader"] { padding-top: .3rem; }
    div.stButton > button[kind="primary"] { background: #177f8c; border-color: #2495a1;
                 color: white; font-weight: 650; border-radius: 8px; min-height: 2.8rem; }
    div.stButton > button[kind="primary"]:hover { background: #2096a1; border-color: #4ab9c1; }
    hr { border-color: #2a3945; margin: 1.5rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _file_signature(file_name: str, payload: bytes) -> str:
    return f"{file_name}:{sha256(payload).hexdigest()}"


def _indicator(label: str, active: bool, side: str) -> None:
    state_class = f"on-{side.lower()}" if active else ""
    state_text = "ACTIVE" if active else "INACTIVE"
    st.markdown(
        f'<div class="indicator"><span class="lamp {state_class}"></span>'
        f'<span>{label} &nbsp;·&nbsp; {state_text}</span></div>',
        unsafe_allow_html=True,
    )


def _render_result(prediction: Prediction) -> None:
    st.markdown('<div class="result-label">Predicted component</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="result-class">{prediction.class_name}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="confidence">Confidence &nbsp; <strong>{prediction.confidence:.1%}</strong></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown('<div class="indicator-title">Simulated classification indicators</div>', unsafe_allow_html=True)
    _indicator("LH detected", prediction.class_name == "LH", "LH")
    _indicator("RH detected", prediction.class_name == "RH", "RH")
    st.markdown(
        '<div class="scope-note">These lights show the model classification only. '
        'They do not indicate acceptance, rejection, or product quality.</div>',
        unsafe_allow_html=True,
    )


st.markdown('<div class="topline">Vision system &nbsp; / &nbsp; Classification station 01</div>', unsafe_allow_html=True)
st.markdown('<h1 class="title">Foam Component Inspection</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">RH / LH component classification &nbsp; · &nbsp; '
    'Operator review interface</div>',
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

upload_col, result_col = st.columns([1.08, 0.92], gap="large")
with upload_col:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">01 &nbsp; Image input</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload one component image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=False,
            help="Supported formats: JPG, PNG, BMP, and WEBP.",
        )
        image: Image.Image | None = None
        signature: str | None = None
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            signature = _file_signature(uploaded_file.name, image_bytes)
            try:
                with Image.open(BytesIO(image_bytes)) as opened:
                    image = opened.copy()
                st.image(image, caption=uploaded_file.name, use_container_width=True)
            except Exception:
                st.error("This file could not be read as an image. Choose a valid image and try again.")
        else:
            st.markdown(
                '<div class="empty-state">Select an image to preview the foam component here.</div>',
                unsafe_allow_html=True,
            )
        run_clicked = st.button(
            "Run Classification",
            type="primary",
            use_container_width=True,
            disabled=image is None,
        )

with result_col:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">02 &nbsp; Classification result</div>', unsafe_allow_html=True)
        if run_clicked and image is not None and signature is not None:
            with st.spinner("Loading classifier and analyzing image…"):
                try:
                    prediction = predict_image(image)
                    st.session_state["foam_inspection_result"] = (signature, prediction)
                except ClassificationError as exc:
                    st.session_state.pop("foam_inspection_result", None)
                    st.error(f"Classification could not be completed: {exc}")
                except Exception:
                    st.session_state.pop("foam_inspection_result", None)
                    st.error("An unexpected error occurred during classification. Please try again.")

        saved_result = st.session_state.get("foam_inspection_result")
        if signature is not None and saved_result is not None and saved_result[0] == signature:
            _render_result(saved_result[1])
        elif image is not None:
            st.markdown(
                '<div class="empty-state">Ready to classify.<br>Run the analysis to display the result.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="empty-state">Prediction and indicator status will appear here.</div>',
                unsafe_allow_html=True,
            )

st.markdown("<br>", unsafe_allow_html=True)
st.caption("Classification output only · No accept / reject or quality decision is generated")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-kicker">03 &nbsp; Batch classification</div>', unsafe_allow_html=True)
st.markdown("### Classify multiple components")
st.caption("Upload JPG, JPEG, or PNG files to classify them together. Each image is processed independently.")

batch_files = st.file_uploader(
    "Upload batch images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key="foam_batch_uploader",
    help="Select one or more JPG, JPEG, or PNG images.",
)

# Content hashes make batch processing idempotent across Streamlit reruns and
# also recognize the same image if it is uploaded again under another name.
batch_inputs: dict[str, tuple[str, bytes]] = {}
duplicate_uploads = 0
for batch_file in batch_files or []:
    payload = batch_file.getvalue()
    content_key = sha256(payload).hexdigest()
    if content_key in batch_inputs:
        duplicate_uploads += 1
    else:
        batch_inputs[content_key] = (batch_file.name, payload)

if duplicate_uploads:
    st.info(f"Skipped {duplicate_uploads} duplicate image upload(s) in this batch.")

batch_results: dict[str, dict[str, object]] = st.session_state.setdefault("foam_batch_results", {})
run_batch = st.button(
    "Classify Batch",
    type="primary",
    disabled=not batch_inputs,
    key="foam_run_batch",
)

if run_batch and batch_inputs:
    progress = st.progress(0, text="Preparing batch…")
    total_to_process = len(batch_inputs)
    for position, (content_key, (file_name, payload)) in enumerate(batch_inputs.items(), start=1):
        if content_key not in batch_results:
            try:
                with Image.open(BytesIO(payload)) as opened:
                    batch_image = opened.copy()
            except Exception as exc:
                batch_results[content_key] = {
                    "file_name": file_name,
                    "prediction": None,
                    "error": f"Image could not be read: {type(exc).__name__}",
                }
            else:
                try:
                    prediction = predict_image(batch_image)
                    batch_results[content_key] = {
                        "file_name": file_name,
                        "prediction": prediction,
                        "error": None,
                    }
                except ClassificationError as exc:
                    batch_results[content_key] = {
                        "file_name": file_name,
                        "prediction": None,
                        "error": str(exc),
                    }
                except Exception:
                    batch_results[content_key] = {
                        "file_name": file_name,
                        "prediction": None,
                        "error": "Unexpected inference error for this image.",
                    }
        progress.progress(position / total_to_process, text=f"Processed {position} of {total_to_process}")

visible_results = [
    (content_key, batch_results[content_key])
    for content_key in batch_inputs
    if content_key in batch_results
]
if visible_results:
    classified = [
        item for _, item in visible_results
        if isinstance(item.get("prediction"), Prediction)
    ]
    lh_count = sum(item["prediction"].class_name == "LH" for item in classified)
    rh_count = sum(item["prediction"].class_name == "RH" for item in classified)
    failed_count = sum(item.get("error") is not None for _, item in visible_results)
    metric_cols = st.columns(5)
    metric_cols[0].metric("Images submitted", len(batch_inputs))
    metric_cols[1].metric("Images processed", len(visible_results))
    metric_cols[2].metric("LH predictions", lh_count)
    metric_cols[3].metric("RH predictions", rh_count)
    metric_cols[4].metric("Image failures", failed_count)

    for start in range(0, len(visible_results), 2):
        card_cols = st.columns(2, gap="medium")
        for column, (content_key, item) in zip(card_cols, visible_results[start:start + 2]):
            with column:
                with st.container(border=True):
                    file_name = str(item["file_name"])
                    st.markdown(f"**{file_name}**")
                    try:
                        with Image.open(BytesIO(batch_inputs[content_key][1])) as opened:
                            preview = opened.copy()
                        st.image(preview, use_container_width=True)
                    except Exception:
                        st.warning("Preview is unavailable for this file.")

                    prediction = item.get("prediction")
                    if isinstance(prediction, Prediction):
                        st.markdown(f"### {prediction.class_name}")
                        st.write(f"Confidence: **{prediction.confidence:.1%}**")
                    else:
                        st.error(f"Classification failed: {item.get('error', 'Unknown error')}")

    st.caption("Batch results are RH/LH classifications only; no acceptance or quality decision is made.")

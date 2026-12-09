"""Quality inspection page shell while the quality model is pending."""

import streamlit as st

from ui.components import render_header, render_placeholder


render_header(
    "Camera station 02",
    "Quality Inspection",
    "Quality inspection workspace for incoming foam component images.",
    "MODEL PENDING",
    "pending",
)

left, right = st.columns([1.1, .9], gap="large")
with left:
    st.subheader("Image acquisition")
    render_placeholder("Inspection interface ready", "Image upload and camera capture will be connected in a later stage.", 320)
with right:
    st.subheader("Quality result")
    render_placeholder("Quality model not trained", "No OK / NOT OK prediction is available. Continuation remains unavailable.", 320)

st.info("The OK / NOT OK model has not been trained or connected. This page does not generate predictions.", icon="ℹ️")

"""Component classification page shell for the existing LH/RH model."""

import streamlit as st

from ui.components import render_header, render_placeholder


render_header(
    "Camera station 01",
    "Component Classification",
    "LH / RH classification workspace for components accepted by the quality station.",
    "MODEL NOT CONNECTED",
    "neutral",
)

left, right = st.columns([1.1, .9], gap="large")
with left:
    st.subheader("Transferred inspection image")
    render_placeholder("Awaiting an inspection handoff", "An image and inspection ID will arrive from Quality Inspection.", 320)
with right:
    st.subheader("Classification result")
    render_placeholder("No classification run", "Model inference is intentionally outside this foundation stage.", 320)

st.caption("The trained LH / RH checkpoint is preserved and will be integrated in a later stage.")

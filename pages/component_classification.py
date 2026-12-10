"""Component classification shell with exact Camera 2 handoff display."""

import streamlit as st

from inspection.image_io import open_image_bytes
from ui.components import render_header, render_placeholder


render_header(
    "Camera station 01",
    "Component Classification",
    "LH / RH classification workspace for components accepted by the quality station.",
    "MODEL NOT CONNECTED",
    "neutral",
)

transferred = st.session_state.get("active_quality_inspection")
if not transferred:
    render_placeholder(
        "Awaiting an approved quality inspection",
        "A valid OK result from Camera 2 will transfer its image and inspection ID to this page.",
        300,
    )
else:
    image_bytes = transferred.get("image_bytes")
    image_name = transferred.get("image_name", "Inspection image")
    details_col, preview_col = st.columns([.8, 1.2], gap="large")
    with details_col:
        with st.container(border=True):
            st.markdown("**Transferred inspection**")
            st.write("Inspection ID", f"`{transferred.get('inspection_id', '—')}`")
            st.write("Timestamp", str(transferred.get("timestamp", "—")))
            st.write("Image name", str(image_name))
            st.write("Source", str(transferred.get("image_source", "—")))
            st.write("Environment", str(transferred.get("inspection_environment", "—")))
            st.write("Camera 2 quality result", str(transferred.get("quality_result", "Pending")))
    with preview_col:
        with st.container(border=True):
            st.markdown("**Exact image from Camera 2**")
            if isinstance(image_bytes, bytes):
                try:
                    with open_image_bytes(image_bytes) as image:
                        st.image(image.copy(), caption=str(image_name), use_container_width=True)
                except Exception:
                    st.error("The transferred image could not be previewed.")
            else:
                st.error("The transferred inspection does not contain valid image bytes.")
    st.info("LH / RH model inference is not connected in this stage.", icon="ℹ️")

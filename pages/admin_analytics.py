"""Admin analytics page shell; no inspection records are connected yet."""

import streamlit as st

from ui.components import render_header, render_placeholder


render_header(
    "Operations overview",
    "Admin Analytics",
    "Inspection activity and quality performance will appear here when records are available.",
    "NO RECORDS",
    "neutral",
)
st.write("")

metric_cols = st.columns(4)
for column, label in zip(metric_cols, ["Components inspected", "OK components", "NOT OK components", "Verified accuracy"]):
    with column:
        st.metric(label, "—", help="No inspection records are connected in this foundation stage.")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-label">Production and quality trends</div>', unsafe_allow_html=True)
trend_cols = st.columns([1.35, 1])
with trend_cols[0]:
    render_placeholder("Inspection volume", "Trend chart will populate from recorded inspections.", 250)
with trend_cols[1]:
    render_placeholder("Quality distribution", "No quality results are available yet.", 250)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-label">Recent inspection history</div>', unsafe_allow_html=True)
render_placeholder("No inspection history", "Records and filters will be connected in a later implementation stage.", 150)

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

toolbar_left, toolbar_right = st.columns([4, 1], vertical_alignment="center")
with toolbar_left:
    st.caption("REPORTING PERIOD")
    st.segmented_control(
        "Reporting period",
        ["Daily", "Monthly", "Yearly"],
        default="Monthly",
        disabled=True,
        label_visibility="collapsed",
        key="analytics_period_placeholder",
    )
with toolbar_right:
    st.write("")
    st.button("Export report", disabled=True, use_container_width=True)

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

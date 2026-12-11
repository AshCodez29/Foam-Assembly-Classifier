"""Entry point for the automotive foam inspection dashboard."""

from __future__ import annotations

import streamlit as st

from ui.components import render_sidebar, render_topbar
from ui.theme import apply_theme


st.set_page_config(
    page_title="Foam Vision | Inspection System",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

apply_theme()

pages = {
    "Operations": [
        st.Page("pages/admin_analytics.py", title="Admin Analytics", icon="📊", default=True),
        st.Page("pages/component_traceability.py", title="Component Traceability", icon="🏷️"),
        st.Page("pages/quality_inspection.py", title="Quality Inspection", icon="🔎"),
        st.Page("pages/component_classification.py", title="Component Classification", icon="↔️"),
    ],
    "Model assurance": [
        st.Page("pages/model_performance.py", title="Model Performance & Evaluation", icon="📈"),
    ],
}

current_page = st.navigation(pages, position="sidebar")
render_sidebar()
render_topbar(current_page.title)
current_page.run()

"""Reusable inspection-line workflow indicator."""

from __future__ import annotations

import streamlit as st


def render_inspection_workflow(active: str, *, quality_state: str = "Pending", component_state: str = "Pending") -> None:
    """Show component identity through final record and hardware state."""
    steps = [
        ("01", "Component ID", "Manual / generated", "active" if active == "quality" else "ready"),
        ("02", "Quality check", f"Camera 2 · {quality_state}", "active" if active == "quality" else ("ready" if quality_state == "ACCEPT" else "pending")),
        ("03", "LH / RH classify", f"Camera 1 · {component_state}", "active" if active == "component" else ("ready" if component_state in {"LH", "RH"} else "pending")),
        ("04", "Mechanical sort", "Not connected", "pending"),
        ("05", "Final record", "SQLite traceability", "ready"),
    ]
    cols = st.columns(len(steps))
    for col, (number, title, detail, state) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="workflow-step workflow-{state}"><span>{number}</span>'
                f'<strong>{title}</strong><small>{detail}</small></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        "<style>.workflow-step{min-height:92px;padding:12px 14px;border:1px solid #303744;"
        "border-radius:10px;background:#121821;display:flex;flex-direction:column;gap:4px}"
        ".workflow-step span{font-size:.7rem;color:#7c8a9b;letter-spacing:.08em}"
        ".workflow-step strong{font-size:.92rem;color:#e7edf5}"
        ".workflow-step small{color:#98a4b3;font-size:.76rem}"
        ".workflow-active{border-color:#4b8cff;background:#142236}"
        ".workflow-ready{border-color:#2a7d71}</style>",
        unsafe_allow_html=True,
    )

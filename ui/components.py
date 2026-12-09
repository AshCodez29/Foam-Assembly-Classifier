"""Reusable navigation, page header, and system-status components."""

from __future__ import annotations

import streamlit as st


def render_status(label: str, tone: str = "ready") -> None:
    """Render a compact status pill. Tone is one of ready, pending, or neutral."""
    dot_class = {"ready": "", "pending": "pending", "neutral": "neutral"}.get(tone, "neutral")
    st.markdown(
        f'<span class="status-pill"><span class="status-dot {dot_class}"></span>{label}</span>',
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render brand, system state, and navigation context in the sidebar."""
    with st.sidebar:
        st.markdown(
            '<div class="app-brand"><div class="brand-mark">◈</div><div>'
            '<div class="brand-name">FOAM VISION</div>'
            '<div class="brand-sub">Manufacturing inspection system</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="side-label">System status</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-status"><span class="side-indicator ready"></span>Interface available<br>'
            '<span class="side-indicator pending"></span>Quality model pending</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("Camera stations · 01 / 02")


def render_topbar(page_title: str) -> None:
    """Render the compact breadcrumb and utility row used across pages."""
    st.markdown(
        '<div class="dashboard-topbar"><div class="breadcrumb">Operations '
        f'<span>›</span><strong>{page_title}</strong></div>'
        '<div class="topbar-tools"><span class="topbar-search">⌕ &nbsp; Search inspections</span>'
        '<span class="topbar-icon" aria-label="Notifications unavailable">◉</span>'
        '<span class="topbar-avatar" aria-label="Inspection operator">•</span></div></div>',
        unsafe_allow_html=True,
    )


def render_header(eyebrow: str, title: str, description: str, status: str, tone: str = "ready") -> None:
    """Render a consistent page heading with an aligned status indicator."""
    title_col, status_col = st.columns([5, 1.3], vertical_alignment="center")
    with title_col:
        st.markdown(f'<div class="page-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
        st.title(title)
        st.markdown(f'<div class="page-description">{description}</div>', unsafe_allow_html=True)
    with status_col:
        render_status(status, tone)


def render_placeholder(title: str, description: str, min_height: int = 210) -> None:
    """Render an explicit empty-state panel without implying inspection data."""
    st.markdown(
        f'<div class="placeholder-panel" style="min-height:{min_height}px">'
        f'<div><div class="placeholder-title">{title}</div><div>{description}</div></div></div>',
        unsafe_allow_html=True,
    )

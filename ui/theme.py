"""Shared visual theme for the industrial inspection dashboard."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    """Apply the application-wide dark charcoal and blue-accent theme."""
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --canvas: #101820;
            --sidebar: #0c131a;
            --surface: #17232d;
            --surface-raised: #1b2934;
            --border: #2b3a46;
            --muted: #91a2af;
            --text: #e7edf2;
            --blue: #4b9de8;
            --green: #42bd89;
            --amber: #e4ae54;
        }
        .stApp { background: var(--canvas); color: var(--text); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid #202d37; }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.35rem; }
        .block-container { max-width: 1480px; padding: 2rem 2.4rem 3rem; }
        h1, h2, h3, p, label { color: var(--text); }
        h1 { letter-spacing: -.035em; font-weight: 650; }
        h2, h3 { letter-spacing: -.02em; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface); border-color: var(--border); border-radius: 12px;
        }
        [data-testid="stMetric"] {
            background: var(--surface); border: 1px solid var(--border);
            border-radius: 12px; padding: 1rem 1.1rem;
        }
        [data-testid="stMetricLabel"] p { color: var(--muted); font-size: .82rem; }
        [data-testid="stMetricValue"] { color: var(--text); }
        div.stButton > button[kind="primary"] {
            background: #236da9; border-color: #347eb8; color: #fff;
            border-radius: 8px; font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover { background: #2d7fbf; }
        [data-testid="stFileUploader"] { border-color: var(--border); }
        hr { border-color: var(--border); }
        .app-brand { display: flex; align-items: center; gap: .7rem; margin: 0 0 .3rem; }
        .brand-mark {
            display: grid; place-items: center; width: 2rem; height: 2rem;
            border: 1px solid #367bb1; border-radius: 8px; color: #7fc2fb;
            background: #142a3b; font-size: 1.05rem; font-weight: 700;
        }
        .brand-name { color: var(--text); font: 700 .94rem/1.2 sans-serif; letter-spacing: .02em; }
        .brand-sub { color: var(--muted); font: 500 .7rem/1.35 sans-serif; margin-top: .2rem; }
        .page-eyebrow {
            color: #7eb7e5; font: 700 .72rem/1.2 sans-serif;
            text-transform: uppercase; letter-spacing: .14em; margin-bottom: .55rem;
        }
        .page-description { color: var(--muted); font-size: .96rem; margin-top: -.35rem; }
        .status-pill {
            display: inline-flex; align-items: center; gap: .48rem; white-space: nowrap;
            border: 1px solid var(--border); border-radius: 999px; padding: .42rem .72rem;
            color: #c6d2dc; background: #16222c; font: 600 .75rem/1 sans-serif;
        }
        .status-dot { width: .48rem; height: .48rem; border-radius: 50%; background: var(--green); }
        .status-dot.pending { background: var(--amber); }
        .status-dot.neutral { background: #7c8b98; }
        .side-label { color: #718391; font: 700 .66rem/1.2 sans-serif; letter-spacing: .13em; text-transform: uppercase; }
        .side-status { color: #c2ced7; font: 550 .8rem/1.5 sans-serif; }
        .placeholder-panel {
            display: grid; place-content: center; min-height: 210px; padding: 1.5rem;
            border: 1px dashed #3a4b58; border-radius: 10px; text-align: center;
            background: #14202a; color: var(--muted);
        }
        .placeholder-title { color: #d8e1e8; font-weight: 650; margin-bottom: .35rem; }
        .section-label { color: #8ea2b1; font: 700 .72rem/1.1 sans-serif; letter-spacing: .12em; text-transform: uppercase; }
        @media (max-width: 760px) {
            .block-container { padding: 1.35rem 1rem 2rem; }
            .page-description { font-size: .9rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

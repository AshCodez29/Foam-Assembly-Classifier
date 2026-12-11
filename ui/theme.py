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
            --canvas: #090a0e;
            --sidebar: #08090c;
            --surface: #111216;
            --surface-raised: #17181e;
            --border: #282930;
            --muted: #92939e;
            --text: #f0f0f4;
            --blue: #765bff;
            --green: #00bd8b;
            --amber: #efad4e;
        }
        .stApp { background: var(--canvas); color: var(--text); font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
        [data-testid="stHeader"] { background: var(--canvas); }
        [data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid #202127; }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
        [data-testid="stSidebarNav"] { padding-top: .25rem; }
        [data-testid="stSidebarNav"] a { border-radius: 8px; color: #9b9ba5; }
        [data-testid="stSidebarNav"] a:hover { background: #17181e; color: #f0f0f4; }
        [data-testid="stSidebarNav"] a[aria-current="page"] { background: #24252c; color: #fff; }
        .block-container { max-width: 1560px; padding: 0 2.25rem 3rem; }
        h1, h2, h3, p, label { color: var(--text); }
        h1 { letter-spacing: -.035em; font-weight: 680; font-size: clamp(1.8rem, 2.6vw, 2.3rem); }
        h2, h3 { letter-spacing: -.02em; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface); border-color: var(--border); border-radius: 14px;
        }
        [data-testid="stMetric"] {
            min-height: 116px; background: var(--surface); border: 1px solid var(--border);
            border-radius: 14px; padding: 1.05rem 1.15rem;
        }
        [data-testid="stMetricLabel"] p { color: #a1a1ab; font-size: .84rem; }
        [data-testid="stMetricValue"] { color: var(--text); font-size: 1.9rem; font-weight: 680; }
        div.stButton > button[kind="primary"] {
            background: var(--blue); border-color: #816aff; color: #fff;
            border-radius: 9px; font-weight: 650;
        }
        div.stButton > button[kind="primary"]:hover { background: #846cff; border-color: #927eff; }
        div.stButton > button { border-radius: 9px; }
        [data-testid="stFileUploader"] { border-color: var(--border); background: var(--surface); border-radius: 12px; }
        hr { border-color: var(--border); }
        .app-brand { display: flex; align-items: center; gap: .7rem; margin: 0 0 .3rem; padding: .35rem .1rem .75rem; }
        .brand-mark {
            display: grid; place-items: center; width: 2.15rem; height: 2.15rem;
            border: 1px solid #765bff; border-radius: 9px; color: white;
            background: #6045ef; font-size: 1rem; font-weight: 700;
        }
        .brand-name { color: var(--text); font: 700 .94rem/1.2 sans-serif; letter-spacing: .02em; }
        .brand-sub { color: var(--muted); font: 500 .7rem/1.35 sans-serif; margin-top: .2rem; }
        .page-eyebrow {
            color: #a398ff; font: 700 .7rem/1.2 sans-serif;
            text-transform: uppercase; letter-spacing: .14em; margin-bottom: .55rem;
        }
        .page-description { color: var(--muted); font-size: .96rem; margin-top: -.35rem; }
        .status-pill {
            display: inline-flex; align-items: center; gap: .48rem; white-space: nowrap;
            border: 1px solid var(--border); border-radius: 999px; padding: .45rem .72rem;
            color: #d0d0d7; background: #15161b; font: 650 .72rem/1 sans-serif;
        }
        .status-dot { width: .48rem; height: .48rem; border-radius: 50%; background: var(--green); }
        .status-dot.pending { background: #8490a0; }
        .status-dot.neutral { background: #7c8b98; }
        .hold-state { margin:.7rem 0; padding:.65rem .8rem; border:1px solid #343844; border-radius:9px; background:#15171c; color:#c8cbd3; font-size:.88rem; }
        .side-label { color: #777984; font: 700 .66rem/1.2 sans-serif; letter-spacing: .13em; text-transform: uppercase; }
        .side-status { color: #c2ced7; font: 550 .8rem/1.5 sans-serif; }
        .side-indicator { display: inline-block; width: .46rem; height: .46rem; margin: 0 .48rem .02rem .05rem; border-radius: 50%; background: var(--green); }
        .side-indicator.pending { background: #8490a0; }
        .placeholder-panel {
            display: grid; place-content: center; min-height: 210px; padding: 1.5rem;
            border: 1px solid var(--border); border-radius: 14px; text-align: center;
            background: var(--surface); color: var(--muted);
        }
        .placeholder-title { color: #d8e1e8; font-weight: 650; margin-bottom: .35rem; }
        .section-label { color: #92939e; font: 700 .72rem/1.1 sans-serif; letter-spacing: .12em; text-transform: uppercase; }
        .dashboard-topbar {
            display: flex; align-items: center; justify-content: space-between; min-height: 3.8rem;
            margin: 0 -2.25rem 1.8rem; padding: .7rem 2.25rem;
            border-bottom: 1px solid #202127; color: #a0a0aa; font-size: .84rem;
        }
        .breadcrumb { display: flex; align-items: center; gap: .6rem; }
        .breadcrumb strong { color: #e8e8ed; font-weight: 550; }
        .topbar-tools { display: flex; align-items: center; gap: .8rem; }
        .topbar-search {
            border: 1px solid #292a31; border-radius: 9px; background: #111216;
            color: #888994; padding: .5rem .75rem; min-width: 10rem;
        }
        .topbar-icon { position: relative; color: #b0b0b8; font-size: 1.05rem; }
        .topbar-icon::after { content: ""; position: absolute; top: 0; right: -1px; width: .35rem; height: .35rem; border-radius: 50%; background: var(--blue); }
        .topbar-avatar {
            display: grid; place-items: center; width: 1.85rem; height: 1.85rem;
            border-radius: 50%; background: #6347ed; color: white; font-size: .72rem; font-weight: 700;
        }
        button[data-variant="segmented_control"][aria-checked="true"] {
            background: var(--blue) !important; border-color: var(--blue) !important; color: #fff !important;
        }
        [data-testid="stSegmentedControl"] { border: 1px solid var(--border); border-radius: 10px; }
        @media (max-width: 760px) {
            .block-container { padding: 0 1rem 2rem; }
            .page-description { font-size: .9rem; }
            .dashboard-topbar { margin: 0 -1rem 1.3rem; padding: .65rem 1rem; }
            .topbar-search { min-width: 0; width: 7rem; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .8rem; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 230px !important; min-width: min(100%, 230px) !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

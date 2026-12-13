"""System-grade CSS styling, animated bubble backdrop, and UI primitives for Streamlit."""

from __future__ import annotations

import html
from collections.abc import Sequence

import streamlit as st

from gradient_lab.config import PALETTE


def inject_global_styles() -> None:
    """Inject dark translucent UI styling, computerized typography, and floating bubble motion."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        :root {{
            --gl-bg: {PALETTE.background};
            --gl-surface: rgba(17, 17, 22, 0.74);
            --gl-surface-elevated: rgba(24, 24, 30, 0.84);
            --gl-border: {PALETTE.border};
            --gl-border-subtle: {PALETTE.border_subtle};
            --gl-text: {PALETTE.text_primary};
            --gl-text-secondary: {PALETTE.text_secondary};
            --gl-text-muted: {PALETTE.text_muted};
            --gl-accent: {PALETTE.accent_primary};
        }}

        html, body, [class*="css"] {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            -webkit-font-smoothing: antialiased;
        }}

        .stApp {{
            background: radial-gradient(circle at 18% 12%, #0F172A 0%, #09090D 48%, #07080C 100%);
            color: {PALETTE.text_primary};
        }}

        /* Animated Floating Bubble Layer */
        .gl-bubble-stage {{
            position: fixed;
            inset: 0;
            overflow: hidden;
            pointer-events: none;
            z-index: 0;
        }}
        .gl-bubble {{
            position: absolute;
            border-radius: 50%;
            border: 1px solid rgba(255, 255, 255, 0.09);
            box-shadow:
                inset 0 0 26px rgba(255, 255, 255, 0.06),
                inset -6px -10px 22px rgba(59, 130, 246, 0.08),
                0 0 42px rgba(59, 130, 246, 0.07);
            backdrop-filter: blur(2px);
            will-change: transform;
        }}
        .gl-bubble-1 {{
            width: 320px;
            height: 320px;
            left: 8%;
            top: 12%;
            background: radial-gradient(circle at 30% 28%, rgba(96, 165, 250, 0.22), rgba(37, 99, 235, 0.08) 58%, rgba(15, 23, 42, 0.02) 100%);
            animation: glFloatA 22s ease-in-out infinite alternate;
        }}
        .gl-bubble-2 {{
            width: 220px;
            height: 220px;
            right: 12%;
            top: 18%;
            background: radial-gradient(circle at 32% 30%, rgba(34, 211, 238, 0.20), rgba(6, 182, 212, 0.07) 58%, rgba(15, 23, 42, 0.02) 100%);
            animation: glFloatB 18s ease-in-out infinite alternate;
        }}
        .gl-bubble-3 {{
            width: 400px;
            height: 400px;
            right: 22%;
            bottom: -6%;
            background: radial-gradient(circle at 28% 28%, rgba(99, 102, 241, 0.19), rgba(59, 130, 246, 0.07) 55%, rgba(15, 23, 42, 0.02) 100%);
            animation: glFloatC 26s ease-in-out infinite alternate;
        }}
        .gl-bubble-4 {{
            width: 150px;
            height: 150px;
            left: 34%;
            top: 56%;
            background: radial-gradient(circle at 30% 30%, rgba(52, 211, 153, 0.18), rgba(16, 185, 129, 0.06) 60%, rgba(15, 23, 42, 0.02) 100%);
            animation: glFloatD 16s ease-in-out infinite alternate;
        }}
        .gl-bubble-5 {{
            width: 110px;
            height: 110px;
            left: 62%;
            top: 8%;
            background: radial-gradient(circle at 32% 30%, rgba(147, 197, 253, 0.24), rgba(59, 130, 246, 0.08) 60%, transparent 100%);
            animation: glFloatB 14s ease-in-out infinite alternate-reverse;
        }}
        .gl-bubble-6 {{
            width: 190px;
            height: 190px;
            left: 16%;
            bottom: 8%;
            background: radial-gradient(circle at 30% 28%, rgba(56, 189, 248, 0.18), rgba(37, 99, 235, 0.06) 60%, transparent 100%);
            animation: glFloatA 20s ease-in-out infinite alternate-reverse;
        }}

        @keyframes glFloatA {{
            0% {{ transform: translate3d(0px, 0px, 0) scale(1); }}
            50% {{ transform: translate3d(48px, -36px, 0) scale(1.05); }}
            100% {{ transform: translate3d(-24px, 38px, 0) scale(0.96); }}
        }}
        @keyframes glFloatB {{
            0% {{ transform: translate3d(0px, 0px, 0) scale(1); }}
            50% {{ transform: translate3d(-44px, 32px, 0) scale(1.07); }}
            100% {{ transform: translate3d(28px, -28px, 0) scale(0.95); }}
        }}
        @keyframes glFloatC {{
            0% {{ transform: translate3d(0px, 0px, 0) scale(0.98); }}
            50% {{ transform: translate3d(-55px, -42px, 0) scale(1.04); }}
            100% {{ transform: translate3d(34px, -18px, 0) scale(1); }}
        }}
        @keyframes glFloatD {{
            0% {{ transform: translate3d(0px, 0px, 0) scale(1); }}
            100% {{ transform: translate3d(52px, -48px, 0) scale(1.1); }}
        }}
        @keyframes glBlink {{
            0%, 49% {{ opacity: 1; }}
            50%, 100% {{ opacity: 0; }}
        }}

        /* Ensure main app content & sidebar layer cleanly over bubble canvas */
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            position: relative;
            z-index: 1;
            background: transparent !important;
        }}

        /* Clean up default Streamlit chrome while keeping sidebar toggle accessible */
        #MainMenu {{
            visibility: hidden;
        }}
        footer {{
            visibility: hidden;
        }}
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        .stDeployButton {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent !important;
            border-bottom: none !important;
        }}

        /* Main container rhythm */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.75rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 1380px;
        }}

        /* Sidebar shell */
        section[data-testid="stSidebar"] {{
            background-color: rgba(11, 12, 16, 0.84) !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid rgba(255, 255, 255, 0.09);
            z-index: 2;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.15rem;
        }}

        /* Turn sidebar st.radio into clean computerized navigation list */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 2px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            width: 100%;
            margin: 0 !important;
            padding: 0.44rem 0.72rem !important;
            border-radius: 5px;
            border: 1px solid transparent;
            background-color: transparent;
            transition: background-color 0.12s ease, border-color 0.12s ease;
            cursor: pointer;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            color: {PALETTE.text_secondary} !important;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: rgba(255, 255, 255, 0.05);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover p {{
            color: {PALETTE.text_primary} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: rgba(37, 99, 235, 0.14) !important;
            border-color: rgba(59, 130, 246, 0.32) !important;
            box-shadow: inset 2.5px 0 0 {PALETTE.accent_primary};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: {PALETTE.text_primary} !important;
            font-weight: 600 !important;
        }}

        /* Typography hierarchy */
        h1, h2, h3, h4 {{
            font-family: 'IBM Plex Mono', monospace;
            letter-spacing: -0.02em;
            font-weight: 600;
            color: {PALETTE.text_primary};
        }}
        h2 {{
            font-size: 1.25rem;
            margin-bottom: 0.25rem;
        }}
        h3, h4 {{
            font-size: 0.94rem;
            font-weight: 600;
            color: {PALETTE.text_primary};
            margin-top: 0.65rem;
            margin-bottom: 0.45rem;
        }}

        /* Frosted translucent panels so bubble motion shows gently underneath */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(15, 16, 22, 0.72) !important;
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 6px !important;
        }}

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button {{
            font-family: 'IBM Plex Mono', monospace !important;
            border-radius: 5px !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            min-height: 2.2rem;
            padding: 0.35rem 0.85rem !important;
            transition: background-color 0.12s ease, border-color 0.12s ease;
        }}
        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {{
            background-color: rgba(24, 24, 30, 0.86) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            color: {PALETTE.text_primary} !important;
        }}
        .stButton > button[kind="secondary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="secondary"]:hover:not(:disabled) {{
            background-color: rgba(39, 39, 46, 0.92) !important;
            border-color: rgba(255, 255, 255, 0.22) !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: #2563EB !important;
            border: 1px solid #3B82F6 !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover:not(:disabled) {{
            background-color: #1D4ED8 !important;
            border-color: #2563EB !important;
        }}

        /* Inputs, Selects, Number Inputs */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stNumberInput"] > div > div {{
            background-color: rgba(20, 22, 28, 0.86) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
            border-radius: 5px !important;
            font-size: 0.84rem !important;
        }}
        [data-testid="stNumberInput"] input {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stWidgetLabel"] p {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.74rem !important;
            font-weight: 500 !important;
            color: {PALETTE.text_secondary} !important;
        }}

        /* Tabs */
        [data-baseweb="tab-list"] {{
            gap: 1.25rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.09);
            margin-bottom: 0.9rem;
        }}
        [data-baseweb="tab"] {{
            font-family: 'IBM Plex Mono', monospace !important;
            padding: 0.5rem 0.15rem !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            color: {PALETTE.text_secondary} !important;
            background-color: transparent !important;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{
            color: {PALETTE.text_primary} !important;
            font-weight: 600 !important;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {PALETTE.accent_primary} !important;
            height: 2px !important;
        }}

        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: rgba(15, 16, 22, 0.72) !important;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 6px !important;
        }}
        [data-testid="stExpander"] summary p {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            color: {PALETTE.text_secondary} !important;
        }}

        /* Alerts */
        [data-testid="stAlert"] {{
            border-radius: 6px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            background-color: rgba(15, 16, 22, 0.78) !important;
            backdrop-filter: blur(10px);
            padding: 0.65rem 0.9rem !important;
            font-size: 0.84rem !important;
        }}

        /* Dataframes */
        [data-testid="stDataFrame"] {{
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 6px;
            overflow: hidden;
        }}

        /* Computerized Page Header */
        .gl-page-header {{
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            padding-bottom: 0.85rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .gl-breadcrumb {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: #60A5FA;
            margin-bottom: 0.28rem;
        }}
        .gl-page-title {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.32rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: {PALETTE.text_primary};
            line-height: 1.25;
            margin: 0;
        }}
        .gl-cursor {{
            display: inline-block;
            width: 8px;
            height: 1.05em;
            background-color: #3B82F6;
            vertical-align: -0.15em;
            margin-left: 5px;
            animation: glBlink 1.1s steps(1) infinite;
        }}
        .gl-page-subtitle {{
            font-family: 'IBM Plex Mono', monospace;
            color: {PALETTE.text_secondary};
            font-size: 0.8rem;
            margin-top: 0.3rem;
            line-height: 1.45;
        }}
        .gl-header-meta {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-shrink: 0;
        }}

        /* Unified Horizontal Metric Strip */
        .gl-metric-strip {{
            display: grid;
            background-color: rgba(15, 16, 22, 0.74);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 6px;
            overflow: hidden;
            margin-bottom: 1rem;
        }}
        .gl-metric-cell {{
            padding: 0.72rem 0.95rem;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
            min-width: 0;
        }}
        .gl-metric-cell:last-child {{
            border-right: none;
        }}
        .gl-metric-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.69rem;
            font-weight: 500;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: {PALETTE.text_muted};
            margin-bottom: 0.22rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .gl-metric-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.02rem;
            font-weight: 600;
            color: {PALETTE.text_primary};
            line-height: 1.3;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .gl-metric-sub {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.71rem;
            color: {PALETTE.text_secondary};
            margin-top: 0.16rem;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        /* Key-Value Inspector Rows */
        .gl-kv-list {{
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 6px;
            background-color: rgba(15, 16, 22, 0.74);
            backdrop-filter: blur(12px);
            overflow: hidden;
        }}
        .gl-kv-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.48rem 0.85rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
            font-size: 0.8rem;
        }}
        .gl-kv-row:last-child {{
            border-bottom: none;
        }}
        .gl-kv-key {{
            font-family: 'IBM Plex Mono', monospace;
            color: {PALETTE.text_secondary};
            font-weight: 500;
        }}
        .gl-kv-val {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
            color: {PALETTE.text_primary};
            font-size: 0.78rem;
            text-align: right;
        }}

        /* Section Title Bar */
        .gl-section-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.95rem 0 0.5rem 0;
        }}
        .gl-section-title {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.82rem;
            font-weight: 600;
            color: {PALETTE.text_primary};
        }}
        .gl-section-meta {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: {PALETTE.text_muted};
        }}

        .gl-card {{
            background-color: rgba(15, 16, 22, 0.74);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 6px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.65rem;
        }}

        /* Badges */
        .gl-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.16rem 0.52rem;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 500;
            font-family: 'IBM Plex Mono', monospace;
            border: 1px solid rgba(255, 255, 255, 0.11);
            background-color: rgba(24, 24, 30, 0.82);
            color: {PALETTE.text_secondary};
            white-space: nowrap;
        }}
        .gl-badge-dot {{
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background-color: currentColor;
            display: inline-block;
        }}
        .gl-badge-success {{
            color: {PALETTE.accent_success};
            border-color: rgba(16, 185, 129, 0.35);
            background-color: rgba(16, 185, 129, 0.1);
        }}
        .gl-badge-warning {{
            color: {PALETTE.accent_warning};
            border-color: rgba(245, 158, 11, 0.35);
            background-color: rgba(245, 158, 11, 0.1);
        }}
        .gl-badge-danger {{
            color: {PALETTE.accent_danger};
            border-color: rgba(239, 68, 68, 0.35);
            background-color: rgba(239, 68, 68, 0.1);
        }}
        .gl-badge-info {{
            color: #60A5FA;
            border-color: rgba(59, 130, 246, 0.35);
            background-color: rgba(59, 130, 246, 0.1);
        }}
        .gl-mono {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}

        /* Sidebar header & footer */
        .gl-sidebar-brand {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.1rem 0.25rem 0.85rem 0.25rem;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.09);
        }}
        .gl-sidebar-brand-left {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }}
        .gl-sidebar-logo {{
            width: 24px;
            height: 24px;
            border-radius: 5px;
            background: linear-gradient(135deg, #2563EB 0%, #06B6D4 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }}
        .gl-sidebar-name {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.88rem;
            font-weight: 600;
            color: {PALETTE.text_primary};
            line-height: 1.1;
        }}
        .gl-sidebar-sub {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            color: {PALETTE.text_muted};
            margin-top: 2px;
        }}
        .gl-sidebar-ver {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.67rem;
            color: {PALETTE.text_muted};
            background-color: rgba(24, 24, 30, 0.85);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 0.1rem 0.36rem;
            border-radius: 4px;
        }}
        .gl-nav-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.66rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {PALETTE.text_muted};
            padding: 0.2rem 0.35rem 0.35rem 0.35rem;
        }}
        .gl-sidebar-panel {{
            margin-top: 0.85rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(255, 255, 255, 0.09);
        }}

        /* Subtle scrollbars */
        ::-webkit-scrollbar {{
            width: 6px;
            height: 6px;
        }}
        ::-webkit-scrollbar-track {{
            background: transparent;
        }}
        ::-webkit-scrollbar-thumb {{
            background: #27272A;
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: #3F3F46;
        }}

        @media (max-width: 900px) {{
            .gl-metric-strip {{
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            }}
            .gl-metric-cell {{
                border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            }}
        }}
        </style>
        <div class="gl-bubble-stage" aria-hidden="true">
            <div class="gl-bubble gl-bubble-1"></div>
            <div class="gl-bubble gl-bubble-2"></div>
            <div class="gl-bubble gl-bubble-3"></div>
            <div class="gl-bubble gl-bubble-4"></div>
            <div class="gl-bubble gl-bubble-5"></div>
            <div class="gl-bubble gl-bubble-6"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    section: str = "~/workspace",
    right_html: str = "",
) -> None:
    """Render a computerized header with monospace path, title + cursor, and plain subtitle."""
    meta_block = f'<div class="gl-header-meta">{right_html}</div>' if right_html else ""
    st.markdown(
        f"""
        <div class="gl-page-header">
            <div>
                <div class="gl-breadcrumb">&gt; {html.escape(section)}</div>
                <div class="gl-page-title">{html.escape(title)}<span class="gl-cursor" aria-hidden="true"></span></div>
                <div class="gl-page-subtitle">{html.escape(subtitle)}</div>
            </div>
            {meta_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, meta: str = "") -> None:
    """Render a crisp compact section heading with optional right-aligned monospace metadata."""
    meta_html = f'<span class="gl-section-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="gl-section-head"><span class="gl-section-title">{html.escape(title)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_metric_strip(items: Sequence[tuple[str, str, str] | tuple[str, str]]) -> None:
    """Render a unified hairline-divided metric strip across N columns."""
    cols = max(1, len(items))
    cells: list[str] = []
    for item in items:
        label = item[0]
        value = item[1]
        subtext = item[2] if len(item) > 2 else ""
        sub_html = f'<div class="gl-metric-sub">{html.escape(subtext)}</div>' if subtext else ""
        cells.append(
            f'<div class="gl-metric-cell">'
            f'<div class="gl-metric-label">{html.escape(label)}</div>'
            f'<div class="gl-metric-value">{html.escape(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(
        f'<div class="gl-metric-strip" style="grid-template-columns: repeat({cols}, minmax(0, 1fr));">'
        + "".join(cells)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_kv_list(rows: Sequence[tuple[str, str]]) -> None:
    """Render a structured key-value specification table."""
    row_html = "".join(
        f'<div class="gl-kv-row">'
        f'<span class="gl-kv-key">{html.escape(k)}</span>'
        f'<span class="gl-kv-val">{html.escape(v)}</span>'
        f'</div>'
        for k, v in rows
    )
    st.markdown(f'<div class="gl-kv-list">{row_html}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a compact single-metric panel (kept for backward compatibility)."""
    sub_html = f'<div class="gl-metric-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="gl-card">
            <div class="gl-metric-label">{html.escape(label)}</div>
            <div class="gl-metric-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status_label: str) -> str:
    """Return a subtle styled HTML status pill with dot indicator."""
    lower = status_label.lower()
    if "converged" in lower or "analytical" in lower:
        cls = "gl-badge gl-badge-success"
    elif "diverged" in lower:
        cls = "gl-badge gl-badge-danger"
    elif "progress" in lower or "max" in lower:
        cls = "gl-badge gl-badge-warning"
    elif "not trained" in lower:
        cls = "gl-badge"
    else:
        cls = "gl-badge gl-badge-info"
    return f'<span class="{cls}"><span class="gl-badge-dot"></span>{html.escape(status_label)}</span>'

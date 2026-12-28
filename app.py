import streamlit as st
import base64
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from modules.muscle_model import FCR, fcr_force, fcr_moment_arm, fcr_muscle_length
from modules.subject_parameters import get_subject_parameters, SUBJECT_LABELS
from modules.recruitment import recruitment_curve
from modules.simulation import run_fes_simulation
from modules.validation import load_reference_csv, compare_with_reference
from modules.model_3d import build_wrist_figure


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="BioMotion Simulator",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# GLOBAL STYLE
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,500,0,0&display=swap');

    :root {
        --bg: #061321;
        --sidebar: #081a2b;
        --panel: #0d2237;
        --panel-2: #102b43;
        --line: #24516d;
        --text: #f2f8ff;
        --muted: #a9bfd1;
        --teal: #35e4d0;
        --teal-dark: #087f7b;
        --blue: #42a5f5;
        --orange: #ffad70;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 85% 8%, rgba(0, 154, 202, .11), transparent 24%),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(6, 19, 33, .92);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1c2e 0%, #071626 100%);
        border-right: 1px solid #1c3b53;
        min-width: 245px;
        max-width: 245px;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.35rem;
    }
    [data-testid="stSidebar"] * {
        color: var(--text);
    }
    .block-container {
        max-width: 1780px;
        padding: 1.65rem 2rem 2.6rem 2rem;
    }
    h1, h2, h3, h4 {
        color: var(--text) !important;
        letter-spacing: -.025em;
    }
    h1 { font-size: 2.05rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.45rem !important; font-weight: 750 !important; }
    h3 { font-size: 1.13rem !important; font-weight: 700 !important; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #d5e3ef;
    }
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
        font-size: .91rem;
    }

    /* Sidebar branding and navigation */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 5px 8px 28px 8px;
        color: var(--text);
    }
    .brand-symbol {
        width: 40px;
        height: 40px;
        flex: 0 0 40px;
        display: block;
        font-size: 0;
        line-height: 0;
        background-repeat: no-repeat;
        background-position: center;
        background-size: contain;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' fill='none' stroke='%2335e4d0' stroke-width='2.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='29' cy='7' r='4'/%3E%3Cpath d='M24 15l-7 8 8 5 6-7 7 3M17 23l-8 1-4 8M25 28l-5 9-9 5M31 24l7 8 5 1M20 37l-2 7M9 32l-5 2'/%3E%3C/svg%3E");
        filter: drop-shadow(0 0 8px rgba(53,228,208,.35));
    }
    .brand-name {
        font-size: 1.18rem;
        font-weight: 800;
        line-height: 1.12;
    }

    /* Sidebar navigation: real Streamlit buttons, not radio widgets. */
    [data-testid="stSidebar"] [data-testid="stRadio"] { display: none !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] {
        width: 100%;
        margin: 0 0 9px 0;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%;
        min-height: 58px;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 14px;
        padding: 12px 15px !important;
        border: 1px solid #2a4058 !important;
        border-radius: 14px !important;
        background: #14243a !important;
        color: #edf5ff !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 1.02rem !important;
        font-weight: 650 !important;
        line-height: 1.25 !important;
        box-shadow: none !important;
        transition: background .16s ease, border-color .16s ease;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        background: #192e48 !important;
        border-color: #42617e !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        background: #1b4669 !important;
        border: 1px solid #65adff !important;
        color: #ffffff !important;
        box-shadow: 0 0 0 1px rgba(101,173,255,.12), 0 4px 14px rgba(0,0,0,.12) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        margin: 0 !important;
        color: inherit !important;
        font-size: inherit !important;
        font-weight: inherit !important;
        white-space: nowrap !important;
    }
    /* SVG icons are embedded as CSS images; no icon font or emoji is used. */
    [data-testid="stSidebar"] [class*="st-key-nav_home"] button::before,
    [data-testid="stSidebar"] [class*="st-key-nav_motion"] button::before,
    [data-testid="stSidebar"] [class*="st-key-nav_musculoskeletal"] button::before,
    [data-testid="stSidebar"] [class*="st-key-nav_simulation"] button::before,
    [data-testid="stSidebar"] [class*="st-key-nav_results"] button::before {
        content: '';
        display: inline-block;
        flex: 0 0 20px;
        width: 20px;
        height: 20px;
        background-repeat: no-repeat;
        background-position: center;
        background-size: contain;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_home"] button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c8e5f7' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z'/%3E%3C/svg%3E");
    }
    [data-testid="stSidebar"] [class*="st-key-nav_motion"] button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c8e5f7' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='3'/%3E%3Cpath d='m6 15 4-4 3 3 5-6'/%3E%3C/svg%3E");
    }
    [data-testid="stSidebar"] [class*="st-key-nav_musculoskeletal"] button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c8e5f7' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M7.5 7.5 16.5 16.5M6 4a3 3 0 0 1 4.2 0l.8.8 2-2a3 3 0 1 1 4.2 4.2l-2 2 .8.8a3 3 0 1 1-4.2 4.2l-.8-.8-2 2A3 3 0 1 1 6.8 11l2-2L8 8.2A3 3 0 0 1 6 4Z'/%3E%3C/svg%3E");
    }
    [data-testid="stSidebar"] [class*="st-key-nav_simulation"] button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c8e5f7' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='m10 8 6 4-6 4z' fill='%23c8e5f7' stroke='none'/%3E%3C/svg%3E");
    }
    [data-testid="stSidebar"] [class*="st-key-nav_results"] button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c8e5f7' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 3v18h18M6 15l5-5 4 3 6-8M17 5h4v4'/%3E%3C/svg%3E");
    }

    /* Inputs */
    div[data-baseweb="select"] > div,
    .stNumberInput input,
    .stTextInput input {
        background: #102a41 !important;
        color: var(--text) !important;
        border-color: #31536d !important;
        border-radius: 9px !important;
        min-height: 42px;
    }
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: var(--teal) !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
        background: var(--teal) !important;
    }
    .stButton > button {
        min-height: 46px;
        border: 1px solid #42e8d6;
        border-radius: 10px;
        background: linear-gradient(100deg, #31dcca, #42ead8);
        color: #05212b;
        font-weight: 800;
        font-size: .98rem;
        transition: .15s ease;
    }
    .stButton > button:hover {
        border-color: #8ffff0;
        background: #8ffff0;
        color: #05212b;
        transform: translateY(-1px);
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #102b43, #0b2034);
        border: 1px solid #28516c;
        border-radius: 13px;
        padding: 15px 17px;
        min-height: 105px;
    }
    div[data-testid="stMetricLabel"] {
        color: #a9bfd1 !important;
        font-size: .86rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: var(--teal) !important;
        font-size: 1.7rem !important;
        font-weight: 800 !important;
    }
    [data-testid="stTabs"] button {
        color: #dceaf5 !important;
        font-weight: 700;
        font-size: .92rem;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #05212b !important;
        background: var(--teal) !important;
        border-radius: 9px 9px 0 0;
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background: var(--teal) !important;
    }

    /* Panels and headings */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(16,43,66,.94), rgba(9,29,47,.96));
        border: 1px solid #28516c !important;
        border-radius: 15px !important;
    }
    .eyebrow {
        color: var(--teal);
        font-size: .77rem;
        font-weight: 800;
        letter-spacing: .15em;
        margin-bottom: 13px;
    }
    .page-subtitle {
        color: #b5c9da;
        font-size: 1rem;
        margin-top: -8px;
        margin-bottom: 22px;
    }
    /* Home page: enlarged hero and feature cards to match the approved mockup. */
    [data-testid="stVerticalBlockBorderWrapper"]:has(.home-hero-anchor) {
        background: linear-gradient(112deg, #061827 0%, #071d30 58%, #06263b 100%) !important;
        border: 1px solid #285a76 !important;
        border-radius: 22px !important;
        padding: 20px 26px 16px 26px !important;
        min-height: 545px;
        box-shadow: inset 0 0 35px rgba(0, 164, 220, .035);
    }
    .home-hero-anchor { display: none; }
    .home-hero-copy { padding: 12px 8px 12px 4px; }
    .home-title {
        color: #f5f9ff;
        font-size: clamp(2.8rem, 4.2vw, 4.15rem);
        font-weight: 850;
        line-height: 1.04;
        margin: 0 0 18px 0;
        letter-spacing: -.045em;
    }
    .home-subtitle {
        color: #edf5fc;
        font-size: clamp(1.35rem, 1.8vw, 1.8rem);
        line-height: 1.28;
        font-weight: 750;
        margin-bottom: 20px;
        max-width: 720px;
    }
    .home-description {
        color: #c5d6e5;
        font-size: clamp(1.05rem, 1.2vw, 1.24rem);
        line-height: 1.55;
        max-width: 760px;
    }
    .home-art-frame {
        min-height: 495px;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 0 4px;
    }
    .home-art-frame img {
        display: block;
        width: min(100%, 560px);
        height: 510px;
        object-fit: contain;
        object-position: center bottom;
        filter: drop-shadow(0 0 20px rgba(0, 184, 255, .24));
    }
    .st-key-home_start button {
        min-height: 70px !important;
        padding: 0 34px !important;
        border-radius: 18px !important;
        font-size: 1.28rem !important;
        font-weight: 850 !important;
        background: linear-gradient(100deg, #2de2cd, #39e9d7) !important;
        color: #03212a !important;
        border: 1px solid #54f4e2 !important;
        box-shadow: 0 7px 22px rgba(25, 220, 200, .13) !important;
    }
    .st-key-home_start button:hover {
        background: #7bfff0 !important;
        transform: translateY(-2px);
    }
    .home-feature-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 24px;
        margin-top: 26px;
    }
    .home-feature-card {
        min-height: 195px;
        padding: 22px 20px 20px;
        border-radius: 21px;
        border: 1px solid #2c6684;
        background: linear-gradient(145deg, rgba(17, 55, 79, .97), rgba(9, 36, 58, .98));
        box-shadow: 0 9px 24px rgba(0,0,0,.13), inset 0 0 20px rgba(53,228,208,.025);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
    }
    .home-feature-icon {
        width: 48px;
        height: 48px;
        margin-bottom: 10px;
        color: #35e4d0;
        filter: drop-shadow(0 0 7px rgba(53,228,208,.16));
    }
    .home-feature-title {
        color: #f4f9ff;
        font-weight: 850;
        font-size: clamp(1.15rem, 1.35vw, 1.42rem);
        line-height: 1.3;
        margin-bottom: 9px;
    }
    .home-feature-desc {
        color: #c5d7e6;
        font-size: clamp(.98rem, 1.05vw, 1.12rem);
        line-height: 1.45;
    }
    @media (max-width: 1050px) {
        [data-testid="stVerticalBlockBorderWrapper"]:has(.home-hero-anchor) { min-height: 0; }
        .home-art-frame { min-height: 360px; }
        .home-art-frame img { height: 380px; }
        .home-feature-grid { gap: 12px; }
    }
    @media (max-width: 720px) {
        .home-feature-grid { grid-template-columns: 1fr; }
        .home-art-frame { min-height: 280px; }
        .home-art-frame img { height: 300px; }
    }
    .summary-label {
        color: #9fb6c9;
        font-size: .86rem;
        margin-bottom: 2px;
    }
    .summary-value {
        color: var(--teal);
        font-weight: 800;
        font-size: 1.02rem;
        margin-bottom: 15px;
    }
    .small-note {
        color: #9eb4c6;
        font-size: .82rem;
        line-height: 1.5;
    }
    .hill-schematic {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 8px;
        padding: 18px 4px;
        color: #eaf6ff;
    }
    .hill-element {
        min-width: 88px;
        padding: 13px 8px;
        border: 1px solid #4a9ab0;
        border-radius: 9px;
        text-align: center;
        background: #102c43;
        font-weight: 800;
    }
    .hill-element span {
        display: block;
        color: #adc5d7;
        font-size: .72rem;
        font-weight: 500;
        margin-top: 5px;
    }
    .hill-connector {
        color: var(--teal);
        font-size: 1.45rem;
        font-weight: 800;
    }
    @media (max-width: 900px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .home-title { font-size: 2rem; }
        [data-testid="stSidebar"] { min-width: 210px; max-width: 210px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SHARED HELPERS
# ============================================================
def section_title(title, subtitle):
    st.markdown(
        f"<div class='eyebrow'>BIOMOTION WORKSPACE</div><h1>{title}</h1>"
        f"<div class='page-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def style_plot(fig, height=360, show_legend=True):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,18,31,.45)",
        font=dict(family="Inter, sans-serif", color="#dceaf5", size=12),
        margin=dict(l=28, r=24, t=48, b=34),
        height=height,
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor="#244258", zerolinecolor="#31536d")
    fig.update_yaxes(gridcolor="#244258", zerolinecolor="#31536d")
    return fig


def make_anatomy_svg():
    """Self-contained decorative illustration for the Home dashboard."""
    return r"""
    <svg viewBox="0 0 430 500" xmlns="http://www.w3.org/2000/svg"
         style="width:100%;max-width:440px;height:auto;filter:drop-shadow(0 0 18px rgba(0,175,255,.28));">
      <defs>
        <linearGradient id="bmBone" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#b6f7ff"/>
          <stop offset=".5" stop-color="#2ab9f2"/>
          <stop offset="1" stop-color="#075d9f"/>
        </linearGradient>
        <linearGradient id="bmMuscle" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#ffc08a"/>
          <stop offset="1" stop-color="#ed5e59"/>
        </linearGradient>
        <filter id="bmGlow">
          <feGaussianBlur stdDeviation="4" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <g fill="none" stroke="url(#bmBone)" stroke-linecap="round" stroke-linejoin="round"
         filter="url(#bmGlow)">
        <path stroke-width="6" d="M214 24 C177 18 154 47 158 86 C160 111 176 132 198 139
          L197 163 L242 163 L239 136 C262 115 271 80 257 49 C247 29 232 23 214 24Z"/>
        <path stroke-width="2.5" d="M164 67 Q210 43 258 67 M163 88 Q210 67 263 89
          M176 111 Q213 96 250 111 M198 139 L199 163 M239 138 L240 163"/>
        <path stroke-width="8" d="M198 163 L166 187 L151 242 L166 298 L196 326
          L252 326 L282 298 L294 242 L277 187 L242 163"/>
        <path stroke-width="4" d="M220 164 L221 318 M178 191 Q220 173 264 191
          M163 214 Q220 240 285 214 M157 235 Q220 263 289 235
          M160 258 Q220 285 286 258 M169 280 Q220 306 276 280
          M184 301 Q220 319 262 301"/>
        <path stroke-width="6" d="M169 322 Q142 333 139 365 L174 394 L218 401
          L263 394 L297 365 Q290 334 253 322"/>
        <path stroke-width="8" d="M170 184 L126 207 L94 258 L65 300
          M275 184 L316 207 L345 257 L369 300"/>
        <path stroke-width="5" d="M126 207 L111 236 L94 258 L78 281
          M316 207 L330 235 L345 257 L359 281"/>
        <path stroke-width="5" d="M65 300 L49 319 M65 300 L70 323 M65 300 L84 312
          M369 300 L385 319 M369 300 L364 323 M369 300 L350 312"/>
        <path stroke-width="8" d="M185 394 L177 446 L165 490 M250 394 L259 446 L270 490"/>
      </g>
      <g fill="none" stroke="url(#bmMuscle)" stroke-width="13" stroke-linecap="round"
         filter="url(#bmGlow)">
        <path d="M282 190 Q311 201 325 231 L342 259"/>
        <path d="M294 203 Q316 221 330 249"/>
      </g>
      <g fill="#4ce8d8">
        <circle cx="220" cy="163" r="5"/><circle cx="316" cy="207" r="5"/>
        <circle cx="345" cy="257" r="5"/>
      </g>
    </svg>
    """


def sidebar_navigation():
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-symbol">directions_run</div>
              <div class="brand-name">BioMotion<br>Simulator</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pages = [
            ("Home", "nav_home"),
            ("Subject & Recruitment", "nav_subject"),
            ("Musculoskeletal Model", "nav_musculoskeletal"),
            ("FES Simulation", "nav_fes_simulation"),
            ("3D Model", "nav_model_3d"),
            ("Results & Validation", "nav_validation"),
        ]
        current = st.session_state.get("navigation", "Home")
        valid_pages = [item[0] for item in pages]
        if current not in valid_pages:
            current = "Home"
            st.session_state["navigation"] = current

        for page_name, widget_key in pages:
            is_active = current == page_name
            if st.button(
                page_name,
                key=widget_key,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["navigation"] = page_name
                st.rerun()
        st.markdown(
            "<div style='position:fixed;bottom:18px;color:#71899d;font-size:.8rem;'>"
            "BioMotion Simulator · FES–FCR Model</div>",
            unsafe_allow_html=True,
        )
    return st.session_state.get("navigation", "Home")


# ============================================================
# NAVIGATION
# ============================================================
page = sidebar_navigation()


# ============================================================
# 1. HOME / DASHBOARD
# ============================================================
if page == "Home":
    # Resolve the anatomy illustration from the project folders.
    # The uploaded project stores it at anatomy_file/anatomy_path/rb.png.
    project_dir = Path(__file__).resolve().parent
    anatomy_candidates = [
        project_dir / "anatomy_file" / "anatomy_path" / "rb.png",
        project_dir / "assets" / "anatomy_skeleton.png",
        project_dir / "anatomy_skeleton.png",
        project_dir / "anatomy_file" / "rb.png",
    ]
    anatomy_path = next((candidate for candidate in anatomy_candidates if candidate.is_file()), None)

    if anatomy_path is not None:
        with anatomy_path.open("rb") as anatomy_file:
            anatomy_b64 = base64.b64encode(anatomy_file.read()).decode("ascii")
    else:
        anatomy_b64 = ""
        st.warning(
            "Ilustrasi anatomi tidak ditemukan. Pastikan file "
            "`anatomy_file/anatomy_path/rb.png` ikut diunggah ke GitHub."
        )

    with st.container(border=True):
        st.markdown("<div class='home-hero-anchor'></div>", unsafe_allow_html=True)
        hero_text, hero_art = st.columns([1.12, 0.88], gap="large")
        with hero_text:
            st.markdown(
                """
                <div class="home-hero-copy">
                  <div class="eyebrow">INTERACTIVE BIOMECHANICS PLATFORM</div>
                  <div class="home-title">BioMotion Simulator</div>
                  <div class="home-subtitle">
                    Interactive 2D &amp; 3D Motion System and<br>
                    Musculoskeletal Modelling
                  </div>
                  <div class="home-description">
                    Aplikasi simulasi biomekanika manusia untuk memodelkan sistem
                    gerak (2D &amp; 3D) dan sistem muskuloskeletal, serta menganalisis
                    hubungan aktivasi otot, gaya otot, torsi sendi, dan gerakan yang
                    dihasilkan.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            if st.button("Mulai Simulasi  →", key="home_start", use_container_width=False):
                st.session_state["navigation"] = "Motion System"
                st.rerun()
        with hero_art:
            st.markdown(
                f"""
                <div class="home-art-frame">
                  <img src="data:image/png;base64,{anatomy_b64}"
                       alt="Ilustrasi kerangka manusia dengan otot biceps disorot"
                       loading="eager" />
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="home-feature-grid">
          <div class="home-feature-card">
            <svg class="home-feature-icon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <circle cx="12" cy="12" r="5"/><circle cx="36" cy="36" r="5"/>
              <circle cx="35" cy="12" r="4"/><path d="M17 12h10a8 8 0 0 1 8 8v11M31 36H21a8 8 0 0 1-8-8v-3"/>
            </svg>
            <div class="home-feature-title">Motion System Modelling</div>
            <div class="home-feature-desc">Pemodelan &amp; simulasi gerakan 2D dan 3D</div>
          </div>
          <div class="home-feature-card">
            <svg class="home-feature-icon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <circle cx="24" cy="8" r="4"/><path d="M24 14v25M10 19l14 4 14-4M15 40l9-13 9 13"/>
            </svg>
            <div class="home-feature-title">Musculoskeletal Modelling</div>
            <div class="home-feature-desc">Pemodelan gaya otot, torsi sendi, dan dinamika</div>
          </div>
          <div class="home-feature-card">
            <svg class="home-feature-icon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="6" y="5" width="36" height="38" rx="3"/><path d="M14 34V25M23 34V17M32 34V11"/>
            </svg>
            <div class="home-feature-title">Simulation &amp; Analysis</div>
            <div class="home-feature-desc">Integrasi model gerak dan otot serta analisis hasil</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 2. MOTION SYSTEM MODELLING
# ============================================================
elif page == "Subject & Recruitment":
    section_title(
        "Subject Parameters & Recruitment",
        "Konfigurasi karakteristik recruitment FCR berdasarkan parameter SubjectParam.m dan RecruitmentCurve.m dari dosen."
    )
    c1, c2 = st.columns([0.9, 1.45], gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Subject Configuration")
            subject_labels = [f"S{i}" for i in range(1, 11)] + [f"AS{i}" for i in range(1, 6)] + ["S16 (Paralyzed)"]
            subject_id = st.selectbox(
                "Subject model", list(range(1, 17)),
                format_func=lambda x: f"{subject_labels[x-1]} — {SUBJECT_LABELS[x]}",
                index=0, key="fes_subject_id"
            )
            p = get_subject_parameters(subject_id)
            st.markdown("---")
            st.subheader("FCR Recruitment Parameters")
            st.metric("Uc", f"{p['uc']:.3f}")
            st.metric("Uh", f"{p['uh']:.3f}")
            st.metric("Xc", f"{p['xc']:.3f}")
            st.metric("Yc", f"{p['yc']:.3f}")
            st.markdown("---")
            st.subheader("Activation Dynamics")
            st.write(f"Dead time: **{p['dead_time_s']*1000:.0f} ms**")
            st.write(f"Rise time constant (Tr): **{p['Tr']:.3f} s**")
            st.write(f"Fall time constant (Tf): **{p['Tf']:.3f} s**")
            st.write(f"Sampling interval (dt): **{p['dt']:.3f} s**")
            st.caption("Parameter recruitment dan delay mengikuti SubjectParam.m. FCR menggunakan indeks otot ke-8.")
    with c2:
        with st.container(border=True):
            st.subheader("FCR Recruitment Characteristic")
            intensity = np.linspace(0, 1, 301)
            recruitment = recruitment_curve(intensity, subject_id)
            rf = go.Figure()
            rf.add_trace(go.Scatter(x=intensity, y=recruitment, name="FCR recruitment", line=dict(color="#35e4d0", width=3)))
            rf.add_vline(x=p["xc"], line_dash="dash", line_color="#ffad70", annotation_text="Xc")
            rf.update_layout(xaxis_title="Normalized stimulation intensity", yaxis_title="Recruitment response", yaxis=dict(range=[0, 1.05]))
            st.plotly_chart(style_plot(rf, 390), use_container_width=True, config={"displayModeBar": False})
            selected_u = st.slider("Stimulation intensity", 0.0, 1.0, 0.8, 0.01, key="recruitment_probe")
            selected_response = float(recruitment_curve(np.array([selected_u]), subject_id)[0])
            st.metric("Recruitment response at selected intensity", f"{selected_response:.4f}")
            st.progress(float(np.clip(selected_response, 0, 1)))
            st.info("Kurva menggunakan Uc·tanh(Uh·(u−Xc))+Yc, kemudian nilai negatif dibatasi menjadi nol. Untuk S16, aturan khusus pada RecruitmentCurve.m diterapkan.")
    with st.container(border=True):
        st.subheader("Subject Parameter Overview")
        rows = []
        for sid in range(1, 17):
            sp = get_subject_parameters(sid)
            rows.append({"Subject": SUBJECT_LABELS[sid], "Uc": sp["uc"], "Uh": sp["uh"], "Xc": sp["xc"], "Yc": sp["yc"], "Dead time (ms)": sp["dead_time_s"]*1000, "Tr (s)": sp["Tr"], "Tf (s)": sp["Tf"]})
        st.dataframe(rows, use_container_width=True, hide_index=True)


elif page == "3D Model":
    section_title(
        "3D Wrist Model",
        "Interactive anatomical visualization of the wrist, FCR and FCU muscles.",
    )
    model_col, control_col = st.columns([1.55, 0.9], gap="large")
    with model_col:
        with st.container(border=True):
            st.subheader("Anatomical Wrist Visualization")
            st.caption("Drag to rotate · scroll to zoom · use the controls to inspect anatomy")
            bone_col, soft_col = st.columns(2)
            with bone_col:
                st.markdown("**Anatomical Structures**")
                show_radius = st.checkbox("Radius", True, key="wrist_radius")
                show_ulna = st.checkbox("Ulna", True, key="wrist_ulna")
                show_carpals = st.checkbox("Carpal Bones", True, key="wrist_carpals")
                show_metacarpals = st.checkbox("Metacarpals", True, key="wrist_metacarpals")
                show_phalanges = st.checkbox("Phalanges", True, key="wrist_phalanges")
            with soft_col:
                st.markdown("**Muscles & Tendons**")
                show_fcr = st.checkbox("FCR Muscle", True, key="wrist_fcr")
                show_fcu = st.checkbox("FCU Muscle", True, key="wrist_fcu")
                show_fcr_tendon = st.checkbox("FCR Tendon", True, key="wrist_fcr_tendon")
                show_fcu_tendon = st.checkbox("FCU Tendon", True, key="wrist_fcu_tendon")
            fig = build_wrist_figure(
                show_radius=show_radius, show_ulna=show_ulna,
                show_carpals=show_carpals, show_metacarpals=show_metacarpals,
                show_phalanges=show_phalanges, show_fcr=show_fcr,
                show_fcu=show_fcu, show_fcr_tendon=show_fcr_tendon,
                show_fcu_tendon=show_fcu_tendon,
                fcr_activation=st.session_state.get("wrist_fcr_activation", 70),
                fcu_activation=st.session_state.get("wrist_fcu_activation", 10),
            )
            st.plotly_chart(
                fig, use_container_width=True,
                config={"displayModeBar": True, "displaylogo": False,
                        "modeBarButtonsToRemove": ["lasso3d", "select3d"]},
            )
    with control_col:
        with st.container(border=True):
            st.subheader("Muscle Activation")
            st.caption("Adjust the activation level of each muscle (0–100%).")
            fcr_activation = st.slider(
                "FCR Activation (%)", 0, 100,
                int(st.session_state.get("wrist_fcr_activation", 70)),
                key="wrist_fcr_activation",
            )
            fcu_activation = st.slider(
                "FCU Activation (%)", 0, 100,
                int(st.session_state.get("wrist_fcu_activation", 10)),
                key="wrist_fcu_activation",
            )
            metric_a, metric_b = st.columns(2)
            metric_a.metric("FCR", f"{fcr_activation}%")
            metric_b.metric("FCU", f"{fcu_activation}%")
        with st.container(border=True):
            st.subheader("Simulation Playback")
            playback = st.slider("Playback position (s)", 0.0, 5.0, 0.0, 0.01, key="wrist_playback")
            st.caption(f"Current time: {playback:.2f} s")
            speed = st.selectbox("Playback speed", ["0.5×", "1.0×", "1.5×", "2.0×"], index=1, key="wrist_playback_speed")
            b1, b2 = st.columns(2)
            if b1.button("Reset Playback", use_container_width=True, key="wrist_reset"):
                st.session_state["wrist_playback"] = 0.0
                st.rerun()
            b2.button("Update Model", use_container_width=True, key="wrist_update")
    st.caption("Model 3D dibangun dari geometri prosedural untuk tujuan edukasi; bukan rekonstruksi klinis atau alat diagnosis.")


# ============================================================
# 3. MUSCULOSKELETAL MODELLING
# ============================================================
elif page == "Musculoskeletal Model":
    section_title(
        "FCR Musculoskeletal Model",
        "Model gaya otot, panjang otot, kecepatan kontraksi, moment arm, dan torsi wrist palmar-flexion berdasarkan Musculoskeletal.m."
    )
    pcol, vcol = st.columns([0.85, 1.4], gap="large")
    with pcol:
        with st.container(border=True):
            st.subheader("Model Parameters")
            theta_deg = st.slider("Wrist palmar-flexion angle (°)", -20.0, 80.0, 25.0, 1.0, key="ms_theta")
            omega_deg = st.slider("Angular velocity (°/s)", -180.0, 180.0, 0.0, 5.0, key="ms_omega")
            activation = st.slider("FCR activation", 0.0, 1.0, 0.6, 0.01, key="ms_activation")
            theta = np.deg2rad(theta_deg)
            omega = np.deg2rad(omega_deg)
            result = fcr_force(activation, theta, omega)
            st.markdown("---")
            st.metric("FCR Maximum Force", f"{FCR['fmax']:.2f} N")
            st.metric("FCR Muscle Length", f"{result['length']*1000:.2f} mm")
            st.metric("Moment Arm", f"{result['moment_arm']*1000:.2f} mm")
    with vcol:
        with st.container(border=True):
            st.subheader("Calculated Muscle Response")
            m1, m2, m3 = st.columns(3)
            m1.metric("Active FCR Force", f"{result['force']:.2f} N")
            m2.metric("Length Factor", f"{result['length_factor']:.3f}")
            m3.metric("Velocity Factor", f"{result['velocity_factor']:.3f}")
            torque = result["force"] * result["moment_arm"]
            st.metric("Active Wrist Torque", f"{torque:.4f} N·m")
            st.latex(r"F_{FCR}=A\\,F_{max}\\,LF\\,VF")
            st.latex(r"\\tau_{FCR}=F_{FCR}\\,r_{FCR}(\\theta)")
            st.caption("Force–length, force–velocity, muscle-length dan moment-arm calculations follow the FCR-specific expressions transcribed from Musculoskeletal.m.")
    with st.container(border=True):
        st.subheader("FCR Mechanical Characteristics")
        x1, x2 = st.columns(2, gap="large")
        with x1:
            angles = np.deg2rad(np.linspace(-20, 80, 250))
            lengths = np.array([fcr_muscle_length(q)*1000 for q in angles])
            fig_len = go.Figure(go.Scatter(x=np.rad2deg(angles), y=lengths, line=dict(color="#35e4d0", width=3), name="Muscle length"))
            fig_len.add_vline(x=theta_deg, line_dash="dash", line_color="#ffad70")
            fig_len.update_layout(xaxis_title="Wrist angle (°)", yaxis_title="FCR muscle length (mm)")
            st.plotly_chart(style_plot(fig_len, 330), use_container_width=True, config={"displayModeBar": False})
        with x2:
            arms = np.array([fcr_moment_arm(q)*1000 for q in angles])
            fig_arm = go.Figure(go.Scatter(x=np.rad2deg(angles), y=arms, line=dict(color="#a78bfa", width=3), name="Moment arm"))
            fig_arm.add_vline(x=theta_deg, line_dash="dash", line_color="#ffad70")
            fig_arm.update_layout(xaxis_title="Wrist angle (°)", yaxis_title="FCR moment arm (mm)")
            st.plotly_chart(style_plot(fig_arm, 330), use_container_width=True, config={"displayModeBar": False})


elif page == "FES Simulation":
    section_title(
        "Simulasi Muskuloskeletal Pergelangan Tangan",
        "Simulasi Functional Electrical Stimulation (FES) pada otot Flexor Carpi Radialis (FCR)."
    )

    # Layout mengikuti dashboard referensi: pengaturan di kiri, KPI di atas,
    # lalu tab respons, input-output, seluruh sendi, dan visualisasi tangan 3D.
    left, main = st.columns([0.78, 2.45], gap="medium")

    with left:
        with st.container(border=True):
            st.subheader("Pengaturan simulasi")
            subject_id = st.selectbox(
                "Subjek", list(range(1, 17)),
                format_func=lambda x: SUBJECT_LABELS[x], key="sim_fes_subject"
            )
            profile_label = st.radio(
                "Jenis masukan", ["Step", "Ramp", "Custom"],
                horizontal=True, key="sim_fes_profile_label"
            )
            profile = {
                "Step": "Step Response",
                "Ramp": "Ramp Response",
                "Custom": "Custom",
            }[profile_label]

            duration = st.slider("Durasi simulasi (s)", 10.0, 30.0, 30.0, 1.0, key="sim_fes_duration")
            amplitude = st.slider("Amplitudo stimulasi", 0.0, 1.0, 1.0, 0.01, key="sim_fes_amplitude")
            frequency = st.select_slider(
                "Frekuensi (Hz)", options=[10, 15, 20, 25, 30, 35, 40],
                value=20, key="sim_fes_frequency"
            )
            pulse_width = st.select_slider(
                "Pulse width (ms)", options=[0.1, 0.2, 0.3, 0.4, 0.5],
                value=0.2, key="sim_fes_pulse"
            )

            if profile == "Step Response":
                start_time = st.slider(
                    "Waktu mulai step (s)", 0.0, duration - 1.0,
                    min(5.0, duration - 1.0), 0.5, key="sim_step_start"
                )
                end_time = st.slider(
                    "Waktu selesai step (s)", start_time + 0.5, duration,
                    max(start_time + 0.5, min(25.0, duration)), 0.5,
                    key="sim_step_end"
                )
            elif profile == "Ramp Response":
                start_time = st.slider(
                    "Waktu mulai ramp (s)", 0.0, duration - 1.0,
                    min(10.0, duration - 1.0), 0.5, key="sim_ramp_start"
                )
                end_time = duration
            else:
                start_time = st.slider(
                    "Waktu mulai (s)", 0.0, duration - 0.5,
                    0.0, 0.5, key="sim_custom_start"
                )
                end_time = st.slider(
                    "Waktu selesai (s)", start_time + 0.5, duration,
                    duration, 0.5, key="sim_custom_end"
                )

            run_fes = st.button(
                "▶  Jalankan simulasi", type="primary",
                use_container_width=True, key="run_fes_simulation"
            )

        with st.container(border=True):
            st.subheader("Data")
            if "fes_simulation_data" in st.session_state:
                export_data = st.session_state["fes_simulation_data"]
                export_df = pd.DataFrame({
                    "Time (s)": export_data["time"],
                    "Stimulation": export_data["stim"],
                    "FCR activation": export_data["activation"],
                    "Wrist angle (deg)": export_data["angle"],
                    "FCR force (N)": export_data["force"],
                    "Active torque (N.m)": export_data["active_torque"],
                })
                st.download_button(
                    "Simpan hasil ke CSV",
                    export_df.to_csv(index=False).encode("utf-8"),
                    file_name="biomotion_fes_result.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="download_fes_csv",
                )
            else:
                st.caption("Jalankan simulasi untuk mengaktifkan ekspor data.")

    if run_fes or "fes_simulation_data" not in st.session_state:
        st.session_state["fes_simulation_data"] = run_fes_simulation(
            subject_id, profile, duration, amplitude, float(frequency),
            float(pulse_width), 0.001, start_time, end_time
        )
        st.session_state["fes_simulation_inputs"] = {
            "subject_id": subject_id, "profile": profile, "duration": duration,
            "amplitude": amplitude, "frequency": frequency,
            "pulse_width": pulse_width, "start_time": start_time, "end_time": end_time,
        }

    data = st.session_state["fes_simulation_data"]
    inputs = st.session_state.get("fes_simulation_inputs", {})
    t = np.asarray(data["time"], dtype=float)
    angle = np.asarray(data["angle"], dtype=float)
    stim = np.asarray(data["stim"], dtype=float)
    activation = np.asarray(data["activation"], dtype=float)

    # Calculate response summary values from the actual simulation output.
    peak_angle = float(np.max(angle)) if len(angle) else 0.0
    final_angle = float(angle[-1]) if len(angle) else 0.0
    start_candidates = np.where(angle > 1.0)[0]
    move_time = float(t[start_candidates[0]]) if len(start_candidates) else float("nan")
    peak_threshold_63 = 0.63 * peak_angle
    peak_threshold_95 = 0.95 * peak_angle
    t63_idx = np.where((t >= (move_time if np.isfinite(move_time) else 0)) & (angle >= peak_threshold_63))[0]
    t95_idx = np.where((t >= (move_time if np.isfinite(move_time) else 0)) & (angle >= peak_threshold_95))[0]
    t63 = float(t[t63_idx[0]]) if len(t63_idx) else float("nan")
    t95 = float(t[t95_idx[0]]) if len(t95_idx) else float("nan")

    with main:
        # Six compact KPI cards like the reference dashboard.
        metric_cols = st.columns(6)
        metric_cols[0].metric("Sudut maksimum", f"{peak_angle:.2f}°")
        metric_cols[1].metric("Sudut akhir", f"{final_angle:.2f}°")
        metric_cols[2].metric("Mulai bergerak", f"{move_time:.2f} s" if np.isfinite(move_time) else "—")
        metric_cols[3].metric("Mencapai 63%", f"{t63:.2f} s" if np.isfinite(t63) else "—")
        metric_cols[4].metric("Mencapai 95%", f"{t95:.2f} s" if np.isfinite(t95) else "—")
        metric_cols[5].metric("Aktivasi puncak", f"{float(np.max(activation)):.2f}")

        response_tabs = st.tabs([
            "Respons (gaya MATLAB)",
            "Input & output terpisah",
            "Semua sendi",
            "Tangan 3D",
        ])

        def dashboard_plot(fig, height=300, show_legend=False):
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#fffaf0",
                plot_bgcolor="#fffdf7",
                font=dict(family="Inter, Arial, sans-serif", color="#4b5563", size=11),
                margin=dict(l=42, r=18, t=48, b=38),
                height=height,
                showlegend=show_legend,
                legend=dict(orientation="h", y=1.08, x=0),
            )
            fig.update_xaxes(
                showgrid=True, gridcolor="#e9e1d2",
                zerolinecolor="#d9cfbd", linecolor="#d9cfbd"
            )
            fig.update_yaxes(
                showgrid=True, gridcolor="#e9e1d2",
                zerolinecolor="#d9cfbd", linecolor="#d9cfbd"
            )
            return fig

        def add_smooth_trace(fig, x, y, name, color, width=2.7):
            # Smoothing is visual only; source values and validation remain unchanged.
            fig.add_trace(go.Scatter(
                x=x, y=y, name=name, mode="lines",
                line=dict(color=color, width=width, shape="spline", smoothing=0.65),
            ))

        with response_tabs[0]:
            st.markdown(f"### {inputs.get('profile', profile)} · Subjek {inputs.get('subject_id', subject_id)} · FCR")
            st.caption("Respons sudut wrist hasil simulasi Python. Data referensi MATLAB dapat dibandingkan melalui tab Results & Validation.")
            response_fig = go.Figure()
            add_smooth_trace(response_fig, t, angle, "Wrist palmar-flexion", "#c96d72", 3.2)
            response_fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Sudut (deg)")
            st.plotly_chart(dashboard_plot(response_fig, 430), use_container_width=True, config={"displaylogo": False})

        with response_tabs[1]:
            input_col, output_col = st.columns(2, gap="large")
            with input_col:
                st.markdown("#### Input stimulasi FES")
                input_fig = go.Figure()
                input_fig.add_trace(go.Scatter(
                    x=t, y=stim, name="Stimulasi", mode="lines",
                    line=dict(color="#d5a15e", width=2.8, shape="hv"),
                ))
                input_fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Amplitudo ternormalisasi", yaxis=dict(range=[-0.05, 1.1]))
                st.plotly_chart(dashboard_plot(input_fig, 330), use_container_width=True, config={"displaylogo": False})
            with output_col:
                st.markdown("#### Output sudut wrist")
                output_fig = go.Figure()
                add_smooth_trace(output_fig, t, angle, "Sudut wrist", "#bd6d72", 3)
                output_fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Sudut (deg)")
                st.plotly_chart(dashboard_plot(output_fig, 330), use_container_width=True, config={"displaylogo": False})

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Aktivasi FCR")
                af = go.Figure()
                add_smooth_trace(af, t, activation, "Aktivasi FCR", "#7d77b8", 2.8)
                af.update_layout(xaxis_title="Waktu (s)", yaxis_title="Aktivasi", yaxis=dict(range=[0, 1.05]))
                st.plotly_chart(dashboard_plot(af, 280), use_container_width=True, config={"displaylogo": False})
            with c2:
                st.markdown("#### Gaya dan torsi FCR")
                ff = go.Figure()
                add_smooth_trace(ff, t, data["force"], "Gaya FCR (N)", "#4c9c9a", 2.6)
                ff.add_trace(go.Scatter(
                    x=t, y=data["active_torque"], name="Torsi aktif (N·m)",
                    yaxis="y2", mode="lines",
                    line=dict(color="#d5a15e", width=2.4, shape="spline", smoothing=0.55),
                ))
                ff.update_layout(
                    xaxis_title="Waktu (s)", yaxis=dict(title="Gaya (N)"),
                    yaxis2=dict(title="Torsi (N·m)", overlaying="y", side="right"),
                )
                st.plotly_chart(dashboard_plot(ff, 280, True), use_container_width=True, config={"displaylogo": False})

        with response_tabs[2]:
            st.markdown("### Respons seluruh sendi (data referensi MATLAB)")
            st.caption("CSV referensi dosen berisi sudut Deg1–Deg7 dan posisi Rad1–Rad7. Grafik berikut menampilkan sendi 4–7 seperti contoh dashboard.")
            ref_name = "Step Response Subject 1, FCR" if "Step" in inputs.get("profile", profile) else "Ramp Response Subject 1, FCR"
            ref_path = Path(__file__).resolve().parent / "data" / f"{ref_name}.csv"
            if ref_path.is_file():
                try:
                    ref_df = pd.read_csv(ref_path)
                    joint_specs = [
                        ("Deg4", "Siku (sendi 4)", "#59636f"),
                        ("Deg5", "Pronasi / supinasi (sendi 5)", "#c49a62"),
                        ("Deg6", "Pergelangan dorsi / palmar (sendi 6)", "#bd6d72"),
                        ("Deg7", "Pergelangan ulnar / radial (sendi 7)", "#9b8792"),
                    ]
                    joint_rows = st.columns(2, gap="large")
                    for j, (column, label, color) in enumerate(joint_specs):
                        with joint_rows[j % 2]:
                            if column in ref_df.columns and "Time" in ref_df.columns:
                                joint_fig = go.Figure()
                                add_smooth_trace(joint_fig, ref_df["Time"], ref_df[column], label, color, 2.8)
                                joint_fig.update_layout(title=label, xaxis_title="Waktu (s)", yaxis_title="Sudut (deg)")
                                st.plotly_chart(dashboard_plot(joint_fig, 275), use_container_width=True, config={"displaylogo": False})
                            else:
                                st.warning(f"Kolom {column} tidak tersedia pada {ref_name}.")
                except Exception as exc:
                    st.error(f"Gagal membaca CSV referensi: {exc}")
            else:
                st.warning(f"CSV referensi {ref_name}.csv tidak ditemukan pada folder data/.")
            st.info("Catatan: grafik seluruh sendi berasal dari CSV referensi MATLAB Subject 1. Model Python yang berjalan saat ini tetap merupakan model wrist FCR 1-DOF.")

        with response_tabs[3]:
            st.markdown("### Visualisasi anatomi pergelangan tangan")
            st.caption("Drag untuk memutar · scroll untuk zoom · gunakan panel untuk mengatur struktur anatomi.")
            anatomy_col, control_col = st.columns([1.7, 0.8], gap="medium")
            with control_col:
                show_radius = st.checkbox("Radius", True, key="dash_radius")
                show_ulna = st.checkbox("Ulna", True, key="dash_ulna")
                show_carpals = st.checkbox("Carpal bones", True, key="dash_carpals")
                show_metacarpals = st.checkbox("Metacarpals", True, key="dash_metacarpals")
                show_phalanges = st.checkbox("Phalanges", True, key="dash_phalanges")
                show_fcr = st.checkbox("FCR muscle", True, key="dash_fcr")
                show_fcu = st.checkbox("FCU muscle", True, key="dash_fcu")
                show_fcr_tendon = st.checkbox("FCR tendon", True, key="dash_fcr_tendon")
                show_fcu_tendon = st.checkbox("FCU tendon", True, key="dash_fcu_tendon")
            with anatomy_col:
                wrist_fig = build_wrist_figure(
                    show_radius=show_radius, show_ulna=show_ulna,
                    show_carpals=show_carpals, show_metacarpals=show_metacarpals,
                    show_phalanges=show_phalanges, show_fcr=show_fcr,
                    show_fcu=show_fcu, show_fcr_tendon=show_fcr_tendon,
                    show_fcu_tendon=show_fcu_tendon,
                    fcr_activation=int(float(np.max(activation)) * 100),
                    fcu_activation=10,
                )
                st.plotly_chart(
                    wrist_fig, use_container_width=True,
                    config={"displaylogo": False, "displayModeBar": True,
                            "modeBarButtonsToRemove": ["lasso3d", "select3d"]},
                )

    st.caption(
        f"Subjek: {SUBJECT_LABELS.get(inputs.get('subject_id', subject_id))} · "
        f"Profil: {inputs.get('profile', profile)} · dt = 0.001 s. "
        "Grafik disajikan dengan interpolasi visual; data numerik dan perhitungan model tidak diubah."
    )


elif page == "Results & Validation":
    section_title(
        "Results & Model Validation",
        "Analisis respons Step/Ramp dan perbandingan output simulasi Python dengan data referensi MATLAB dari dosen."
    )
    if "fes_simulation_data" not in st.session_state:
        st.info("Jalankan FES Simulation terlebih dahulu untuk menghasilkan respons wrist FCR.")
    else:
        data = st.session_state["fes_simulation_data"]
        inputs = st.session_state.get("fes_simulation_inputs", {})
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak wrist angle", f"{float(np.max(data['angle'])):.2f}°")
        k2.metric("Final wrist angle", f"{float(data['angle'][-1]):.2f}°")
        k3.metric("Peak FCR force", f"{float(np.max(data['force'])):.2f} N")
        k4.metric("Peak active torque", f"{float(np.max(data['active_torque'])):.4f} N·m")
        overview, compare = st.tabs(["Simulation Overview", "MATLAB Reference Validation"])
        with overview:
            st.subheader("Input–Output Response")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data["time"], y=data["stim"], name="FES input u(k)", line=dict(color="#42a5f5", width=2, shape="hv")))
            fig.add_trace(go.Scatter(x=data["time"], y=data["angle"], name="Wrist angle Deg6", yaxis="y2", line=dict(color="#35e4d0", width=3)))
            fig.update_layout(xaxis_title="Time (s)", yaxis=dict(title="Normalized stimulation", range=[-0.05,1.1]), yaxis2=dict(title="Wrist palmar-flexion angle (°)", overlaying="y", side="right"))
            st.plotly_chart(style_plot(fig, 390), use_container_width=True, config={"displayModeBar": False})
            c1,c2=st.columns(2)
            with c1:
                st.subheader("Activation Dynamics")
                af=go.Figure(go.Scatter(x=data["time"],y=data["activation"],name="FCR activation",line=dict(color="#a78bfa",width=2.5)))
                af.update_layout(xaxis_title="Time (s)",yaxis_title="Activation",yaxis=dict(range=[0,1.05]))
                st.plotly_chart(style_plot(af,280),use_container_width=True,config={"displayModeBar":False})
            with c2:
                st.subheader("Force and Torque")
                ff=go.Figure()
                ff.add_trace(go.Scatter(x=data["time"],y=data["force"],name="FCR force (N)",line=dict(color="#35e4d0",width=2.5)))
                ff.add_trace(go.Scatter(x=data["time"],y=data["active_torque"],name="Active torque (N·m)",yaxis="y2",line=dict(color="#ffad70",width=2)))
                ff.update_layout(xaxis_title="Time (s)",yaxis=dict(title="Force (N)"),yaxis2=dict(title="Torque (N·m)",overlaying="y",side="right"))
                st.plotly_chart(style_plot(ff,280),use_container_width=True,config={"displayModeBar":False})
        with compare:
            st.subheader("Reference Dataset")
            reference_choice = st.selectbox("MATLAB reference", ["Step Response Subject 1, FCR", "Ramp Response Subject 1, FCR"], key="fes_reference_choice")
            reference_dir = Path(__file__).parent / "data"
            reference_path = reference_dir / f"{reference_choice}.csv"
            st.caption(
                "CSV referensi dibaca otomatis dari folder data/. "
                "Kolom Time, Stim, dan Deg6 digunakan untuk membandingkan "
                "hasil simulasi Python dengan output MATLAB dosen."
            )

            if reference_path.exists():
                st.success(f"Reference file ready: {reference_path.name}")
            else:
                st.error(
                    f"File referensi tidak ditemukan: {reference_path}. "
                    "Pastikan kedua CSV tersedia di folder data/ pada repository."
                )

            if st.button(
                "Compare with MATLAB reference",
                type="primary",
                key="fes_compare_reference",
                disabled=not reference_path.exists(),
            ):
                try:
                    ref = load_reference_csv(reference_path, reference_choice)
                    result = compare_with_reference(data, ref)
                    st.session_state["fes_validation_result"] = result
                    st.session_state["fes_validation_profile"] = reference_choice
                except Exception as exc:
                    st.error(f"Unable to read reference CSV: {exc}")
            if "fes_validation_result" in st.session_state:
                result = st.session_state["fes_validation_result"]
                a,b,c=st.columns(3)
                a.metric("MAE",f"{result['mae']:.3f}°")
                b.metric("RMSE",f"{result['rmse']:.3f}°")
                c.metric("Maximum absolute error",f"{result['max_abs_error']:.3f}°")
                vf=go.Figure()
                vf.add_trace(go.Scatter(x=result["time"],y=result["reference_angle"],name="MATLAB reference",line=dict(color="#ffad70",width=2.5)))
                vf.add_trace(go.Scatter(x=result["time"],y=result["simulated_angle"],name="Python simulation",line=dict(color="#35e4d0",width=2.5)))
                vf.update_layout(xaxis_title="Time (s)",yaxis_title="Wrist palmar-flexion angle (°)")
                st.plotly_chart(style_plot(vf,390),use_container_width=True,config={"displayModeBar":False})
                ef=go.Figure(go.Scatter(x=result["time"],y=result["error"],name="Python - MATLAB",line=dict(color="#a78bfa",width=2)))
                ef.add_hline(y=0,line_dash="dash",line_color="#9eb7cb")
                ef.update_layout(xaxis_title="Time (s)",yaxis_title="Angle error (°)")
                st.plotly_chart(style_plot(ef,250,False),use_container_width=True,config={"displayModeBar":False})
                st.warning("Interpretasi: MAE/RMSE mengukur perbedaan output. Karena Python menggunakan reduksi 1-DOF sedangkan MotionEquation.m dosen adalah sistem terkopel 7-DOF, hasil ini merupakan validasi perbandingan output, bukan bukti reproduksi matematis penuh.")


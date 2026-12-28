import streamlit as st
import base64
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

from modules.motion_system import (
    make_2d_arm_figure,
    make_3d_arm_figure,
    motion_curves,
)
from modules.musculoskeletal import (
    hill_muscle_result,
    activation_curve,
    force_length_curve,
    force_velocity_curve,
    torque_curve,
)
from modules.simulation import run_elbow_simulation
from modules.evaluation import evaluate_simulation, compare_scenarios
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
        # Five dedicated buttons: avoids radio circles and keeps each menu item
        # as a full-width navigation card like the reference screenshot.
        pages = [
            ("Home", "nav_home"),
            ("Motion System", "nav_motion"),
            ("Musculoskeletal", "nav_musculoskeletal"),
            ("Simulation", "nav_simulation"),
            ("FES Configuration", "nav_fes_config"),
            ("FES Simulation", "nav_fes_simulation"),
            ("3D Model", "nav_model_3d"),
            ("Results", "nav_results"),
            ("Validation", "nav_validation"),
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
        selected = st.session_state.get("navigation", "Home")
        st.markdown(
            "<div style='position:fixed;bottom:18px;color:#71899d;font-size:.8rem;'>"
            "BioMotion Simulator · Version 1.0.0</div>",
            unsafe_allow_html=True,
        )
    return selected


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
elif page == "Motion System":
    section_title(
        "Motion System Modelling",
        "Konfigurasi parameter simulasi gerakan 2D.",
    )
    config_tab, visual_tab = st.tabs(
        ["Simulation Configuration", "2D Visualization"]
    )

    with config_tab:
        params_col, summary_col = st.columns([1.55, 0.9], gap="large")
        with params_col:
            with st.container(border=True):
                st.subheader("Simulation Parameters")
                left, right = st.columns(2, gap="medium")
                with left:
                    body_segment = st.selectbox(
                        "Body Segment",
                        ["Upper Limb (Lengan)"],
                        key="motion_body_segment",
                    )
                    movement_type = st.selectbox(
                        "Movement Type",
                        ["Elbow Flexion – Extension"],
                        key="motion_movement_type",
                    )
                    initial_angle = st.slider(
                        "Initial Angle (°)", 0, 150, 0, key="motion_initial"
                    )
                with right:
                    final_angle = st.slider(
                        "Final Angle (°)", 0, 150, 120, key="motion_final"
                    )
                    angular_speed = st.slider(
                        "Angular Speed (°/s)", 10, 180, 60, key="motion_speed"
                    )
                    duration = st.slider(
                        "Duration (s)", 1.0, 10.0, 5.0, 0.5, key="motion_duration"
                    )

                length_col1, length_col2 = st.columns(2)
                with length_col1:
                    upper_len = st.slider(
                        "Upper-arm length (m)", 0.20, 0.40, 0.30, 0.01,
                        key="motion_upper_length",
                    )
                with length_col2:
                    fore_len = st.slider(
                        "Forearm length (m)", 0.18, 0.36, 0.26, 0.01,
                        key="motion_fore_length",
                    )

                sample_interval = 0.01
                total_samples = int(round(duration / sample_interval)) + 1
                run_motion = st.button(
                    "▶  Run Simulation",
                    key="run_motion_configuration",
                    use_container_width=True,
                )
                if run_motion:
                    t_motion, angle_motion, velocity_motion = motion_curves(
                        initial_angle, final_angle, duration, n=total_samples
                    )
                    st.session_state["motion_result"] = {
                        "time": t_motion,
                        "angle": angle_motion,
                        "velocity": velocity_motion,
                        "upper_len": upper_len,
                        "fore_len": fore_len,
                        "duration": duration,
                        "initial_angle": initial_angle,
                        "final_angle": final_angle,
                        "angular_speed": angular_speed,
                    }
                    st.success("Motion configuration berhasil dijalankan.")

        with summary_col:
            with st.container(border=True):
                st.subheader("Configuration Summary")
                summary_items = [
                    ("Body Segment", body_segment),
                    ("Movement Type", movement_type),
                    ("Angle Range", f"{initial_angle}° – {final_angle}°"),
                    ("Angular Speed", f"{angular_speed} °/s"),
                    ("Duration", f"{duration:.1f} s"),
                    ("Total Samples", f"{total_samples:,}"),
                ]
                for label, value in summary_items:
                    st.markdown(
                        f"<div class='summary-label'>{label}</div>"
                        f"<div class='summary-value'>{value}</div>",
                        unsafe_allow_html=True,
                    )
                if "motion_result" in st.session_state:
                    st.success("Simulation configured")
                else:
                    st.info("Atur parameter lalu tekan Run Simulation.")

    with visual_tab:
        saved = st.session_state.get("motion_result")
        if saved is None:
            st.info("Atur parameter pada tab Simulation Configuration, lalu jalankan simulasi.")
            visual_angle = 120.0
            visual_upper, visual_fore = 0.30, 0.26
            visual_duration = 5.0
            visual_t = np.linspace(0, visual_duration, 101)
            visual_angles = np.linspace(0, visual_angle, 101)
            visual_velocity = np.gradient(visual_angles, visual_t)
        else:
            visual_angle = float(saved["angle"][-1])
            visual_upper, visual_fore = saved["upper_len"], saved["fore_len"]
            visual_duration = saved["duration"]
            visual_t = saved["time"]
            visual_angles = saved["angle"]
            visual_velocity = saved["velocity"]

        with st.container():
            figure_col, metrics_col = st.columns([1.45, 0.8], gap="large")
            with figure_col:
                with st.container(border=True):
                    st.subheader("2D Motion Visualization")
                    angle_index = st.slider(
                        "Playback position",
                        0,
                        len(visual_t) - 1,
                        len(visual_t) - 1,
                        key="motion_2d_playback",
                    )
                    st.plotly_chart(
                        style_plot(
                            make_2d_arm_figure(
                                float(visual_angles[angle_index]),
                                visual_upper,
                                visual_fore,
                            ),
                            430,
                            False,
                        ),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                    st.caption(
                        f"t = {visual_t[angle_index]:.2f} s  |  "
                        f"θ = {visual_angles[angle_index]:.1f}°"
                    )
            with metrics_col:
                with st.container(border=True):
                    st.subheader("Motion Information")
                    st.metric("Joint Angle", f"{visual_angles[angle_index]:.1f}°")
                    st.metric("Angular Velocity", f"{visual_velocity[angle_index]:.1f} °/s")
                    st.metric("Duration", f"{visual_duration:.1f} s")
                    st.metric(
                        "Range of Motion",
                        f"{abs(visual_angles[-1] - visual_angles[0]):.1f}°",
                    )
                with st.container(border=True):
                    st.subheader("Angle Response")
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=visual_t,
                            y=visual_angles,
                            name="Joint angle",
                            line=dict(color="#35e4d0", width=3),
                        )
                    )
                    fig.add_vline(
                        x=float(visual_t[angle_index]),
                        line_dash="dash",
                        line_color="#ffad70",
                    )
                    fig.update_layout(xaxis_title="Time (s)", yaxis_title="Angle (°)")
                    st.plotly_chart(
                        style_plot(fig, 250),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )



# ============================================================
# 3D WRIST MODEL
# ============================================================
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
elif page == "Musculoskeletal":
    section_title(
        "Musculoskeletal Modelling",
        "Pemodelan aktivasi otot, gaya otot, dan torsi sendi menggunakan Hill-Type Muscle Model.",
    )
    model_tab, length_tab, velocity_tab, torque_tab = st.tabs(
        ["Model Otot", "Length–Force", "Velocity–Force", "Joint Torque"]
    )

    with model_tab:
        parameter_col, model_col, result_col = st.columns(
            [0.95, 1.15, 0.95], gap="medium"
        )
        with parameter_col:
            with st.container(border=True):
                st.subheader("Muscle Parameters")
                muscle_name = st.selectbox(
                    "Muscle",
                    ["Biceps Brachii", "Triceps Brachii"],
                    key="hill_muscle_name",
                )
                activation = st.slider(
                    "Activation (a)", 0.0, 1.0, 0.60, 0.05,
                    key="hill_activation",
                )
                fmax = st.number_input(
                    "Max Force (Fmax) · N",
                    min_value=100.0,
                    max_value=3000.0,
                    value=1500.0 if muscle_name == "Biceps Brachii" else 1200.0,
                    step=50.0,
                    key="hill_fmax",
                )
                norm_length = st.slider(
                    "Muscle Length (l/l₀)",
                    0.5, 1.5, 1.0, 0.05,
                    key="hill_length",
                )
                norm_velocity = st.slider(
                    "Contraction Velocity (v/vmax)",
                    -1.0, 1.0, 0.0, 0.05,
                    key="hill_velocity",
                )
                moment_arm = st.slider(
                    "Moment Arm (m)",
                    0.01, 0.08, 0.04, 0.005,
                    key="hill_moment_arm",
                )
                calculate_muscle = st.button(
                    "▦  Calculate",
                    use_container_width=True,
                    key="calculate_muscle",
                )
                if calculate_muscle:
                    st.session_state["hill_calculation_done"] = True

        muscle_result = hill_muscle_result(
            activation, fmax, norm_length, norm_velocity, moment_arm
        )

        with model_col:
            with st.container(border=True):
                st.subheader("Hill-Type Muscle Model")
                st.latex(r"F_{active}=aF_{max}f_l(l)f_v(v)")
                st.latex(r"F_{total}=F_{active}+F_{passive}")
                st.markdown(
                    """
                    <div class="hill-schematic">
                      <div class="hill-element">CE<span>Contractile<br>Element</span></div>
                      <div class="hill-connector">—</div>
                      <div class="hill-element">SE<span>Series Elastic<br>Element</span></div>
                    </div>
                    <div style="text-align:center;color:#a9bfd1;font-size:.9rem;">
                      PE · Parallel Elastic Element
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("---")
                st.markdown("**Model components**")
                st.markdown(
                    "- **CE:** Contractile Element\n"
                    "- **SE:** Series Elastic Element\n"
                    "- **PE:** Parallel Elastic Element"
                )
                st.caption(
                    "Model Hill-type edukasional untuk memperlihatkan hubungan aktivasi, "
                    "panjang, kecepatan, dan gaya otot."
                )

        with result_col:
            with st.container(border=True):
                st.subheader("Calculation Results")
                st.metric("Active Force", f"{muscle_result['active_force']:.1f} N")
                st.metric("Total Force", f"{muscle_result['total_force']:.1f} N")
                st.metric("Muscle Torque", f"{muscle_result['torque']:.2f} N·m")
                st.metric("Activation", f"{activation:.2f}")
                if st.session_state.get("hill_calculation_done", False):
                    st.success("Muscle calculation updated.")
            with st.container(border=True):
                st.subheader("Muscle Activation")
                time_activation, activation_values = activation_curve(
                    activation, duration=5.0
                )
                fig = go.Figure(
                    go.Scatter(
                        x=time_activation,
                        y=activation_values,
                        line=dict(color="#35e4d0", width=3),
                        name="Activation",
                    )
                )
                fig.update_layout(
                    xaxis_title="Time (s)",
                    yaxis_title="Activation",
                    yaxis=dict(range=[0, 1]),
                )
                st.plotly_chart(
                    style_plot(fig, 245, False),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    with length_tab:
        with st.container(border=True):
            st.subheader("Length–Force Relationship")
            lengths, length_forces = force_length_curve()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=lengths,
                    y=length_forces,
                    mode="lines",
                    line=dict(color="#35e4d0", width=4),
                    fill="tozeroy",
                    fillcolor="rgba(53,228,208,.10)",
                    name="Active force",
                )
            )
            fig.add_vline(
                x=1.0, line_dash="dash", line_color="#ffad70",
                annotation_text="Optimal length",
            )
            fig.update_layout(
                xaxis_title="Normalized Muscle Length (l/l₀)",
                yaxis_title="Normalized Active Force",
            )
            st.plotly_chart(
                style_plot(fig, 440, False),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.info(
                "Gaya aktif mencapai nilai maksimum pada panjang otot optimal "
                "(l/l₀ = 1.0) pada model ilustratif ini."
            )

    with velocity_tab:
        with st.container(border=True):
            st.subheader("Force–Velocity Relationship")
            velocities, velocity_forces = force_velocity_curve()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=velocities,
                    y=velocity_forces,
                    line=dict(color="#a78bfa", width=4),
                    name="Force–velocity",
                )
            )
            fig.add_vline(x=0, line_dash="dash", line_color="#ffad70")
            fig.update_layout(
                xaxis_title="Normalized Contraction Velocity (v/vmax)",
                yaxis_title="Normalized Active Force",
            )
            st.plotly_chart(
                style_plot(fig, 440, False),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.info(
                "Kecepatan positif merepresentasikan pemendekan otot (concentric), "
                "sedangkan kecepatan negatif merepresentasikan pemanjangan otot (eccentric)."
            )

    with torque_tab:
        torque_parameter, torque_result = st.columns([1, 1], gap="large")
        with torque_parameter:
            with st.container(border=True):
                st.subheader("Joint Torque Parameters")
                joint_angle = st.slider(
                    "Joint Angle (°)", 0, 150, 90, key="joint_torque_angle"
                )
                muscle_force = st.slider(
                    "Muscle Force (N)", 0, 2000, 900, 25,
                    key="joint_torque_force",
                )
                torque_arm = st.slider(
                    "Moment Arm (m)", 0.01, 0.08, 0.04, 0.005,
                    key="joint_torque_arm",
                )
        with torque_result:
            with st.container(border=True):
                st.subheader("Joint Torque Result")
                joint_torque = torque_curve(muscle_force, torque_arm)
                st.metric("Calculated Torque", f"{joint_torque:.2f} N·m")
                st.latex(r"\tau = F \times r")
                st.write(f"Joint angle: **{joint_angle}°**")
                st.write(f"Muscle force: **{muscle_force:.1f} N**")
                st.write(f"Moment arm: **{torque_arm:.3f} m**")


# ============================================================
# FES MODEL CONFIGURATION
# ============================================================
elif page == "FES Configuration":
    section_title("FES Model Configuration", "Subject-specific recruitment and activation parameters for FCR stimulation.")
    left, right = st.columns([0.9, 1.35], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Subject Model")
            subject_id = st.selectbox("Subject", list(SUBJECT_LABELS), format_func=lambda x: SUBJECT_LABELS[x], index=0, key="fes_config_subject")
            p = get_subject_parameters(subject_id)
            st.markdown("**FCR Recruitment Parameters**")
            st.metric("u_c", f"{p['uc']:.3f}")
            st.metric("u_h", f"{p['uh']:.3f}")
            st.metric("x_c", f"{p['xc']:.3f}")
            st.metric("y_c", f"{p['yc']:.3f}")
            st.markdown("---")
            st.markdown("**Activation Dynamics**")
            st.write(f"Delay: **{p['dead_time_s']*1000:.0f} ms**")
            st.write(f"Tᵣ: **{p['Tr']*1000:.0f} ms** · Tբ: **{p['Tf']*1000:.0f} ms**")
            st.markdown("**Stimulation defaults**")
            st.write(f"Frequency: **{p['frequency_hz']:.0f} Hz** · Pulse width: **{p['pulse_width_ms']:.1f} ms**")
    with right:
        with st.container(border=True):
            st.subheader("Recruitment Characteristic")
            stim_range = np.linspace(0, 1, 201)
            recruit = recruitment_curve(stim_range, subject_id)
            rf = go.Figure(go.Scatter(x=stim_range, y=recruit, mode="lines", name="FCR recruitment", line=dict(color="#35e4d0", width=3)))
            rf.update_layout(xaxis_title="Normalized stimulation intensity, u", yaxis_title="Recruited muscle fibers, s(u)", yaxis=dict(range=[0, 1]))
            st.plotly_chart(style_plot(rf, 360, False), use_container_width=True, config={"displayModeBar": False})
            st.latex(r"s(u)=u_c\tanh(u_h(u-x_c))+y_c")
            st.caption("Parameter values are taken from SubjectParam.m; recruitment equation follows RecruitmentCurve.m.")

# ============================================================
# FES SIMULATION
# ============================================================
elif page == "FES Simulation":
    section_title("FES Wrist Simulation", "1-DOF wrist palmar-flexion response driven by electrical stimulation of FCR.")
    setup, output = st.columns([0.85, 1.45], gap="large")
    with setup:
        with st.container(border=True):
            st.subheader("Simulation Setup")
            subject_id = st.selectbox("Subject Model", list(SUBJECT_LABELS), format_func=lambda x: SUBJECT_LABELS[x], key="fes_subject")
            profile = st.selectbox("Stimulation Pattern", ["Step Response", "Ramp Response", "Custom"], key="fes_profile")
            duration = st.slider("Duration (s)", 10.0, 30.0, 30.0, 1.0, key="fes_duration")
            amplitude = st.slider("Stimulation Intensity", 0.0, 1.0, 1.0, 0.01, key="fes_amplitude")
            frequency = st.select_slider("Frequency (Hz)", options=[10, 15, 20, 25, 30, 40], value=20, key="fes_frequency")
            pulse_width = st.select_slider("Pulse Width (ms)", options=[0.1, 0.2, 0.3, 0.4, 0.5], value=0.2, key="fes_pulse_width")
            if profile == "Custom":
                start_time = st.number_input("Start time (s)", 0.0, float(duration), 5.0, 0.5, key="fes_custom_start")
                end_time = st.number_input("End time (s)", float(start_time), float(duration), min(float(duration), 25.0), 0.5, key="fes_custom_end")
            elif profile == "Step Response":
                start_time, end_time = 5.0, min(25.0, float(duration))
            else:
                start_time, end_time = 10.0, float(duration)
            run_fes = st.button("▶  Run FES Simulation", type="primary", use_container_width=True, key="run_fes_simulation")
            st.caption("Default timing follows the supplied MATLAB Step/Ramp generators (dt = 1 ms, 20 Hz, 0.2 ms pulse width, 50 ms delay).")
    if run_fes or "fes_simulation_data" not in st.session_state:
        st.session_state["fes_simulation_data"] = run_fes_simulation(subject_id, profile, duration, amplitude, frequency, pulse_width, 0.001, start_time, end_time)
        st.session_state["fes_simulation_inputs"] = {"subject_id": subject_id, "profile": profile, "duration": duration}
    fes = st.session_state["fes_simulation_data"]
    with output:
        with st.container(border=True):
            st.subheader("Wrist Palmar-Flexion Output")
            k1,k2,k3=st.columns(3)
            k1.metric("Peak Angle", f"{np.max(fes['angle']):.2f}°")
            k2.metric("FCR Activation", f"{fes['activation'][-1]:.3f}")
            k3.metric("Peak FCR Force", f"{np.max(fes['force']):.2f} N")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=fes['time'],y=fes['stim'],name="Stimulus u",line=dict(color="#38bdf8",width=2,shape="hv")))
            fig.add_trace(go.Scatter(x=fes['time'],y=fes['angle'],name="Wrist angle θ",yaxis="y2",line=dict(color="#35e4d0",width=3)))
            fig.update_layout(xaxis_title="Time (s)",yaxis=dict(title="Normalized stimulation",range=[-0.05,1.1]),yaxis2=dict(title="Wrist angle (°)",overlaying="y",side="right"))
            st.plotly_chart(style_plot(fig,350),use_container_width=True,config={"displayModeBar":False})
        with st.container(border=True):
            st.subheader("Muscle and Joint Dynamics")
            dyn=go.Figure()
            dyn.add_trace(go.Scatter(x=fes['time'],y=fes['activation'],name="FCR activation"))
            dyn.add_trace(go.Scatter(x=fes['time'],y=fes['force'],name="FCR force (N)",yaxis="y2"))
            dyn.update_layout(xaxis_title="Time (s)",yaxis=dict(title="Activation",range=[0,1]),yaxis2=dict(title="Force (N)",overlaying="y",side="right"))
            st.plotly_chart(style_plot(dyn,290),use_container_width=True,config={"displayModeBar":False})
            st.caption("This is a reduced 1-DOF wrist model using the FCR muscle-length, moment-arm, force-velocity and passive-wrist terms. It is not the full coupled 7-DOF MotionEquation implementation.")

# ============================================================
# 4. SIMULATION
# ============================================================
elif page == "Simulation":
    section_title(
        "Simulation",
        "Legacy elbow demonstration. Untuk model FES–FCR pergelangan tangan, gunakan halaman FES Simulation.",
    )
    setup_col, model_col, playback_col = st.columns(
        [0.88, 1.35, 0.88], gap="medium"
    )

    with setup_col:
        with st.container(border=True):
            st.subheader("Simulation Configuration")
            subject = st.selectbox(
                "Subject", ["Subject 1", "Subject 2", "Subject 3"],
                key="simulation_subject",
            )
            target_muscle = st.selectbox(
                "Target Muscle",
                ["Biceps Brachii", "Triceps Brachii"],
                key="simulation_target_muscle",
            )
            stimulation_type = st.selectbox(
                "Activation Profile",
                ["Step Response", "Ramp Response"],
                key="simulation_profile",
            )
            biceps_activation = st.slider(
                "Biceps Activation", 0.0, 1.0, 0.70, 0.05,
                key="simulation_biceps",
            )
            triceps_activation = st.slider(
                "Triceps Activation", 0.0, 1.0, 0.10, 0.05,
                key="simulation_triceps",
            )
            target_angle = st.slider(
                "Target Joint Angle (°)", 0, 140, 110,
                key="simulation_target_angle",
            )
            load = st.slider(
                "External Load (kg)", 0.0, 5.0, 0.5, 0.1,
                key="simulation_load",
            )
            simulation_duration = st.slider(
                "Simulation Duration (s)", 1.0, 10.0, 5.0, 0.5,
                key="simulation_duration",
            )
            run_simulation = st.button(
                "▶  Run Simulation",
                key="run_full_simulation",
                use_container_width=True,
            )

    if run_simulation or "simulation_data" not in st.session_state:
        simulation_data = run_elbow_simulation(
            biceps_activation,
            triceps_activation,
            target_angle,
            load,
            simulation_duration,
        )
        st.session_state["simulation_data"] = simulation_data
        st.session_state["simulation_inputs"] = {
            "subject": subject,
            "target_muscle": target_muscle,
            "stimulation_type": stimulation_type,
            "a_b": biceps_activation,
            "a_t": triceps_activation,
            "target": target_angle,
            "mass": load,
            "duration": simulation_duration,
        }

    data = st.session_state["simulation_data"]
    saved_inputs = st.session_state.get("simulation_inputs", {})
    with model_col:
        with st.container(border=True):
            st.subheader("3D Musculoskeletal Visualization")
            max_index = len(data["time"]) - 1
            playback_index = st.slider(
                "Simulation Playback",
                0,
                max_index,
                max_index,
                key="simulation_playback_index",
            )
            current_angle = float(data["angle"][playback_index])

            # Read the latest widget state before applying visibility to the 3D traces.
            # The checkboxes are rendered in the Display Options column below.
            show_upper_arm = st.session_state.get("show_upper_arm", True)
            show_forearm = st.session_state.get("show_forearm", True)

            model_figure = make_3d_arm_figure(current_angle, 0.30, 0.26)
            # The first two traces represent the upper-arm and forearm segments.
            if len(model_figure.data) >= 2:
                model_figure.data[0].visible = show_upper_arm
                model_figure.data[1].visible = show_forearm
            st.plotly_chart(
                style_plot(model_figure, 500, True),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                f"Time: {data['time'][playback_index]:.2f} s  |  "
                f"Elbow angle: {current_angle:.1f}°"
            )

    with playback_col:
        with st.container(border=True):
            st.subheader("Display Options")
            st.markdown(
                "<div class='small-note'>Model representation</div>",
                unsafe_allow_html=True,
            )
            show_upper_arm = st.checkbox(
                "Upper arm segment", value=True, key="show_upper_arm"
            )
            show_forearm = st.checkbox(
                "Forearm segment", value=True, key="show_forearm"
            )
            st.markdown("---")
            st.subheader("Muscle Activation")
            active_value = (
                saved_inputs.get("a_b", biceps_activation)
                if saved_inputs.get("target_muscle", target_muscle) == "Biceps Brachii"
                else saved_inputs.get("a_t", triceps_activation)
            )
            st.metric("Activation level", f"{active_value:.2f}")
            st.progress(float(np.clip(active_value, 0, 1)))
            st.markdown("---")
            st.subheader("Playback Information")
            st.metric("Time", f"{data['time'][playback_index]:.2f} s")
            st.metric("Joint Angle", f"{current_angle:.1f}°")
            st.metric("Angular Velocity", f"{data['angular_velocity'][playback_index]:.1f} °/s")
            st.caption(
                f"Subject: {saved_inputs.get('subject', subject)}"
            )

    # Secondary time-response panel
    with st.container(border=True):
        st.subheader("Simulation Response")
        response_fig = go.Figure()
        response_fig.add_trace(
            go.Scatter(
                x=data["time"],
                y=data["angle"],
                name="Joint angle",
                line=dict(color="#35e4d0", width=3),
            )
        )
        response_fig.add_trace(
            go.Scatter(
                x=data["time"],
                y=data["angular_velocity"],
                name="Angular velocity",
                yaxis="y2",
                line=dict(color="#ffad70", width=2),
            )
        )
        response_fig.add_vline(
            x=float(data["time"][playback_index]),
            line_dash="dash",
            line_color="#f7d774",
        )
        response_fig.update_layout(
            xaxis_title="Time (s)",
            yaxis=dict(title="Joint angle (°)"),
            yaxis2=dict(
                title="Angular velocity (°/s)",
                overlaying="y",
                side="right",
            ),
        )
        st.plotly_chart(
            style_plot(response_fig, 330),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    st.caption(
        "Model dinamika satu derajat kebebasan pada sendi siku. "
        "Hasil bersifat edukasional dan bukan prediksi klinis."
    )


# ============================================================
# VALIDATION AGAINST MATLAB REFERENCE DATA
# ============================================================
elif page == "Validation":
    section_title("Model Validation", "Compare the simulated wrist angle with the supplied MATLAB Step and Ramp response datasets.")
    vcol, rcol = st.columns([0.8, 1.5], gap="large")
    with vcol:
        with st.container(border=True):
            st.subheader("Reference Dataset")
            reference_choice = st.selectbox("Reference profile", ["Step Response Subject 1, FCR", "Ramp Response Subject 1, FCR"], key="fes_reference_choice")
            default_path = Path(__file__).parent / "data" / (reference_choice + ".csv")
            uploaded = st.file_uploader("Or upload another MATLAB CSV", type=["csv"], key="fes_reference_upload")
            ref_path = uploaded if uploaded is not None else default_path
            st.caption("Expected columns: Time, Stim, and Deg6 (wrist palmar-flexion angle in degrees).")
            st.write("Reference: **" + reference_choice + "**")
            compare_btn = st.button("Compare Simulation with Reference", type="primary", use_container_width=True, key="fes_compare_reference")
    with rcol:
        if "fes_simulation_data" not in st.session_state:
            st.info("Run an FES simulation first, then return here to compare it with the reference dataset.")
        else:
            if compare_btn or "fes_validation_result" not in st.session_state:
                try:
                    ref = load_reference_csv(ref_path, reference_choice)
                    st.session_state["fes_reference_data"] = ref
                    st.session_state["fes_validation_result"] = compare_with_reference(st.session_state["fes_simulation_data"], ref)
                except Exception as exc:
                    st.error(f"Unable to read reference CSV: {exc}")
            if "fes_validation_result" in st.session_state:
                result=st.session_state["fes_validation_result"]
                a,b,c=st.columns(3)
                a.metric("MAE",f"{result['mae']:.3f}°")
                b.metric("RMSE",f"{result['rmse']:.3f}°")
                c.metric("Max Error",f"{result['max_abs_error']:.3f}°")
                vf=go.Figure()
                vf.add_trace(go.Scatter(x=result['time'],y=result['reference_angle'],name="MATLAB reference",line=dict(color="#ffad70",width=2.5)))
                vf.add_trace(go.Scatter(x=result['time'],y=result['simulated_angle'],name="Python simulation",line=dict(color="#35e4d0",width=2.5)))
                vf.update_layout(xaxis_title="Time (s)",yaxis_title="Wrist palmar-flexion angle (°)")
                st.plotly_chart(style_plot(vf,390),use_container_width=True,config={"displayModeBar":False})
                errfig=go.Figure(go.Scatter(x=result['time'],y=result['error'],name="Simulation - reference",line=dict(color="#a78bfa",width=2)))
                errfig.add_hline(y=0,line_dash="dash",line_color="#9eb7cb")
                errfig.update_layout(xaxis_title="Time (s)",yaxis_title="Angle error (°)")
                st.plotly_chart(style_plot(errfig,240,False),use_container_width=True,config={"displayModeBar":False})
                st.caption("Metrics are computed after interpolating the Python output onto the reference timestamps. A small error is not guaranteed: the current Python model is reduced-order, while the MATLAB source uses coupled 7-DOF dynamics.")

# ============================================================
# 5. RESULTS & EVALUATION
# ============================================================
elif page == "Results":
    section_title(
        "Simulation Results",
        "Ringkasan hasil, respons input-output, dan evaluasi performa simulasi.",
    )

    if "simulation_data" not in st.session_state:
        st.info(
            "Belum ada hasil simulasi. Buka halaman **Simulation** dan tekan "
            "**Run Simulation** terlebih dahulu."
        )
    else:
        data = st.session_state["simulation_data"]
        inputs = st.session_state.get("simulation_inputs", {})
        metrics = evaluate_simulation(data)

        st.markdown(
            f"<div class='small-note'>"
            f"{inputs.get('subject', 'Subject 1')}  |  "
            f"{inputs.get('target_muscle', 'Biceps Brachii')}  |  "
            f"{inputs.get('stimulation_type', 'Step Response')}  |  "
            f"Duration: {inputs.get('duration', data['time'][-1]):.1f} s"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        k1, k2, k3 = st.columns(3, gap="medium")
        k1.metric("MAX JOINT ANGLE", f"{metrics['peak_angle']:.1f}°")
        k2.metric(
            "MAX MUSCLE ACTIVATION",
            f"{max(inputs.get('a_b', 0), inputs.get('a_t', 0)):.2f}",
        )
        k3.metric("SIMULATION DURATION", f"{data['time'][-1]:.2f} s")

        summary_tab, comparison_tab, evaluation_tab = st.tabs(
            ["Results Overview", "Scenario Comparison", "Model Evaluation"]
        )

        with summary_tab:
            left, right = st.columns([1.0, 1.5], gap="large")
            with left:
                with st.container(border=True):
                    st.subheader("Simulation Summary")
                    st.metric("Final Joint Angle", f"{metrics['final_angle']:.2f}°")
                    st.metric("Target Joint Angle", f"{metrics['target_angle']:.2f}°")
                    st.metric("Maximum Biceps Force", f"{np.max(data['biceps_force']):.1f} N")
                    st.metric("Maximum Triceps Force", f"{np.max(data['triceps_force']):.1f} N")
                    st.metric("Maximum Net Torque", f"{np.max(np.abs(data['net_torque'])):.2f} N·m")

            with right:
                with st.container(border=True):
                    st.subheader("Input–Output Response")
                    duration = float(data["time"][-1])
                    input_signal = np.where(
                        (data["time"] >= 0.5) & (data["time"] <= max(0.5, duration - 0.5)),
                        1.0,
                        0.0,
                    )
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=data["time"],
                            y=input_signal,
                            name="Input u(k)",
                            line=dict(color="#38bdf8", width=2.5, shape="hv"),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=data["time"],
                            y=data["angle"],
                            name="Output θ(k)",
                            yaxis="y2",
                            line=dict(color="#ffb347", width=3),
                        )
                    )
                    fig.update_layout(
                        xaxis_title="Time (s)",
                        yaxis=dict(title="Normalized input", range=[-0.05, 1.15]),
                        yaxis2=dict(
                            title="Joint angle (°)",
                            overlaying="y",
                            side="right",
                        ),
                    )
                    st.plotly_chart(
                        style_plot(fig, 360),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )

                with st.container(border=True):
                    st.subheader("Muscle Activation")
                    base_activation = float(inputs.get("a_b", 0.7))
                    activation_time, activation_values = activation_curve(
                        base_activation,
                        duration=float(data["time"][-1]),
                        n=len(data["time"]),
                    )
                    fig = go.Figure(
                        go.Scatter(
                            x=activation_time,
                            y=activation_values,
                            name="Biceps activation",
                            line=dict(color="#24d77a", width=3),
                            fill="tozeroy",
                            fillcolor="rgba(36,215,122,.08)",
                        )
                    )
                    fig.update_layout(
                        xaxis_title="Time (s)",
                        yaxis_title="Activation (a)",
                        yaxis=dict(range=[0, 1]),
                    )
                    st.plotly_chart(
                        style_plot(fig, 300, False),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )

        with comparison_tab:
            st.subheader("Activation Scenario Comparison")
            scenario_inputs = inputs or {
                "a_t": 0.1,
                "target": 110,
                "mass": 0.5,
                "duration": 5.0,
            }
            scenarios = compare_scenarios(
                scenario_inputs.get("a_t", 0.1),
                scenario_inputs.get("target", 110),
                scenario_inputs.get("mass", 0.5),
                scenario_inputs.get("duration", 5.0),
            )
            fig = go.Figure()
            for label, scenario in scenarios.items():
                fig.add_trace(
                    go.Scatter(
                        x=scenario["time"],
                        y=scenario["angle"],
                        name=label,
                        line=dict(width=3),
                    )
                )
            fig.update_layout(
                xaxis_title="Time (s)",
                yaxis_title="Elbow angle (°)",
            )
            st.plotly_chart(
                style_plot(fig, 440),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                "Perbandingan menggunakan tiga tingkat aktivasi agonis, "
                "sementara parameter lain dipertahankan."
            )

        with evaluation_tab:
            st.subheader("Model Evaluation")
            e1, e2, e3, e4 = st.columns(4, gap="medium")
            e1.metric(
                "Rise Time",
                f"{metrics['rise_time']:.2f} s"
                if np.isfinite(metrics["rise_time"])
                else "N/A",
            )
            e2.metric("Overshoot", f"{metrics['overshoot']:.2f}%")
            e3.metric(
                "Steady-State Error",
                f"{metrics['steady_state_error']:.2f}°",
            )
            e4.metric("Peak Angle", f"{metrics['peak_angle']:.2f}°")
            with st.container(border=True):
                st.markdown("**Evaluation Notes**")
                if np.isfinite(metrics["rise_time"]):
                    st.write(
                        f"- Respons mencapai 90% sudut target pada "
                        f"{metrics['rise_time']:.2f} detik."
                    )
                else:
                    st.write("- Respons belum mencapai 90% sudut target.")
                st.write(f"- Overshoot tercatat sebesar {metrics['overshoot']:.2f}%.")
                st.write(
                    f"- Selisih sudut akhir terhadap target adalah "
                    f"{metrics['steady_state_error']:.2f}°."
                )
                st.warning(
                    "Evaluasi ini mengikuti model matematis sederhana yang digunakan. "
                    "Validasi eksperimental dibutuhkan sebelum interpretasi fisiologis "
                    "atau klinis."
                )

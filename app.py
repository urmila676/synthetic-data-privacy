"""
app.py — Streamlit UI for the Synthetic Dataset Generator
==========================================================
Complete, fully-wired Streamlit application. Walks the user through four
sequential stages rendered in the main panel:

  01. UPLOAD      — sample presets OR CSV upload, data preview, column-type
                    correction editor
  02. REQUIREMENTS — model & hyperparameter configuration, Create Dataset button
  03. RESULTS      — quality/privacy results and downloads
  04. COMPARISON   — real-vs-synthetic distribution charts

State management
----------------
All persistent values live in st.session_state under keys defined in the `K`
namespace class.  Streamlit reruns this entire script on every widget
interaction; reading from session_state (rather than re-computing) keeps the
app fast and prevents stale-result bleed-through after a new file is loaded.

Directory layout expected
--------------------------
    project_root/
    ├── app.py              ← this file
    └── core/
        ├── __init__.py
        ├── synthesizer.py
        └── evaluator.py

Run:
    streamlit run app.py
"""

from __future__ import annotations

import copy
import hashlib
from core.privacy_checks import sensitive_fields, masked, prepare, group_risk, release_check, demo_data
import logging
import html
import traceback
import textwrap
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from auth import render_auth_gate, render_profile_bar
from core.metadata_detector import detect_metadata, infer_column

# ── Core modules ───────────────────────────────────────────────────────────────
from core.synthesizer import generate_synthetic_data, get_available_models
from core.evaluator import (
    evaluate_synthetic_data,
    compute_privacy_risk,
    score_summary_text,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ==============================================================================
# CONSTANTS
# ==============================================================================

MAX_UPLOAD_ROWS = 100_000
MAX_CHART_COLS  = 8
DEFAULT_EPOCHS  = 300
MIN_EPOCHS      = 100
MAX_EPOCHS      = 1_000
DEFAULT_BATCH   = 500

COLOR_REAL  = "#E8DCC6"   # blue   — real data
COLOR_SYNTH = "#B84D7C"   # orange — synthetic data
COLOR_GOOD  = "#2DC653"
COLOR_MID   = "#F4A261"
COLOR_BAD   = "#E63946"

SDTYPE_OPTIONS = ["categorical", "numerical", "datetime", "boolean", "id"]


# ── Session-state key namespace ────────────────────────────────────────────────
class K:
    """All st.session_state keys in one place — prevents magic-string bugs."""
    REAL_DF         = "real_df"
    METADATA_DICT   = "metadata_dict"
    OVERRIDES       = "type_overrides"
    SYNTHETIC_DF    = "synthetic_df"
    MODEL_INFO      = "model_info"
    EVAL_RESULTS    = "eval_results"
    PRIVACY_RESULTS = "privacy_results"
    GENERATION_DONE = "generation_done"
    LAST_FILE_NAME  = "last_file_name"


# ==============================================================================
# PAGE CONFIG — must be the very first Streamlit call
# ==============================================================================
st.set_page_config(
    page_title="Synthetic Data",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==============================================================================
# CUSTOM CSS
# ==============================================================================

def _inject_css() -> None:
    """
    Inject CSS to polish the Streamlit default theme.

    Design direction: clean data-lab aesthetic — dark sidebar, crisp white
    cards, monospace accents (IBM Plex Mono), display headings (Syne).
    Deliberately avoids purple-gradient AI clichés.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
        :root { --obsidian:#090a0d; --panel:#111318; --panel2:#171a21; --silver:#d7dbe2; --muted:#9299a5; --crimson:#e11d48; --crimson2:#fb315b; --line:rgba(215,219,226,.13); }
        html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family:'DM Sans',sans-serif; }
        .stApp { background:radial-gradient(ellipse at 78% 0%,rgba(225,29,72,.09),transparent 34%),var(--obsidian); color:var(--silver); }
        [data-testid="stHeader"] { background:rgba(9,10,13,.92); }
        [data-testid="stAppViewContainer"] > .main { background:transparent; }
        .block-container { max-width:1440px; padding:2rem clamp(1rem,3vw,3rem) 4rem; }
        h1,h2,h3,h4,h5,h6,p,label,li,span,div { text-wrap:pretty; }
        h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; color:var(--silver); letter-spacing:-.025em; }
        p, label, [data-testid="stMarkdownContainer"] { color:var(--silver); }
        .sdg-header { position:relative; padding:1.55rem 1.8rem 1.45rem; margin:0 0 2rem; border:1px solid var(--line); border-radius:20px; background:linear-gradient(115deg,rgba(23,26,33,.98),rgba(13,15,20,.94)); box-shadow:0 18px 55px rgba(0,0,0,.24); overflow:hidden; }
        .sdg-header:after { content:''; position:absolute; right:-65px; top:-115px; width:280px; height:280px; border:1px solid rgba(225,29,72,.28); border-radius:50%; box-shadow:0 0 0 28px rgba(225,29,72,.035),0 0 0 58px rgba(225,29,72,.025); pointer-events:none; }
        .sdg-title { position:relative; z-index:1; font-family:'Space Grotesk',sans-serif; font-size:clamp(2.2rem,5vw,3.35rem); line-height:1.05; font-weight:700; letter-spacing:-.055em; color:#f4f5f7; }
        .sdg-subtitle { position:relative; z-index:1; color:#aeb4bf; font-size:1.04rem; letter-spacing:.015em; margin-top:.65rem; }
        .sdg-badge { display:inline-block; background:rgba(225,29,72,.12); color:#ff6684; border:1px solid rgba(225,29,72,.42); border-radius:999px; padding:.3rem .72rem; margin-left:.7rem; font:600 .66rem 'IBM Plex Mono',monospace; letter-spacing:.1em; vertical-align:middle; }
        .sdg-section { font:700 1.35rem 'Space Grotesk',sans-serif; color:#f0f2f5; margin:2rem 0 .9rem; display:flex; align-items:center; gap:.65rem; }
        .sdg-section-num { background:var(--crimson); color:white; font:600 .72rem 'IBM Plex Mono',monospace; padding:.28rem .55rem; border-radius:6px; box-shadow:0 5px 18px rgba(225,29,72,.24); }
        .sdg-metric-row { display:flex; gap:1rem; margin:.9rem 0 1.3rem; flex-wrap:wrap; }
        .sdg-metric { flex:1; min-width:130px; background:linear-gradient(145deg,#171a21,#101217); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; box-shadow:0 10px 28px rgba(0,0,0,.15); }
        .sdg-metric-label { font:500 .68rem 'IBM Plex Mono',monospace; color:#9299a5; text-transform:uppercase; letter-spacing:.1em; }
        .sdg-metric-value { font:600 1.55rem 'Space Grotesk',sans-serif; color:#f1f3f6; margin-top:.3rem; }
        .sdg-score-hero { text-align:center; padding:1.7rem 1rem; border-radius:16px; border:1px solid var(--line); background:linear-gradient(145deg,#171a21,#101217); margin-bottom:1.4rem; box-shadow:0 14px 36px rgba(0,0,0,.2); }
        .sdg-score-label,.sdg-score-sublabel { font:500 .72rem 'IBM Plex Mono',monospace; text-transform:uppercase; letter-spacing:.1em; color:#aeb4bf; }
        .sdg-score-number { font:700 3.4rem 'Space Grotesk',sans-serif; line-height:1.1; color:#f5f6f8; }
        .sdg-score-verdict { color:#c0c5ce; font-size:.9rem; margin-top:.5rem; }
        .sdg-score-sublabel { margin-top:.65rem; opacity:.72; }
        .c-good { color:#86efac; border-color:#27864d; background:rgba(34,197,94,.08); }
        .c-mid { color:#fcd38d; border-color:#a87528; background:rgba(245,158,11,.08); }
        .c-bad { color:#fda4af; border-color:var(--crimson); background:rgba(225,29,72,.09); }
        .sdg-sample-btn button { background:#171a21 !important; border:1px solid rgba(215,219,226,.22) !important; color:#e3e6eb !important; border-radius:10px !important; font:500 .82rem 'IBM Plex Mono',monospace !important; transition:all .2s ease !important; }
        .sdg-sample-btn button:hover { border-color:var(--crimson) !important; background:rgba(225,29,72,.13) !important; color:#fff !important; transform:translateY(-1px); }
        section[data-testid="stSidebar"] { background:#0d0f14 !important; border-right:1px solid var(--line); }
        section[data-testid="stSidebar"] * { color:#d7dbe2; }
        section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] label { color:#f1f3f6 !important; font-family:'Space Grotesk',sans-serif !important; }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#aeb4bf; }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line) !important; }
        div[data-testid="stExpander"], [data-testid="stFileUploader"], [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; background:rgba(17,19,24,.72); }
        [data-testid="stFileUploader"] section { background:#14171d; border:1px dashed rgba(215,219,226,.28); border-radius:12px; }
        [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color:#b7bdc7 !important; }
        .stTextInput input, .stNumberInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#15181f !important; color:#edf0f4 !important; border-color:rgba(215,219,226,.2) !important; border-radius:9px !important; }
        [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] { background:#171a21 !important; }
        [role="option"] { color:#e4e7ec !important; }
        .stSlider [data-testid="stTickBar"] { background:rgba(215,219,226,.2); }
        .stSlider [role="slider"] { background:var(--crimson) !important; border-color:var(--crimson) !important; }
        .stButton > button, div[data-testid="stDownloadButton"] button, [data-testid="stFormSubmitButton"] button { border-radius:10px !important; font-weight:600 !important; transition:all .2s ease !important; }
        .stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"], [data-testid="stFormSubmitButton"] button { background:var(--crimson) !important; border:1px solid var(--crimson) !important; color:#fff !important; box-shadow:0 7px 20px rgba(225,29,72,.2); }
        .stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover, [data-testid="stFormSubmitButton"] button:hover { background:var(--crimson2) !important; border-color:var(--crimson2) !important; transform:translateY(-1px); }
        .stButton > button:not([kind="primary"]), div[data-testid="stDownloadButton"] button { background:#171a21 !important; color:#e1e4e9 !important; border:1px solid rgba(215,219,226,.24) !important; }
        .stButton > button:not([kind="primary"]):hover, div[data-testid="stDownloadButton"] button:hover { border-color:var(--crimson) !important; color:#fff !important; }
        [data-testid="stAlert"] { border-radius:12px; border:1px solid var(--line); background:#15181f; }
        [data-testid="stProgressBar"] > div > div { background:var(--crimson) !important; }
        hr { border-color:var(--line) !important; }
        .stDataFrame { border-radius:12px; overflow:hidden; }
        .streamlit-expanderHeader { font:600 .9rem 'Space Grotesk',sans-serif; }
        [data-testid="stCaptionContainer"] { color:#9299a5 !important; }
        @media (max-width:768px) { .block-container { padding:1rem .85rem 2.5rem; } .sdg-header { padding:1.25rem 1.1rem; border-radius:15px; } .sdg-title { font-size:2.15rem; } .sdg-badge { margin:.7rem 0 0; } .sdg-metric { min-width:calc(50% - .5rem); } .sdg-score-number { font-size:2.7rem; } }

        /* ── Exhibition-ready visual refinement (presentation only) ── */
        .block-container { max-width:1320px; padding-top:1.65rem; }
        .stApp { background:
            radial-gradient(ellipse at 88% 2%, rgba(225,29,72,.10), transparent 29%),
            radial-gradient(ellipse at 4% 42%, rgba(148,163,184,.045), transparent 26%),
            #090a0d; }
        .sdg-header { padding:2rem 2.1rem 1.8rem; border-radius:22px;
            background:linear-gradient(115deg,rgba(24,27,35,.98),rgba(13,15,20,.98) 72%,rgba(37,13,24,.94));
            border-color:rgba(215,219,226,.16); }
        .sdg-header:before { content:'DATA PRIVACY • GENERATIVE AI'; display:inline-flex;
            position:relative; z-index:2; margin-bottom:1rem; padding:.38rem .72rem;
            border:1px solid rgba(225,29,72,.35); border-radius:999px;
            color:#ff829b; background:rgba(225,29,72,.09);
            font:600 .66rem 'IBM Plex Mono',monospace; letter-spacing:.13em; }
        .sdg-title { font-size:clamp(2.45rem,5vw,3.65rem); letter-spacing:-.06em; }
        .sdg-subtitle { max-width:680px; line-height:1.65; font-size:1.02rem; }
        .sdg-workflow { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin:-.55rem 0 2rem; }
        .sdg-workflow-step { display:flex; align-items:center; gap:.8rem; padding:.85rem 1rem;
            border:1px solid var(--line); border-radius:13px; background:rgba(17,19,24,.72); }
        .sdg-workflow-index { display:grid; place-items:center; flex:0 0 30px; height:30px;
            border-radius:9px; background:rgba(225,29,72,.13); color:#ff7892;
            font:600 .72rem 'IBM Plex Mono',monospace; }
        .sdg-workflow-title { color:#eef0f4; font:600 .86rem 'Space Grotesk',sans-serif; }
        .sdg-workflow-note { color:#9299a5; font-size:.72rem; margin-top:.12rem; }
        .sdg-section { margin:2.1rem 0 .75rem; font-size:1.42rem; }
        .sdg-section-num { min-width:30px; text-align:center; padding:.32rem .48rem; }
        .sdg-metric { background:linear-gradient(145deg,#191c24,#111319); transition:border-color .2s ease,transform .2s ease; }
        .sdg-metric:hover { border-color:rgba(225,29,72,.38); transform:translateY(-2px); }
        .sdg-metric-label { letter-spacing:.13em; }
        .sdg-metric-value { font-size:1.65rem; }
        div[data-testid="stExpander"] { border:1px solid rgba(215,219,226,.14); background:rgba(17,19,24,.58); }
        div[data-testid="stExpander"] summary { font-weight:600; }
        [data-testid="stFileUploader"] { padding:.35rem; background:linear-gradient(145deg,rgba(22,25,32,.92),rgba(14,16,21,.92)); }
        [data-testid="stFileUploader"] section { padding:1.15rem; min-height:145px; justify-content:center; }
        [data-testid="stFileUploader"] button { border-radius:8px !important; }
        [data-testid="stDataFrame"] { overflow:hidden; border-radius:13px; }
        [data-testid="stDataFrame"] iframe { border-radius:12px; }
        .stSelectbox [data-baseweb="select"] > div { min-height:42px; }
        .stSlider [data-baseweb="slider"] { padding-top:.45rem; }
        section[data-testid="stSidebar"] { background:linear-gradient(180deg,#11141b 0%,#0b0d12 100%) !important; }
        section[data-testid="stSidebar"] > div { padding-top:1.3rem; }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong { color:#f4f5f7; }
        section[data-testid="stSidebar"] .stButton > button { min-height:46px; }
        .sdg-score-hero { min-height:205px; display:flex; flex-direction:column; justify-content:center; }
        .sdg-score-number { font-size:3.7rem; letter-spacing:-.055em; }
        div[data-testid="stDownloadButton"] button { min-height:48px; }
        [data-testid="stAlert"] { padding:.85rem 1rem; }
        button:focus-visible, input:focus-visible { outline:2px solid #fb315b !important; outline-offset:2px !important; }
        .sdg-step-nav { display:flex; flex-wrap:wrap; gap:.65rem; margin:0 0 1.6rem; padding:.8rem; border:1px solid var(--line); border-radius:15px; background:rgba(17,19,24,.78); }
        .sdg-step-nav a { display:inline-flex; align-items:center; justify-content:center; gap:.48rem; min-height:42px; padding:.58rem .95rem; border:1px solid rgba(215,219,226,.18); border-radius:10px; color:#e9ecf1 !important; background:#171a21; text-decoration:none !important; font:600 .82rem 'DM Sans',sans-serif; transition:all .18s ease; }
        .sdg-step-nav a:hover { border-color:var(--crimson); background:rgba(225,29,72,.14); color:#fff !important; transform:translateY(-1px); }
        .sdg-step-nav a span { color:#ff7892; font:600 .68rem 'IBM Plex Mono',monospace; }
        .sdg-anchor { display:block; position:relative; top:-12px; height:1px; }
        section[data-testid="stSidebar"] { display:none !important; }
        .sdg-step-caption { color:#9ca3af; font:500 .72rem 'IBM Plex Mono',monospace; letter-spacing:.12em; text-transform:uppercase; margin:0 0 .55rem; }
        div.stButton > button[kind="secondary"] { border:1px solid rgba(215,219,226,.2); background:#171a21; color:#edf0f4; border-radius:10px; min-height:44px; font-weight:600; }
        div.stButton > button[kind="secondary"]:hover { border-color:#e11d48; color:#fff; background:rgba(225,29,72,.12); }
        div.stButton > button[kind="primary"] { border:1px solid #e11d48; background:#e11d48; color:#fff; border-radius:10px; min-height:46px; font-weight:700; }
        .sdg-step-divider { border:0; border-top:1px solid rgba(215,219,226,.13); margin:1.4rem 0; }
        @media (max-width:760px) {
            .block-container { padding:1rem .8rem 2rem; }
            .sdg-workflow { grid-template-columns:1fr; gap:.55rem; }
            .sdg-header { padding:1.35rem 1.15rem; }
            .sdg-title { font-size:2.35rem; }
            .sdg-score-hero { min-height:170px; }
        }
        @media (prefers-reduced-motion:reduce) {
            *, *:before, *:after { scroll-behavior:auto !important; transition:none !important; animation:none !important; }
        }

        /* ── Cosmic Latte / Mocha Cream / Deep Burgundy exhibition palette ── */
        :root { --cosmic-latte:#B7A89A; --mocha-cream:#E8DCC6; --deep-burgundy:#720E37;
                --obsidian:#171315; --panel:#241d20; --panel2:#30262a; --silver:#E8DCC6;
                --muted:#B7A89A; --crimson:#720E37; --crimson2:#8b1b49;
                --line:rgba(232,220,198,.19); }
        .stApp { background:radial-gradient(ellipse at 88% 0%,rgba(114,14,55,.24),transparent 36%),#171315 !important; color:var(--mocha-cream); }
        [data-testid="stHeader"] { background:rgba(23,19,21,.96) !important; }
        h1,h2,h3,h4,h5,h6,p,label,li,span,div { color:inherit; }
        h1,h2,h3,h4,.sdg-section,.sdg-title { color:var(--mocha-cream) !important; }
        p,label,[data-testid="stMarkdownContainer"] { color:var(--mocha-cream); }
        .sdg-header,.sdg-metric,.sdg-score-hero { background:linear-gradient(145deg,#30262a,#211a1e) !important; border-color:var(--line) !important; }
        .sdg-header:before { color:var(--mocha-cream); background:rgba(114,14,55,.32); border-color:rgba(232,220,198,.28); }
        .sdg-subtitle,.sdg-metric-label,.sdg-score-label,.sdg-score-sublabel,.sdg-score-verdict { color:var(--cosmic-latte) !important; }
        .sdg-section-num,.sdg-workflow-index { background:var(--deep-burgundy) !important; color:var(--mocha-cream) !important; box-shadow:none; }
        .sdg-workflow-step,.sdg-step-nav { background:#241d20 !important; border-color:var(--line) !important; }
        .sdg-workflow-title,.sdg-step-nav a { color:var(--mocha-cream) !important; }
        .sdg-workflow-note,.sdg-step-caption,[data-testid="stCaptionContainer"] { color:var(--cosmic-latte) !important; }
        .sdg-step-nav a,.stButton > button:not([kind="primary"]),div[data-testid="stDownloadButton"] button { background:#30262a !important; color:var(--mocha-cream) !important; border-color:rgba(232,220,198,.25) !important; }
        .sdg-step-nav a:hover,.stButton > button:not([kind="primary"]):hover,div[data-testid="stDownloadButton"] button:hover { border-color:var(--cosmic-latte) !important; background:#3a2a31 !important; color:#fff !important; }
        .stButton > button[kind="primary"],.stButton > button[data-testid="baseButton-primary"],[data-testid="stFormSubmitButton"] button { background:var(--deep-burgundy) !important; border-color:var(--deep-burgundy) !important; color:var(--mocha-cream) !important; box-shadow:0 7px 20px rgba(114,14,55,.28) !important; }
        .stButton > button[kind="primary"]:hover,.stButton > button[data-testid="baseButton-primary"]:hover,[data-testid="stFormSubmitButton"] button:hover { background:#8b1b49 !important; border-color:#8b1b49 !important; }
        .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"] > div,[data-baseweb="input"] > div { background:#30262a !important; color:var(--mocha-cream) !important; border-color:rgba(232,220,198,.25) !important; }
        [data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"] { background:#30262a !important; }
        [role="option"] { color:var(--mocha-cream) !important; }
        [data-testid="stFileUploader"],div[data-testid="stExpander"],[data-testid="stDataFrame"],[data-testid="stTable"] { background:#241d20 !important; border-color:var(--line) !important; }
        [data-testid="stFileUploader"] section { background:#30262a !important; border-color:rgba(232,220,198,.34) !important; }
        [data-testid="stFileUploader"] small,[data-testid="stFileUploader"] span { color:var(--cosmic-latte) !important; }
        .stSlider [role="slider"],[data-testid="stProgressBar"] > div > div { background:var(--deep-burgundy) !important; border-color:var(--deep-burgundy) !important; }
        button:focus-visible,input:focus-visible { outline:2px solid var(--cosmic-latte) !important; outline-offset:2px !important; }
        hr { border-color:var(--line) !important; }
        /* Dropdown portals: keep options readable outside the selectbox container. */
        [data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"] { background-color:#30262a !important; color:#f5ead7 !important; }
        [role="listbox"] [role="option"], [data-baseweb="menu"] li, [data-baseweb="popover"] [role="option"] { background-color:#30262a !important; color:#f5ead7 !important; }
        [role="option"] *, [data-baseweb="menu"] li * { color:inherit !important; }
        [role="listbox"] [role="option"]:hover, [role="listbox"] [role="option"][aria-selected="true"], [role="listbox"] [role="option"]:focus, [data-baseweb="menu"] li:hover, [data-baseweb="menu"] li[aria-selected="true"] { background-color:#790e3c !important; color:#fff5e5 !important; }
        [data-baseweb="select"] svg { color:#e8dcc6 !important; fill:#e8dcc6 !important; }
        
        /* Global accessible widget foregrounds, including nested BaseWeb controls. */
        [data-baseweb="select"] [data-baseweb="input"], [data-baseweb="select"] input, [data-baseweb="select"] [role="combobox"], [data-baseweb="select"] div, [data-baseweb="select"] span { color:#f5ead7 !important; }
        [data-baseweb="select"] input::placeholder, input::placeholder, textarea::placeholder { color:#d0bfae !important; opacity:1 !important; -webkit-text-fill-color:#d0bfae !important; }
        [data-testid="stNumberInput"] [data-testid="InputInstructions"], [data-testid="stTextInput"] [data-testid="InputInstructions"], [data-testid="InputInstructions"] * { color:#f5ead7 !important; opacity:1 !important; }
        [data-testid="stNumberInput"] button, [data-testid="stNumberInput"] button:hover { background:#48343d !important; color:#f5ead7 !important; border-color:#80636d !important; }
        [data-testid="stNumberInput"] button svg { color:#f5ead7 !important; fill:currentColor !important; }
        [data-baseweb="tag"] { background:#790e3c !important; color:#fff5e5 !important; }
        [data-baseweb="radio"] input:checked + div, [data-baseweb="checkbox"] input:checked + div { background-color:#790e3c !important; border-color:#b66b8c !important; }
        [data-testid="stTooltipIcon"] svg { color:#e8dcc6 !important; }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, [data-testid="stWidgetLabel"] p {color:#e8dcc6 !important;} [data-testid="stMetricValue"] {color:#f5ead7 !important;} [data-testid="stMetricLabel"] p {color:#e8dcc6 !important;}
</style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# SAMPLE DATASETS
# ==============================================================================

def _get_sample_datasets() -> dict[str, pd.DataFrame]:
    """
    Return three hardcoded sample DataFrames for demo use.

    All values are realistic but entirely fictional — no real individuals.
    Each dataset is 20 rows so demo training is fast even on CTGAN.
    """

    # ── 1. Titanic-style passenger data ───────────────────────────────────────
    titanic_df = pd.DataFrame({
        "survived":   [1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                       0, 1, 0, 1, 0, 1, 0, 0, 1, 1],
        "pclass":     [1, 3, 2, 3, 1, 2, 3, 1, 2, 3,
                       3, 1, 2, 1, 3, 2, 3, 2, 1, 2],
        "sex":        ["female","male","female","male","female",
                       "male","female","male","female","male",
                       "male","female","male","female","male",
                       "female","male","male","female","male"],
        "age":        [29.0, 35.0, 26.0, 45.0, 58.0, 22.0, 31.0, 41.0,
                       19.0, 55.0, 38.0, 24.0, 47.0, 33.0, 27.0, 62.0,
                       20.0, 43.0, 36.0, 28.0],
        "fare":       [211.34, 7.92, 26.00, 8.05, 263.00, 13.00, 7.75,
                       120.00, 11.50, 16.10, 8.05, 151.55, 21.00, 211.34,
                       7.92, 57.00, 7.54, 23.45, 263.00, 30.50],
    })

    # ── 2. Energy / IoT sensor data ───────────────────────────────────────────
    energy_df = pd.DataFrame({
        "timestamp":    [f"2024-03-15 {h:02d}:00:00" for h in range(20)],
        "temperature":  [21.4, 21.1, 20.8, 20.5, 20.2, 20.0, 20.3, 21.7,
                         23.1, 24.5, 25.8, 26.4, 26.9, 27.1, 26.8, 26.0,
                         25.2, 24.1, 23.3, 22.5],
        "voltage":      [229.8, 230.1, 229.6, 230.4, 230.0, 229.9, 230.2,
                         229.7, 230.5, 230.1, 229.8, 230.3, 230.0, 229.6,
                         230.2, 229.9, 230.1, 229.7, 230.4, 230.0],
        "current":      [4.12, 3.98, 3.87, 3.75, 3.68, 3.62, 4.01, 5.23,
                         6.84, 7.92, 8.45, 8.61, 8.73, 8.80, 8.55, 8.12,
                         7.63, 6.94, 6.12, 5.44],
        "power_kw":     [0.947, 0.916, 0.890, 0.863, 0.847, 0.833, 0.922,
                         1.203, 1.573, 1.822, 1.944, 1.981, 2.008, 2.024,
                         1.967, 1.868, 1.755, 1.597, 1.408, 1.251],
    })

    # ── 3. HR / employee data ─────────────────────────────────────────────────
    hr_df = pd.DataFrame({
        "department":       ["Engineering","Sales","HR","Engineering","Finance",
                             "Sales","Engineering","Marketing","HR","Finance",
                             "Engineering","Sales","Marketing","HR","Finance",
                             "Engineering","Sales","Engineering","Marketing","HR"],
        "salary":           [92000, 58000, 51000, 105000, 74000, 62000, 88000,
                             67000, 49000, 80000, 115000, 55000, 71000, 47000,
                             83000, 97000, 60000, 109000, 65000, 53000],
        "years_experience": [6, 3, 4, 9, 5, 2, 7, 4, 3, 6,
                             11, 2, 5, 4, 7, 8, 3, 10, 4, 2],
        "performance_score":[4.1, 3.5, 3.8, 4.6, 4.0, 3.2, 4.3, 3.7, 3.5, 4.1,
                             4.8, 3.0, 3.9, 3.6, 4.2, 4.5, 3.3, 4.7, 3.8, 3.4],
        "attrition":        ["No","Yes","No","No","No","Yes","No","No","Yes","No",
                             "No","Yes","No","No","No","No","Yes","No","No","Yes"],
    })

    return {
        "🚢  Titanic (passenger data)":         titanic_df,
        "⚡  Energy Consumption (sensor data)":  energy_df,
        "👥  HR Dataset (employee data)":        hr_df,
    }


def _load_sample_into_state(label: str, df: pd.DataFrame) -> None:
    """
    Pre-fill session_state as if the user had uploaded a CSV file.

    Clears all downstream state so the UI behaves identically to a fresh
    file upload.  Sets K.LAST_FILE_NAME to a virtual filename so that
    new-upload detection continues to work correctly if the user later uploads
    a real CSV.

    Parameters
    ----------
    label : str  — the sample button label, used to derive a virtual filename
    df    : pd.DataFrame — the sample data to load
    """
    # Derive a safe virtual filename from the human-readable label
    safe = (
        label.split("(")[0]
        .strip()
        .lstrip("🚢⚡👥 ")
        .replace(" ", "_")
        .lower()
    )
    virtual_name = f"sample_{safe}.csv"

    # Clear ALL downstream state — sample swap must be as clean as a new upload
    for key in [K.REAL_DF, K.METADATA_DICT, K.OVERRIDES,
                K.SYNTHETIC_DF, K.MODEL_INFO, K.EVAL_RESULTS,
                K.PRIVACY_RESULTS, K.GENERATION_DONE]:
        st.session_state.pop(key, None)

    st.session_state[K.LAST_FILE_NAME] = virtual_name
    st.session_state.pop("upload_hash",None)
    st.session_state["upload_version"] = st.session_state.get("upload_version",0)+1
    st.session_state[K.REAL_DF]        = df.copy()

    # Run metadata detection immediately (same flow as the real-upload path)
    meta = detect_metadata(df)
    st.session_state[K.METADATA_DICT] = meta.to_dict()
    st.session_state[K.OVERRIDES]     = {}


# ==============================================================================
# SECTION 1 — HEADER
# ==============================================================================

def render_header() -> None:
    """Render the product identity header."""
    st.markdown(
        """
        <div class="sdg-header">
            <div class="sdg-title">Synthetic Data</div>
            <div style="font-size:1.3rem;color:#e8dcc6;margin:10px 0">Preserve the patterns. Protect the people.</div><div class="sdg-subtitle">Generative AI for Synthetic Data Privacy · Create useful datasets while reducing exposure of sensitive records.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _set_active_step(step: str) -> None:
    """Switch the visible workflow page without changing model state."""
    st.session_state["active_workflow_step"] = step


def render_step_navigation() -> None:
    """Render clickable workflow buttons; later steps unlock as work completes."""
    has_data = K.REAL_DF in st.session_state
    generated = bool(st.session_state.get(K.GENERATION_DONE))
    current = st.session_state.get("active_workflow_step", "upload")
    labels = [
        ("upload", "01  Upload Data", True),
        ("requirements", "02  Customize Data", has_data),
        ("results", "03  Privacy & Results", generated),
        ("comparison", "04  Compare & Download", generated),
    ]
    st.markdown('<div class="sdg-step-caption">YOUR PROGRESS</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for col, (step, label, enabled) in zip(cols, labels):
        with col:
            if st.button(
                label,
                key=f"workflow_nav_{step}",
                use_container_width=True,
                type="primary" if current == step else "secondary",
                disabled=not enabled,
            ):
                _set_active_step(step)
                st.rerun()


# ==============================================================================
# SECTION 2 — UPLOAD + SAMPLE DATASETS + PREVIEW + COLUMN-TYPE EDITOR
# ==============================================================================

def render_upload_section() -> None:
    """
    Handle the full dataset ingestion workflow:

      a) "Try a sample" expander with three one-click presets
      b) File uploader (CSV only)
      c) New-file detection → clears downstream state
      d) CSV parsing + row cap
      e) SDV metadata detection (cached per file/sample)
      f) Summary metric cards (rows, columns, missing values, detected types)
      g) Data preview — first 5 rows
      h) Column-type correction selectboxes (optional, 3-column grid)
    """
    st.markdown('<div id="upload-data" class="sdg-anchor"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sdg-section"><span class="sdg-section-num">01</span>'
        'Upload Dataset</div>',
        unsafe_allow_html=True,
    )
    st.caption("Start with a CSV file or load a built-in sample to explore the workflow. Your original file remains unchanged.")

    # ── 2a. Sample datasets ───────────────────────────────────────────────────
    with st.expander("✨ Try a sample dataset — no upload needed", expanded=False):
        st.caption(
            "Click a button to pre-load a realistic dataset and explore the "
            "full generation pipeline without needing your own CSV file."
        )
        samples    = {**_get_sample_datasets(), **demo_data()}
        btn_cols   = [st.container() for _ in samples]

        for col, (label, sample_df) in zip(btn_cols, samples.items()):
            safe_key = (
                label.replace(" ", "_")
                     .replace("(", "").replace(")", "")
                     .replace(".", "")
            )
            with col:
                st.markdown('<div class="sdg-sample-btn">', unsafe_allow_html=True)
                if st.button(label, key=f"sample_{safe_key}", use_container_width=True):
                    _load_sample_into_state(label, sample_df)
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

        current = st.session_state.get(K.LAST_FILE_NAME, "")
        if current.startswith("sample_"):
            nice = (
                current.replace("sample_", "")
                       .replace("_", " ")
                       .replace(".csv", "")
                       .title()
            )
            st.success(f"✅ Sample loaded: **{nice}**")

    # ── 2b. File uploader ─────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Or upload your own CSV file",
        type=["csv"],
        key="upload_widget_"+str(st.session_state.get("upload_version",0)),
        help=f"Maximum {MAX_UPLOAD_ROWS:,} rows. Larger files will be trimmed.",
    )

    # ── 2c. New-file detection ────────────────────────────────────────────────
    if uploaded_file is not None:
        is_new_file = (
            hashlib.sha256(uploaded_file.getvalue()).hexdigest() != st.session_state.get("upload_hash")
        )
        if is_new_file:
            for key in [K.REAL_DF, K.METADATA_DICT, K.OVERRIDES,
                        K.SYNTHETIC_DF, K.MODEL_INFO, K.EVAL_RESULTS,
                        K.PRIVACY_RESULTS, K.GENERATION_DONE]:
                st.session_state.pop(key, None)
            st.session_state[K.LAST_FILE_NAME] = uploaded_file.name
            st.session_state["upload_hash"] = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

        # ── 2d. Parse CSV ──────────────────────────────────────────────────────
        if K.REAL_DF not in st.session_state:
            df = _parse_csv(uploaded_file)
            if df is None:
                return
            st.session_state[K.REAL_DF] = df
            # Run metadata detection immediately after parse
            meta = detect_metadata(df)
            st.session_state[K.METADATA_DICT] = meta.to_dict()
            st.session_state[K.OVERRIDES]     = {}

    # Show a prompt if neither a file nor a sample has been loaded
    if K.REAL_DF not in st.session_state:
        st.info(
            "👆 Click a sample button above, or upload a CSV file to get started."
        )
        return

    real_df:       pd.DataFrame = st.session_state[K.REAL_DF]
    metadata_dict: dict         = st.session_state[K.METADATA_DICT]
    overrides:     dict         = st.session_state[K.OVERRIDES]

    # ── 2f. Summary metrics ───────────────────────────────────────────────────
    detected_cols = metadata_dict.get("columns", {})
    type_counts: dict[str, int] = {}
    for info in detected_cols.values():
        t = info.get("sdtype", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    type_summary = "  ·  ".join(
        f"{n} {t}" for t, n in sorted(type_counts.items())
    )

    st.markdown(
        f"""
        <div class="sdg-metric-row">
            <div class="sdg-metric">
                <div class="sdg-metric-label">Rows</div>
                <div class="sdg-metric-value">{len(real_df):,}</div>
            </div>
            <div class="sdg-metric">
                <div class="sdg-metric-label">Columns</div>
                <div class="sdg-metric-value">{real_df.shape[1]:,}</div>
            </div>
            <div class="sdg-metric">
                <div class="sdg-metric-label">Missing values</div>
                <div class="sdg-metric-value">{real_df.isna().sum().sum():,}</div>
            </div>
            <div class="sdg-metric">
                <div class="sdg-metric-label">Detected types</div>
                <div class="sdg-metric-value" style="font-size:0.85rem;margin-top:0.4rem">
                    {type_summary or "—"}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 2g. Data preview ──────────────────────────────────────────────────────
    with st.expander("🔍 Data preview — first 5 rows", expanded=True):
        st.dataframe(masked(real_df.head(5), sensitive_fields(real_df)), use_container_width=True)

    fields = sensitive_fields(real_df)
    if fields: st.warning("Possible identifying information: " + ", ".join(fields))
    st.caption("Use only authorized data. Files are processed in the server session; clearing it is not secure erasure.")
    # ── 2h. Column-type correction ────────────────────────────────────────────
    st.markdown("**Understand your data**")
    observations = pd.DataFrame([
        {"Column": c, "Information type": {"numerical":"Numbers","categorical":"Categories","datetime":"Dates","boolean":"Yes / No","id":"Identifier"}.get(overrides.get(c, info["sdtype"]),info["sdtype"]),
         "Column observations": infer_column(real_df[c], c)[1]}
        for c, info in detected_cols.items()
    ])
    if not observations["Column observations"].str.strip().any():
        observations = observations.drop(columns="Column observations")
    else:
        observations["Column observations"] = observations["Column observations"].replace('', 'No additional observations')
    st.dataframe(observations, hide_index=True, use_container_width=True)
    with st.expander("⚙️ Advanced: adjust column types (optional)", expanded=False):
        st.caption(
            "Types are inferred automatically. You can continue without editing. "
            "Change a column type only if it looks incorrect."
        )
        cols_list = list(detected_cols.keys())
        grid      = st.columns(3)

        for idx, col_name in enumerate(cols_list):
            detected_type = detected_cols[col_name].get("sdtype", "categorical")
            current_type  = overrides.get(col_name, detected_type)

            # Guard: if detected_type isn't in our options list, fall back safely
            if current_type not in SDTYPE_OPTIONS:
                current_type = "categorical"

            chosen = grid[idx % 3].selectbox(
                label=col_name,
                options=SDTYPE_OPTIONS,
                index=SDTYPE_OPTIONS.index(current_type),
                key=f"type_override_{st.session_state.get(K.LAST_FILE_NAME)}_{col_name}",
                help=(
                    "categorical → discrete labels (gender, country…)\n"
                    "numerical   → continuous / integer numbers\n"
                    "datetime    → date or timestamp strings\n"
                    "boolean     → True / False\n"
                    "id          → unique identifier (excluded from synthesis)"
                ),
            )

            # Only store the override when it diverges from the detected default
            if chosen != detected_type:
                st.session_state[K.OVERRIDES][col_name] = chosen
            elif col_name in st.session_state[K.OVERRIDES]:
                del st.session_state[K.OVERRIDES][col_name]

    st.markdown('<hr class="sdg-step-divider">', unsafe_allow_html=True)
    next_col, _ = st.columns([1, 2])
    with next_col:
        if st.button("Continue to Customize Data  →", key="upload_to_requirements", type="primary", use_container_width=True):
            _set_active_step("requirements")
            st.rerun()


# ==============================================================================
# SECTION 3 — REQUIREMENTS
# ==============================================================================

def render_requirements_section(real_df):
    st.header("02 · Customize your data")
    if real_df is None:
        st.info("Upload a file first."); return {"run_clicked":False}
    n=len(real_df); limit=max(100000,min(n*10,1000000)); fields=sensitive_fields(real_df)
    token=st.session_state.get("upload_hash", "")+st.session_state.get(K.LAST_FILE_NAME, "")+str(st.session_state.get("upload_version",0))
    key="count_"+token
    st.subheader("1. How much data do you need?")
    st.caption(f"Your file has {n:,} records. Choose a quantity or type your own.")
    def choose(v): st.session_state[key]=str(v)
    for col,v in zip(st.columns(5),[100,1000,10000,50000,100000]):
        col.button(f"{v:,}",key=f"preset_{v}",on_click=choose,args=(v,))
    raw=st.text_input("Number of new records",value=str(max(100,n)),key=key,help=f"Enter a whole number up to {limit:,} and press Enter.")
    try: count=int(raw); valid=1<=count<=limit
    except ValueError: count=0; valid=False
    a,b=st.columns(2); a.metric("Original records",f"{n:,}"); b.metric("Requested records",f"{count:,}" if valid else "—")
    if not valid: st.error(f"Enter a whole number from 1 to {limit:,}.")
    if n<100: st.warning(f"Your file has only {n:,} records. A larger original file may help us create more accurate data.")
    elif count>n*10: st.warning("You requested many more records than your original file contains. Extra records do not provide new real-world information.")
    if count>=50000: st.info("This request may take longer and need more memory.")
    st.subheader("2. Why do you need this data?")
    purposes={"Research and analysis":"Study trends and relationships.","Software testing":"Test applications with synthetic records.","Sharing with others":"Review privacy before distributing data.","Learning and education":"Practice analysis with synthetic data."}
    purpose=st.radio("Choose your purpose",list(purposes),format_func=lambda x:f"{x} — {purposes[x]}",key="purpose_"+token)
    st.caption(purposes[purpose]+" Privacy checks are performed for every purpose.")
    st.subheader("3. Protect personal information")
    with st.container(border=True):
        if fields:
            st.markdown("**We recommend leaving these identifying fields out.**")
            excluded=list(fields)
            for c in fields: st.write(f"✓ {c} — will be left out")
            st.caption("Detected personal details are automatically removed before generation.")
        else:
            st.info("No obvious personal details were found. Please check your columns too."); excluded=[]
        with st.expander("Remove other columns (optional)"):
            excluded+=st.multiselect("Other information you do not need",[c for c in real_df if c not in fields],key="extra_"+token)
        if set(fields)-set(excluded): st.warning("Some personal details may still be included.")
    ages=[c for c in real_df if c.lower()=="age" and c not in excluded]
    groups=[]
    if ages:
        with st.container(border=True):
            st.markdown("**Hide exact ages (optional)**")
            st.write("Use age ranges instead of exact ages to make personal details less specific.")
            left, right = st.columns(2)
            left.metric("Exact age (example)", "23 years")
            right.metric("Age range (example)", "20–29 years")
            st.caption("Leave unchecked if you need exact ages for analysis.")
            groups=[c for c in ages if st.checkbox(f"Hide exact ages in {c}",key=f"group_{token}_{c}")]
    with st.expander("Explore hidden privacy risks (optional)"):
        st.write("Even without a name, a combination of details can distinguish someone from others in a file.")
        choices=[c for c in real_df if c not in fields and c not in excluded and real_df[c].notna().any()]
        selected=st.multiselect("Choose details to check together",choices,key="risk_"+token)
        if selected:
            prepared=prepare(real_df,excluded,groups)
            selected=[c for c in selected if c in prepared]
            risk=group_risk(prepared,selected) if selected else {'unique':0,'small':0,'total':len(prepared)}
            st.metric("Records with a unique combination",f"{risk['unique']:,} / {risk['total']:,}")
            st.progress(risk['unique']/risk['total'])
            st.caption(f"{risk['small']:,} records belong to groups of fewer than five. This measures uniqueness in this file, not the chance of identifying someone.")
    st.subheader("4. Create your dataset")
    st.caption("We automatically choose a generation method, check quality and privacy, and try alternatives if needed.")
    a,b=st.columns(2)
    if a.button("← Back to upload"): _set_active_step("upload"); st.rerun()
    run=b.button("Generate my dataset →",type="primary",disabled=not valid or len(excluded)>=len(real_df.columns),use_container_width=True)
    model="GaussianCopula" if n<1000 or purpose=="Software testing" else ("TVAE" if real_df.shape[1]>20 else "CTGAN")
    return dict(model_name=model,epochs=100 if n<5000 else 200,batch_size=DEFAULT_BATCH,num_rows=count,run_clicked=run,excluded=excluded,groups=groups,purpose=purpose)


# ==============================================================================
# GENERATION + EVALUATION PIPELINE
# ==============================================================================

def run_generation(config):
    original=st.session_state[K.REAL_DF]
    config=dict(config)
    config['excluded']=list(dict.fromkeys([*config['excluded'], *sensitive_fields(original)]))
    real=prepare(original,config['excluded'],config['groups'])
    if len(real)<2 or not len(real.columns): st.error("Keep at least two records and one usable column."); return
    try:
        meta=detect_metadata(real).to_dict()
        meta=_apply_overrides(meta,{c:t for c,t in st.session_state.get(K.OVERRIDES,{}).items() if c in real and c not in config['groups']})
        models=list(dict.fromkeys([config['model_name'],'GaussianCopula','CTGAN','TVAE']))
        best=None; attempts=[]
        r=real.sample(min(len(real),2000),random_state=42)
        status=st.empty()
        for i,model in enumerate(models):
            try:
                status.info(f"Generating synthetic records. Please keep this page open.")
                syn,info=generate_synthetic_data(real,model_name=model,num_rows=config['num_rows'],epochs=config['epochs'],batch_size=config['batch_size'],metadata_overrides=meta)
                status.info("Checking data quality and potential privacy concerns…")
                t=syn.sample(min(len(syn),2000),random_state=42)
                q=evaluate_synthetic_data(r,t,meta); priv=compute_privacy_risk(r,t,meta)
                checks=release_check(real,syn,original,sensitive_fields(original),meta)
                score=q.get('overall_score') if not q.get('error') else None
                score=float(score) if score is not None and np.isfinite(score) else -1
                exact=checks['exact']/checks['total']; near=checks['near']/checks['checked']; overlap=sum(checks['overlap'].values())
                risk=priv.get('privacy_risk'); risk=float(risk) if risk is not None and np.isfinite(risk) else 1.0
                # Heuristic review thresholds, not privacy guarantees. Prioritize no identifier overlap.
                concern=max(exact,near,risk); acceptable=overlap==0 and concern<=.20 and not priv.get('error') and score>=0
                rank=(score>=0,acceptable,overlap==0,score>=.8,score-.5*concern,-concern)
                attempts.append(dict(model=model,quality=score if score>=0 else None,exact=exact,near=near,reproduction=risk,identifier_overlap=overlap))
                if best is None or rank>best[0]: best=(rank,syn,info,q,priv,checks,len(t))
                if acceptable and score>=.8: break
            except Exception:
                logger.exception("Candidate failed: %s",model); attempts.append(dict(model=model,error="Generation or evaluation failed"))
        if best is None: st.error("Could not create and evaluate data. Try a larger or simpler file."); return
        _,syn,info,q,priv,checks,nt=best
        st.session_state.update({K.SYNTHETIC_DF:syn,K.MODEL_INFO:info,K.EVAL_RESULTS:q,K.PRIVACY_RESULTS:priv,K.GENERATION_DONE:True,"active_workflow_step":"results","checks":checks,"comparison_real":real,"run_config":config,"sizes":(len(r),nt),"attempts":attempts})
    except Exception:
        logger.exception("Generation failed"); st.error("Could not finish. Review your file or request fewer records."); return
    st.rerun()


# ==============================================================================
# SECTION 4 — RESULTS
# ==============================================================================

def render_results_section():
    if not st.session_state.get(K.GENERATION_DONE): return
    syn=st.session_state[K.SYNTHETIC_DF]; original=st.session_state[K.REAL_DF]
    q=st.session_state[K.EVAL_RESULTS]; priv=st.session_state[K.PRIVACY_RESULTS]; ch=st.session_state['checks']; cfg=st.session_state['run_config']; sizes=st.session_state['sizes']
    score=q.get('overall_score') if not q.get('error') else None
    if score is not None and not np.isfinite(score): score=None
    risk=priv.get('privacy_risk') if not priv.get('error') else None
    if risk is not None and not np.isfinite(risk): risk=None
    exact=ch['exact']/ch['total']; near=ch['near']/ch['checked']; overlap=sum(ch['overlap'].values())
    review=bool(ch['exact'] or ch['near'] or overlap or risk is None or risk>.2 or set(sensitive_fields(original))-set(ch['excluded']))
    st.header("03 · Your results and privacy assessment")
    a,b=st.columns(2); a.metric("Original records",f"{len(original):,}"); b.metric("Synthetic records",f"{len(syn):,}")
    a,b=st.columns(2)
    with a.container(border=True):
        st.metric("Data quality",f"{score:.1%}" if score is not None else "Unavailable")
        if score is not None: st.progress(float(np.clip(score,0,1)))
        st.caption("How well the synthetic data keeps the patterns in your original data after privacy changes.")
        if score is None:
            st.write("Quality could not be measured for this dataset.")
        elif score >= .9: st.write("Excellent statistical similarity.")
        elif score >= .8: st.write("Good statistical similarity.")
        elif score >= .7: st.write("Moderate statistical similarity. Many patterns are preserved, but some differences remain.")
        elif score >= .5: st.write("Limited statistical similarity. Review the comparison before using this data.")
        else: st.write("Significant differences remain. Review the comparison before using this data.")
        if score is not None and score < .8: st.caption("A larger original dataset may help improve accuracy.")
    with b.container(border=True):
        st.metric("Original record similarity",f"{risk:.1%}" if risk is not None else "Unavailable")
        if risk is not None: st.progress(float(np.clip(risk,0,1)))
        st.caption("How many checked records resemble original records under this test. Lower is better. This is not a guarantee of privacy.")
    st.subheader("Privacy before and after")
    a,b=st.columns(2)
    with a.container(border=True):
        st.markdown("**Before · original data**"); st.write("Personal details detected: "+(", ".join(sensitive_fields(original)) or "None detected"))
    with b.container(border=True):
        st.markdown("**After · synthetic data**"); st.write("Personal details removed: "+(", ".join(ch['excluded']) or "None")); st.caption("Exact ages hidden in: "+(", ".join(cfg['groups']) or "None"))
    st.subheader("Is your data ready to share?")
    for label,value,denom,desc in [("Exact record matches",ch['exact'],ch['total'],"Synthetic records that match an original record in every included column."),("Very similar records",ch['near'],ch['checked'],"Records that look very similar to original records, including exact matches.")]:
        with st.container(border=True):
            st.metric(label,f"{value:,} / {denom:,}"); st.progress(value/denom); st.caption(f"{value/denom:.1%} · {desc}")
    with st.container(border=True):
        st.markdown("**Personal information check**")
        if overlap:
            for field, amount in ch['overlap'].items():
                if amount: st.write(f"{field}: {amount:,} values also appear in your original file")
        elif ch['overlap']: st.write("No repeated personal values found in the checked columns.")
        else: st.write("No detected personal details remained for this check.")
        st.caption("The automatic check may miss some personal details.")
    tips=[]
    if ch['exact'] or ch['near']: tips.append("Some synthetic records match or look very similar to your original data.")
    if overlap: tips.append("Some original personal details appear again. Do not share this file until you have reviewed them.")
    if set(sensitive_fields(original))-set(ch['excluded']): tips.append("Consider leaving out personal details that you do not need.")
    if risk is None: tips.append("One privacy check could not be completed.")
    elif risk > .2: tips.append("Many checked records resemble original data. Review the results before sharing.")
    if review and len(original)<100: tips.append("Try a larger original dataset if available.")
    if review and any(c.lower()=="age" and c not in cfg['groups'] and c not in cfg['excluded'] for c in original): tips.append("If exact ages are not needed, try using age ranges.")
    advice=" ".join(tips+["Review your results before sharing."]) if review else "These checks found no concerns. Review your data before sharing; privacy is not guaranteed."
    with st.container(border=True):
        st.markdown("**Review your data before sharing**" if review else "**Your privacy checks are complete**")
        if review:
            for tip in tips: st.write("• " + tip)
            st.caption("Make any needed changes, then generate and check your data again.")
        else: st.write(advice)
    if st.button("Improve privacy & regenerate",type="primary"): _set_active_step("requirements"); st.rerun()
    with st.expander("How we calculate these results"):
        st.write(f"SDMetrics QualityReport and NewRowSynthesis use {sizes[0]} original and {sizes[1]} synthetic records. Exact matches use all rows. Close matches use a mixed-column average distance threshold of 5% and search all prepared original rows. These are exploratory indicators, not disclosure probabilities or differential privacy guarantees.")
        st.write("Candidate selection prioritizes no identifier overlap and reproduction/close/exact rates at or below 20%, then the 80% quality target and a quality–risk trade-off. Thresholds are project heuristics.")
        st.dataframe(pd.DataFrame(st.session_state.get('attempts',[])),hide_index=True,use_container_width=True)
        st.caption("Quality compares against the prepared original data after selected privacy changes.")
    report=pd.DataFrame({'Assessment':['Purpose','Model','Original records','Generated records','Excluded fields','Age groups','Quality','Original record similarity','Exact matches','Close matches','Repeated personal information','Evaluation samples','Recommendation','Limitations','Candidate attempts'],'Result':[cfg['purpose'],st.session_state[K.MODEL_INFO]['model_name'],len(original),len(syn),', '.join(cfg['excluded']),', '.join(cfg['groups']),f'{score:.1%}' if score is not None else 'Unavailable',f'{risk:.1%}' if risk is not None else 'Unavailable',f"{ch['exact']}/{ch['total']}",f"{ch['near']}/{ch['checked']}",str(ch['overlap']),str(sizes),advice,'Close match threshold 5%; quality compares prepared original; no anonymity guarantee.',str(st.session_state.get('attempts',[]))]})
    st.subheader("Download your results")
    st.caption("Check your privacy results before sharing your dataset.")
    a,b=st.columns(2)
    stem=st.session_state.get(K.LAST_FILE_NAME,'data.csv').rsplit('.',1)[0]
    a.download_button("Download synthetic dataset (CSV)",syn.to_csv(index=False).encode('utf-8'),file_name=f"synthetic_{stem}.csv",mime='text/csv',use_container_width=True)
    b.download_button("Download privacy assessment (PDF)",_dataframe_to_pdf(report,title="Privacy Assessment Report"),file_name="privacy_assessment.pdf",mime="application/pdf",use_container_width=True)
    with st.expander("Preview generated records"):
        st.dataframe(masked(syn.head(10),sensitive_fields(syn)),use_container_width=True)
    if st.button("Continue to compare data patterns →",type="primary"): _set_active_step("comparison"); st.rerun()


def _dataframe_to_pdf(df: pd.DataFrame, title: str = "Synthetic Data") -> bytes:
    """Create a simple paginated PDF table using only Python's standard library.

    This avoids adding a new project dependency solely for the PDF download.
    Every dataset row and column is included; very wide cell text is clipped
    for readable page layout, while the CSV download remains the full-fidelity
    export.
    """
    page_w, page_h = 842, 595  # A4 landscape, points
    margin_x, top_y = 34, 550
    rows_per_page = 38
    headers = [str(c) for c in df.columns]
    display_headers = " | ".join(headers)
    table_rows = [
        " | ".join(str(value).replace("\\n", " ").replace("\\r", " ") for value in row)
        for row in df.itertuples(index=False, name=None)
    ]
    lines = [display_headers] + table_rows
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=145, break_long_words=True, break_on_hyphens=False) or [""])

    page_chunks = [wrapped[i:i + rows_per_page] for i in range(0, len(wrapped), rows_per_page)] or [[""]]
    objects = []
    page_ids = []
    font_id = 3
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"")  # filled with Pages tree after page objects are known
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for page_no, chunk in enumerate(page_chunks, start=1):
        commands = ["BT", "/F1 15 Tf", f"{margin_x} {top_y + 12} Td", f"({ _pdf_escape(title) }) Tj", "/F1 7 Tf", "0 -24 Td"]
        commands.append(f"(Page {page_no} of {len(page_chunks)}) Tj")
        commands.append("0 -18 Td")
        for line_no, line in enumerate(chunk):
            if line_no == 0 and page_no == 1:
                commands.append("/F1 8 Tf")
            elif line_no == 0:
                commands.append("/F1 7 Tf")
            commands.append(f"({_pdf_escape(line[:190])}) Tj")
            commands.append("0 -12 Td")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1", errors="replace")
        content_obj_id = len(objects) + 1
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        page_obj_id = len(objects) + 1
        page_ids.append(page_obj_id)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_obj_id} 0 R >>".encode()
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_no, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{obj_no} 0 obj\n".encode())
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref_pos = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode()
    )
    return bytes(output)


def _pdf_escape(value: str) -> str:
    """Escape a string for a PDF literal text object."""
    safe = str(value).encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_quality_hero(eval_results: Optional[dict]) -> None:
    """
    Render the Quality Score hero card.  High score → green (desirable).
    """
    if eval_results and not eval_results.get("error"):
        score              = eval_results["overall_score"]
        css_cls, verdict   = _quality_class_and_verdict(score)
        score_display      = f"{score:.0%}"
    else:
        css_cls       = "c-mid"
        score_display = "N/A"
        verdict       = " ⚠️ Evaluation unavailable"

    st.markdown(
        f"""
        <div class="sdg-score-hero {css_cls}">
            <div class="sdg-score-label">Quality Score</div>
            <div class="sdg-score-number">{score_display}</div>
            <div class="sdg-score-verdict">{verdict}</div>
            <div class="sdg-score-sublabel">
                higher is better · SDMetrics QualityReport
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_privacy_hero(privacy_results: Optional[dict]) -> None:
    """
    Render the Privacy Risk hero card.

    Colour logic is INVERTED vs. quality:
      Low risk   → green  (c-good)  — most rows are genuinely novel
      Medium     → amber  (c-mid)
      High risk  → red    (c-bad)   — memorisation of real rows detected

    The new_row_rate (fraction of synthetic rows that are genuinely novel)
    is shown as a sublabel for transparency.
    """
    if not privacy_results or privacy_results.get("error"):
        error_msg = (
            privacy_results.get("error", "Not computed")
            if privacy_results
            else "Not computed"
        )
        st.markdown(
            f"""
            <div class="sdg-score-hero c-mid">
                <div class="sdg-score-label">Original record similarity</div>
                <div class="sdg-score-number">N/A</div>
                <div class="sdg-score-verdict">⚠️ Unavailable</div>
                <div class="sdg-score-sublabel">Assessment unavailable</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    risk        = privacy_results["privacy_risk"]
    css_cls     = privacy_results["risk_css_class"]
    risk_label  = privacy_results["risk_label"]
    new_row_pct = privacy_results.get("new_row_rate", 0.0) or 0.0

    if risk is None:
        risk_display = "N/A"
        verdict      = "—"
        sublabel     = "Computation unavailable"
    else:
        risk_display = f"{risk:.0%}"
        verdict      = _privacy_verdict(risk_label)
        sublabel     = (
            f"{risk_label} risk  ·  "
            f"{new_row_pct:.0%} of synthetic rows are novel"
        )

    st.markdown(
        f"""
        <div class="sdg-score-hero {css_cls}">
            <div class="sdg-score-label">Original record similarity</div>
            <div class="sdg-score-number">{risk_display}</div>
            <div class="sdg-score-verdict">{verdict}</div>
            <div class="sdg-score-sublabel">{sublabel}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



# ==============================================================================
# SECTION 5 — COMPARISON
# ==============================================================================

def render_comparison_section():
    st.header("04 · Compare original and synthetic data")
    st.caption("Compare overall patterns rather than matching individual people or rows.")
    real=st.session_state['comparison_real']; syn=st.session_state[K.SYNTHETIC_DF]; meta=st.session_state[K.MODEL_INFO]['metadata']['columns']
    cols=[c for c in real if c not in sensitive_fields(real)]
    if not cols: st.info("No suitable columns to compare."); return
    c=st.selectbox("Choose information to compare",cols); typ=meta[c]['sdtype']; fig=go.Figure()
    if typ=='numerical':
        a=pd.to_numeric(real[c],errors='coerce').dropna(); b=pd.to_numeric(syn[c],errors='coerce').dropna()
        a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
        if a.empty or b.empty: st.info("Not enough numeric values to compare."); return
        lo=min(a.min(),b.min()); hi=max(a.max(),b.max()); edges=np.linspace(lo,hi if hi>lo else lo+1,11)
        if c.lower() in ('age','age_years') and lo>=0 and hi<=130:
            edges=np.arange(np.floor(lo/10)*10, (np.floor(hi/10)+1)*10+1, 10)
            labels=[f"{int(x)}–{int(y)-1}" if np.all(a%1==0) and np.all(b%1==0) else f"{x:g} to <{y:g}" for x,y in zip(edges[:-1],edges[1:])]
        else:
            labels=[f"{x:.4g} to {y:.4g}" for x,y in zip(edges[:-1],edges[1:])]
        for vals,label,color in [(a,'Original',COLOR_REAL),(b,'Synthetic',COLOR_SYNTH)]:
            y=np.histogram(vals,bins=edges)[0]/len(vals)*100; fig.add_bar(x=labels,y=y,name=label,marker_color=color,text=[f"{v:.1f}%" for v in y],textposition="auto")
        left,right=st.columns(2)
        left.metric(f"Original average {c}",f"{a.mean():,.4g}")
        right.metric(f"Synthetic average {c}",f"{b.mean():,.4g}")
        st.write(f"The averages differ by {abs(a.mean()-b.mean()):,.4g}. The graph below shows whether the values are spread similarly, not just whether the averages match.")
        table=pd.DataFrame({'Original':a.describe(),'Synthetic':b.describe()}); table.index=['Count','Average','Standard deviation','Minimum','25th percentile','Median','75th percentile','Maximum']
    else:
        def values(df):
            if typ=='datetime': return pd.to_datetime(df[c],errors='coerce').dt.strftime('%Y-%m').fillna('Missing')
            return df[c].astype('string').fillna('Missing')
        a=values(real); b=values(syn); labels=pd.concat([a,b]).value_counts().head(20).index.tolist()
        pa=(a.value_counts(normalize=True)*100).reindex(labels,fill_value=0); pb=(b.value_counts(normalize=True)*100).reindex(labels,fill_value=0)
        display=[str(x) for x in labels]
        if st.session_state.get(K.LAST_FILE_NAME)=='sample_titanic.csv' and st.session_state.get("upload_hash") is None and c.lower()=='survived': display=[{'1':'Survived','0':'Did not survive'}.get(x,x) for x in display]
        for vals,label,color in [(pa,'Original',COLOR_REAL),(pb,'Synthetic',COLOR_SYNTH)]: fig.add_bar(x=display,y=vals.tolist(),name=label,marker_color=color,text=[f'{v:.1f}%' for v in vals],textposition='auto')
        table=pd.DataFrame({'Category':display,'Original (%)':pa.values,'Synthetic (%)':pb.values})
        idx=int(np.argmax(np.abs(pa.values-pb.values))); st.write(f"For {display[idx]}, {pa.iloc[idx]:.1f}% of original records and {pb.iloc[idx]:.1f}% of synthetic records have this value. This is the largest difference among the categories shown.")
        st.caption("Up to 20 common values across both datasets are displayed.")
    fig.update_layout(title=f"Compare {c}: original and synthetic",template='plotly_dark',paper_bgcolor='#30262a',plot_bgcolor='#30262a',font_color='#E8DCC6',barmode='group',yaxis_title='Percentage of records',xaxis_title=c,legend=dict(orientation='h'),margin=dict(t=65,b=70,l=50,r=20),height=420)
    fig.update_xaxes(type='category',gridcolor='#51454b'); fig.update_yaxes(gridcolor='#51454b',rangemode='tozero')
    st.plotly_chart(fig,use_container_width=True,theme=None,config={'displayModeBar':False})
    st.write("How to read this graph: each pair of bars compares the share of records in the same group. Similar heights mean that group appears about as often in both files.")
    with st.expander("View comparison numbers"):
        st.dataframe(table,use_container_width=True)
    st.caption("Similar patterns help show usefulness, but do not prove privacy.")
    nums=[x for x in cols if meta[x]['sdtype']=='numerical'][:12]
    if len(nums)>1:
        with st.expander("Compare relationships between numbers"):
            for df,label in [(real,'Original'),(syn,'Synthetic')]:
                corr=df[nums].apply(pd.to_numeric,errors='coerce').corr(); f=go.Figure(go.Heatmap(z=corr.values,x=nums,y=nums,zmin=-1,zmax=1,colorscale=[[0,'#B84D7C'],[.5,'#30262a'],[1,'#E8DCC6']]))
                f.update_layout(title=label,template='plotly_dark',paper_bgcolor='#30262a',font_color='#E8DCC6'); st.plotly_chart(f,theme=None,use_container_width=True,config={'displayModeBar':False})
            st.caption("Similar colours in the same cells suggest similar relationships between numerical fields.")
    if st.button("← Back to results and downloads"): _set_active_step('results'); st.rerun()


def _build_row_comparison_bar(real_value, synth_value, column: str, row_label: str) -> go.Figure:
    """Build one interactive bar chart comparing a selected real/synthetic cell."""
    labels = ["Real", "Synthetic"]
    values = [real_value, synth_value]
    numeric_values = all(
        pd.notna(value) and isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        for value in values
    )

    fig = go.Figure()
    if numeric_values:
        y_values = [float(value) for value in values]
        text_values = [f"{value:g}" for value in y_values]
        fig.add_trace(go.Bar(
            x=labels, y=y_values, name="Value",
            marker_color=[COLOR_REAL, COLOR_SYNTH],
            text=text_values, textposition="outside",
            customdata=[[str(values[0])], [str(values[1])]],
            hovertemplate="%{x}<br>Value: %{y}<extra></extra>",
        ))
        y_title = "Selected value"
        yaxis = dict(showgrid=True, gridcolor="rgba(215,219,226,.10)",
                     zerolinecolor="rgba(215,219,226,.18)",
                     tickfont=dict(color="#b9c0cb"), title=y_title,
                     title_font=dict(color="#b9c0cb"))
    else:
        # For categorical values, equal-height bars act as value markers; the
        # actual category is displayed on each bar and in its hover tooltip.
        display_values = ["Missing" if pd.isna(value) else str(value) for value in values]
        fig.add_trace(go.Bar(
            x=labels, y=[1, 1], name="Category value",
            marker_color=[COLOR_REAL, COLOR_SYNTH],
            text=display_values, textposition="inside",
            insidetextanchor="middle",
            hovertemplate="%{x}<br>Value: %{text}<extra></extra>",
            textfont=dict(color="#ffffff", size=13),
        ))
        y_title = "Category"
        yaxis = dict(visible=False, range=[0, 1.35], showgrid=False, title=None)

    fig.update_layout(
        title=dict(
            text=f"Real vs Synthetic · {column}",
            font=dict(family="Space Grotesk, sans-serif", size=16, color="#e6e9ef"),
            x=0.02,
        ),
        height=390,
        margin=dict(t=65, b=55, l=48, r=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,19,24,0.92)",
        showlegend=False,
        xaxis=dict(showgrid=False, tickfont=dict(color="#d7dbe2", size=13),
                   title_font=dict(color="#b9c0cb")),
        yaxis=yaxis,
        font=dict(family="DM Sans, sans-serif", size=12, color="#d7dbe2"),
        hovermode="closest",
        bargap=0.48,
        transition=dict(duration=250),
        annotations=[dict(
            text=row_label,
            xref="paper", yref="paper", x=1, y=1.12,
            xanchor="right", showarrow=False,
            font=dict(size=11, color="#8f98a6"),
        )],
    )
    return fig


# ==============================================================================
# PRIVATE UTILITIES
# ==============================================================================

def _parse_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """
    Parse the Streamlit UploadedFile into a pandas DataFrame.

    Returns None (after calling st.error) if:
      - The file is unparseable
      - The file is empty
      - The file has fewer than 2 columns
    Caps at MAX_UPLOAD_ROWS with a warning.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(
            f"**Could not parse the uploaded file as CSV.**\n\n"
            f"Error: `{exc}`\n\n"
            "Ensure the file is UTF-8, comma-delimited, and has a header row."
        )
        return None

    if df.empty:
        st.error(
            "**The uploaded CSV is empty.**  "
            "Please upload a file with at least one row of data."
        )
        return None

    if df.shape[1] < 2:
        st.error(
            "**The CSV has fewer than 2 columns.**\n\n"
            "Generative models require at least 2 columns to learn "
            "inter-column relationships."
        )
        return None

    if len(df) > MAX_UPLOAD_ROWS:
        st.warning(
            f"⚠️ Dataset has **{len(df):,} rows**; only the first "
            f"**{MAX_UPLOAD_ROWS:,}** will be used."
        )
        df = df.head(MAX_UPLOAD_ROWS)

    return df




def _apply_overrides(metadata_dict: dict, overrides: dict) -> dict:
    """
    Apply user-selected column types to a copy of the metadata.
    """
    effective = copy.deepcopy(metadata_dict)

    # Remove automatically detected primary keys
    effective.pop("primary_key", None)
    effective.pop("primary_keys", None)

    # Apply the selected SDV data types
    for col_name, sdtype in overrides.items():
        if col_name in effective.get("columns", {}):
            effective["columns"][col_name] = {"sdtype": sdtype}

    # Remove PII flags from all columns
    for column_info in effective.get("columns", {}).values():
        column_info.pop("pii", None)

    return effective



def _estimate_time(model_name: str, epochs: int) -> str:
    """
    Heuristic estimate of training time for the sidebar caption.

    Based on informal CPU benchmarks; purely indicative.
    Returns a "min–max" string, e.g. "5–10".
    """
    spe = {"CTGAN": 1.2, "TVAE": 0.6}.get(model_name, 0.3)
    lo  = spe * epochs / 60
    return f"{lo:.0f}–{lo * 2:.0f}"


def _quality_class_and_verdict(score: float) -> tuple[str, str]:
    """Map a quality score to a CSS class and verdict string (high = good)."""
    if score >= 0.80:
        return "c-good", "✅ Excellent — synthetic data closely mirrors the original"
    elif score >= 0.50:
        return "c-mid",  " Fair — some distributions may differ from the original"
    return "c-bad", "❌ Poor — consider more epochs or a different model"


def _privacy_verdict(risk_label: str) -> str:
    """
    Convert a risk label string to a human-readable verdict with an emoji.

    Extracted from _render_privacy_hero to remove the fragile triple-ternary
    that was present in the previous version.

    Parameters
    ----------
    risk_label : str — "Low" | "Medium" | "High" | "Unavailable"
    """
    mapping = {
        "Low":    "🟢 Few matches under this metric",
        "Medium": "🟡 Some synthetic rows are close to real rows",
        "High":   "🔴 Many matches under this metric",
    }
    return mapping.get(risk_label, "—")



# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    """Run the authenticated, four-step dataset creation workflow."""
    _inject_css()
    if "active_workflow_step" not in st.session_state:
        st.session_state["active_workflow_step"] = "upload"
    render_header()
    render_profile_bar()
    if K.REAL_DF in st.session_state:
        with st.expander("Manage my session"):
            st.caption("Remove uploaded data and generated results from this active session. This is not secure erasure.")
            confirm = st.checkbox("I want to clear my data")
            clear = st.button("Clear data and results", disabled=not confirm)
    else:
        clear = False
        st.markdown("**How it works**")
        for col, title, desc in zip(st.columns(4), ["1. Upload", "2. Customize", "3. Review", "4. Download"], ["Choose a CSV or sample.", "Choose quantity and privacy options.", "Understand quality and privacy findings.", "Compare patterns and save results."]):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)
    if clear:
        version=st.session_state.get("upload_version",0)+1
        for key in list(st.session_state):
            if not key.startswith("auth_"): st.session_state.pop(key,None)
        st.session_state["upload_version"]=version
        st.rerun()

    render_step_navigation()
    active_step = st.session_state.get("active_workflow_step", "upload")
    real_df: Optional[pd.DataFrame] = st.session_state.get(K.REAL_DF)

    if active_step == "upload":
        render_upload_section()

    elif active_step == "requirements":
        config = render_requirements_section(real_df)
        if config["run_clicked"] and real_df is not None:
            # Clear previous outputs before a fresh generation run.
            for key in [K.SYNTHETIC_DF, K.MODEL_INFO, K.EVAL_RESULTS,
                        K.PRIVACY_RESULTS, K.GENERATION_DONE]:
                st.session_state.pop(key, None)
            run_generation(config)

    elif active_step == "results":
        if st.session_state.get(K.GENERATION_DONE):
            render_results_section()
        else:
            st.info("Results will be available after you create a dataset.")
            if st.button("← Back to Customize Data", key="results_locked_back"):
                _set_active_step("requirements")
                st.rerun()

    elif active_step == "comparison":
        if st.session_state.get(K.GENERATION_DONE):
            render_comparison_section()
        else:
            st.info("Comparison will be available after you create a dataset.")
            if st.button("← Back to Customize Data", key="comparison_locked_back"):
                _set_active_step("requirements")
                st.rerun()


if __name__ == "__main__":
    if render_auth_gate():
        main()

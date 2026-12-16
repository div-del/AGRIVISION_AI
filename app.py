"""
AgriVision AI — Research-grade dashboard
Pest Detection  : RT-DETR-L  (IP102, 10 classes, mAP@50 79.2%)
Disease Classify: DINOv2+LoRA (5 plant diseases, accuracy 76.6%)
"""

import streamlit as st
import torch, torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import json, os
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE         = Path(__file__).parent
RUNS         = BASE / "AgriVision_MPW_2026-27" / "resultssss" / "work" / "runs"
TRAIN_RUN    = RUNS / "rtdetr_pest"
EVAL_RUN     = RUNS / "eval_test"
PEST_WEIGHTS = BASE / "models" / "pest_best.pt"
D_HEAD       = BASE / "models" / "lora_model" / "head.pt"
D_LORA       = BASE / "models" / "lora_model" / "lora_adapter"
D_CLASSES    = BASE / "models" / "lora_model" / "classes.json"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lucide SVG icons (inline, monochrome) ─────────────────────────────────────
def icon(name: str, size: int = 16, color: str = "#6B7F74") -> str:
    paths = {
        "home":     "M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M9 22V12h6v10",
        "cpu":      "M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18",
        "bug":      "M8 2l1.88 1.88M14.12 3.88 16 2M9 7.13v-1a3.003 3.003 0 1 1 6 0v1 M12 20c-3.3 0-6-2.7-6-6v-3a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v3c0 3.3-2.7 6-6 6z M12 20v-9 M6.53 9C4.6 8.8 3 7.1 3 5 M17.47 9c1.93-.2 3.53-1.9 3.53-4 M3 13h3 M18 13h3 M12 16l1 2-1 1-1-1z",
        "leaf":     "M2 22c1.25-1.25 2.65-2.5 4-2.5 2 0 3 1.5 5 1.5 1.5 0 3-1 4-2.5M2 2s1.47 10.95 7 15c2 1.5 4.5 2 7 2 1.5 0 3.5-.5 4.5-2 1-1.5.5-4-.5-5.5S16 7.5 13 7c-3-.5-7.5 1.5-9 5",
        "activity": "M22 12h-4l-3 9L9 3l-3 9H2",
        "award":    "M12 15l-2 5-5-5 2.5-2.5L12 15zm0 0l2 5 5-5-2.5-2.5L12 15zM12 2a10 10 0 1 0 0 20A10 10 0 0 0 12 2zm0 6a4 4 0 1 1 0 8 4 4 0 0 1 0-8z",
        "alert":    "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0zM12 9v4M12 17h.01",
        "check":    "M20 6L9 17l-5-5",
        "flask":    "M9 3h6M6.228 14.228A4 4 0 0 0 8 17h8a4 4 0 0 0 1.772-2.772L19 7H5l1.228 7.228zM8 3h8",
        "pill":     "M10.5 20.5 3.5 13.5a5 5 0 0 1 7.07-7.07l7 7a5 5 0 0 1-7.07 7.07z M8.5 8.5l7 7",
    }
    d = paths.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:middle;flex-shrink:0">'
        f'<path d="{d}"/></svg>'
    )

# ── Plotly shared theme ────────────────────────────────────────────────────────
BG0 = "#080C0A"
BG1 = "#0C120F"
BG2 = "#111A15"
GRN = "#4ADE80"
GRN_DIM = "#1A3A28"
GRID = "#162820"
FONT_MONO = "JetBrains Mono, monospace"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG1,
    plot_bgcolor=BG0,
    font=dict(color="#8FA89A", family=FONT_MONO, size=11),
    xaxis=dict(gridcolor=GRID, linecolor=GRN_DIM, tickfont=dict(family=FONT_MONO, size=10)),
    yaxis=dict(gridcolor=GRID, linecolor=GRN_DIM, tickfont=dict(family=FONT_MONO, size=10)),
)

NO_TOOLBAR = {"displayModeBar": False}

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800;900&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Reset Streamlit chrome ── */
#MainMenu, footer,
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"],
[data-testid="stDecoration"] { display:none !important; }
header[data-testid="stHeader"] {
    background:transparent !important;
    pointer-events:none !important;
    z-index:999999 !important;
}
[data-testid="stToolbar"] {
    display:flex !important;
    background:transparent !important;
    pointer-events:none !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    pointer-events:auto !important;
    position:fixed !important;
    top:.75rem !important;
    left:.75rem !important;
    z-index:999999 !important;
    display:inline-flex !important;
    align-items:center !important;
    justify-content:center !important;
    visibility:visible !important;
    opacity:1 !important;
    width:2.25rem !important;
    height:2.25rem !important;
    background:#0C120F !important;
    border:1px solid #1A3A28 !important;
    border-radius:8px !important;
    color:#4ADE80 !important;
    box-shadow:0 2px 10px rgba(0,0,0,.45) !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"]:hover {
    border-color:#4ADE80 !important;
    background:#111A15 !important;
}
[data-testid="stSidebarCollapseButton"] {
    visibility:visible !important;
    opacity:1 !important;
    display:inline-flex !important;
}
[data-testid="stSidebarCollapseButton"] button {
    color:#4ADE80 !important;
    background:#111A15 !important;
    border:1px solid #1A3A28 !important;
    border-radius:8px !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
    border-color:#4ADE80 !important;
    background:#0D2B1A !important;
}
[data-testid="stExpandSidebarButton"] span,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] span,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] svg {
    color:#4ADE80 !important;
    fill:currentColor !important;
}
[data-testid="stAppViewContainer"] { background:#080C0A; }
[data-testid="stSidebar"] {
    background:#0C120F !important;
    border-right:1px solid #1A2920 !important;
}
[data-testid="stSidebar"] > div { padding-top:1.5rem; }

/* ── Typography base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #C4D4CB;
}
h1,h2,h3,h4 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    letter-spacing: -0.02em;
    color: #E2E8E4;
}

/* ── Streamlit primary overrides (slider, radio, etc.) ── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] { background:#4ADE80 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[data-highlighted="true"] { background:#4ADE80 !important; }
div[data-baseweb="radio"] label:hover { color:#4ADE80 !important; }
div[data-baseweb="radio"] [data-checked="true"] + div { color:#4ADE80 !important; }
button[kind="primary"], [data-testid="baseButton-primary"] {
    background:#4ADE80 !important; color:#080C0A !important;
    font-family:'JetBrains Mono',monospace; font-weight:600;
}
/* Focus rings */
*:focus-visible { outline:2px solid #4ADE8066 !important; outline-offset:2px; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background:transparent; border-bottom:1px solid #1A2920; gap:.5rem;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-family:'JetBrains Mono',monospace; font-size:.8rem;
    color:#6B7F74; background:transparent; border:none;
    padding:.5rem 1rem; letter-spacing:.03em;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color:#4ADE80 !important; border-bottom:2px solid #4ADE80 !important;
    background:transparent !important;
}

/* ── Metrics — fix truncation ── */
[data-testid="stMetric"] {
    background:#0C120F; border:1px solid #1A2920;
    border-radius:8px; padding:.75rem 1rem;
}
[data-testid="stMetricLabel"] {
    font-family:'Inter',sans-serif; font-size:.72rem;
    color:#6B7F74; letter-spacing:.05em; text-transform:uppercase;
}
[data-testid="stMetricValue"] {
    font-family:'JetBrains Mono',monospace;
    font-size:clamp(1rem,2vw,1.5rem) !important;
    color:#4ADE80; white-space:nowrap; overflow:visible !important;
}
[data-testid="stMetricDelta"] {
    font-family:'JetBrains Mono',monospace;
    font-size:.7rem !important; white-space:nowrap;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border:1px solid #1A2920 !important; border-radius:8px !important;
}
[data-testid="stDataFrame"] th {
    font-family:'JetBrains Mono',monospace !important;
    font-size:.75rem !important; color:#4ADE80 !important;
    background:#0C120F !important;
}
[data-testid="stDataFrame"] td {
    font-family:'JetBrains Mono',monospace !important;
    font-size:.78rem !important; color:#C4D4CB !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background:#0C120F !important;
    border:1px dashed #1A3A28 !important;
    border-radius:10px !important;
}
[data-testid="stFileUploader"]:hover { border-color:#4ADE8055 !important; }

/* ── Spinner ── */
[data-testid="stSpinner"] p { font-family:'JetBrains Mono',monospace; color:#6B7F74; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:4px; height:4px; }
::-webkit-scrollbar-track { background:#080C0A; }
::-webkit-scrollbar-thumb { background:#1A3A28; border-radius:2px; }
::-webkit-scrollbar-thumb:hover { background:#4ADE8055; }

/* ── Custom components ── */

/* Hero */
.hero {
    background: radial-gradient(ellipse at 50% 0%, #0D2B1A 0%, #080C0A 70%);
    border:1px solid rgba(74,222,128,.20);
    border-radius:16px; padding:3.5rem 2.5rem 3rem;
    margin-bottom:2rem; text-align:center; position:relative; overflow:hidden;
}
.hero::before {
    content:""; position:absolute; inset:0;
    background:radial-gradient(ellipse 60% 40% at 50% -10%, rgba(74,222,128,.12) 0%, transparent 70%);
    pointer-events:none;
}
.hero-title {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:clamp(2rem,5vw,3.6rem); font-weight:900;
    letter-spacing:-0.03em; color:#E2E8E4; margin:0 0 .6rem;
    line-height:1.1;
}
.hero-title span { color:#4ADE80; }
.hero-sub {
    font-family:'Inter',sans-serif; font-size:1.05rem;
    color:#6B7F74; margin:0 auto !important; max-width:560px;
    text-align:center !important; display:block; width:100%;
}
.hero-badges { display:flex; flex-wrap:wrap; gap:.5rem; justify-content:center; margin-top:1.5rem; }
.badge {
    font-family:'JetBrains Mono',monospace; font-size:.72rem;
    background:#0D1F16; color:#4ADE80;
    border:1px solid rgba(74,222,128,.25);
    border-radius:4px; padding:.25rem .7rem;
    letter-spacing:.04em;
}

/* Stat grid */
.stat-grid {
    display:grid; grid-template-columns:repeat(4,1fr);
    gap:1rem; margin-bottom:1.5rem;
}
@media(max-width:900px){ .stat-grid{grid-template-columns:repeat(2,1fr);} }
.stat-card {
    background:#0C120F; border:1px solid #1A2920;
    border-radius:10px; padding:1.25rem 1.4rem;
    transition:border-color .2s, transform .2s;
}
.stat-card:hover { border-color:rgba(74,222,128,.35); transform:translateY(-2px); }
.stat-val {
    font-family:'JetBrains Mono',monospace;
    font-size:1.9rem; font-weight:700; color:#4ADE80; line-height:1;
}
.stat-lbl {
    font-family:'Inter',sans-serif; font-size:.7rem;
    color:#4B6358; text-transform:uppercase; letter-spacing:.08em; margin-top:.35rem;
}

/* Section header */
.sec-head {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:1.05rem; font-weight:700; color:#C4D4CB;
    letter-spacing:-0.01em;
    border-left:3px solid #4ADE80; padding-left:.7rem;
    margin:1.75rem 0 1rem;
}

/* Glass card (model cards on home) */
.glass-card {
    background:rgba(17,26,21,.7);
    border:1px solid rgba(74,222,128,.15);
    border-radius:12px; padding:1.5rem;
    height:100%; backdrop-filter:blur(8px);
}
.glass-card h3 {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:1rem; font-weight:700; color:#E2E8E4;
    margin:0 0 .6rem; letter-spacing:-0.01em;
    display:flex; align-items:center; gap:.5rem;
}
.glass-card .kv-row {
    display:flex; justify-content:space-between; align-items:center;
    padding:.35rem 0; border-bottom:1px solid #111A15;
    font-family:'Inter',sans-serif; font-size:.82rem;
}
.glass-card .kv-row:last-child { border-bottom:none; }
.glass-card .kv-key { color:#4B6358; }
.glass-card .kv-val {
    font-family:'JetBrains Mono',monospace;
    font-size:.78rem; color:#4ADE80;
}

/* Result box */
.res-box {
    background:#0C120F; border:1px solid rgba(74,222,128,.35);
    border-radius:10px; padding:1.4rem; margin-top:1rem;
}
.res-pred {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:1.4rem; font-weight:800; color:#4ADE80;
    letter-spacing:-0.02em; margin:0 0 .4rem;
}
.res-cause {
    font-family:'Inter',sans-serif; font-size:.85rem;
    color:#6B7F74; font-style:italic; margin:0;
}

/* Timeline step */
.t-step {
    background:#0C120F; border-left:2px solid #4ADE80;
    border-radius:0 8px 8px 0; padding:.9rem 1.2rem;
    margin-bottom:.65rem;
}
.t-step-title {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:.9rem; font-weight:700; color:#C4D4CB;
    letter-spacing:-0.01em; margin:0 0 .2rem;
}
.t-step-body {
    font-family:'Inter',sans-serif;
    font-size:.82rem; color:#4B6358; margin:0;
}

/* Warn box */
.warn-box {
    background:#140F00; border:1px solid rgba(250,189,0,.3);
    border-radius:8px; padding:1rem 1.2rem;
    font-family:'Inter',sans-serif; font-size:.85rem; color:#D4A820;
}
.warn-box code {
    background:#1F1A00; color:#F0C040;
    padding:.1rem .35rem; border-radius:3px;
    font-family:'JetBrains Mono',monospace; font-size:.78rem;
}

/* ── Sidebar radio nav ── */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-family:'Plus Jakarta Sans',sans-serif !important;
    font-size:.75rem !important; font-weight:600 !important;
    color:#4B6358 !important; text-transform:uppercase;
    letter-spacing:.08em !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-family:'Inter',sans-serif !important;
    font-size:.85rem !important; color:#6B7F74 !important;
    padding:.45rem .6rem !important; border-radius:6px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#111A15 !important; color:#C4D4CB !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + div p {
    color:#4ADE80 !important;
}

/* ── Top nav bar ── */
.topnav {
    display:flex; align-items:center; justify-content:space-between;
    background:#0C120F; border:1px solid #1A2920;
    border-radius:12px; padding:.6rem 1.2rem;
    margin-bottom:1.5rem; gap:1rem;
}
.topnav-brand {
    font-family:'Plus Jakarta Sans',sans-serif;
    font-size:1rem; font-weight:800; color:#E2E8E4;
    letter-spacing:-0.02em; white-space:nowrap;
}
.topnav-brand span { color:#4ADE80; }
.topnav-links {
    display:flex; gap:.25rem; flex-wrap:wrap;
}
.topnav-link {
    font-family:'Inter',sans-serif; font-size:.78rem;
    color:#6B7F74; padding:.35rem .75rem; border-radius:6px;
    cursor:pointer; transition:background .15s,color .15s;
    white-space:nowrap; border:none; background:none;
}
.topnav-link:hover { background:#111A15; color:#C4D4CB; }
.topnav-link.active { background:#0D2B1A; color:#4ADE80; }
    display:inline-flex; align-items:center; gap:.3rem;
    background:#0D1F16; color:#4B6358;
    border:1px solid #1A2920; border-radius:4px;
    padding:.2rem .55rem;
    font-family:'JetBrains Mono',monospace; font-size:.7rem;
    margin:.15rem .1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Navigation — horizontal tabs at top of page ──────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:.5rem .8rem 1rem">
        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.05rem;
                    font-weight:800;color:#E2E8E4;letter-spacing:-0.02em">
            AgriVision <span style="color:#4ADE80">AI</span>
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:.65rem;
                    color:#4B6358;margin-top:.2rem">
            Precision Agriculture × DL
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Home", "How It Works", "Pest Detection",
         "Disease Diagnosis", "Training Results", "Model Performance"],
    )

    st.markdown("---")
    st.markdown('<p style="font-family:JetBrains Mono,monospace;font-size:.65rem;color:#4B6358;text-transform:uppercase;letter-spacing:.08em">Stack</p>', unsafe_allow_html=True)
    for t in ["RT-DETR-L","DINOv2-small","LoRA/PEFT","IP102","PlantDoc","Ultralytics"]:
        st.markdown(f'<code style="background:#0D1F16;color:#4ADE80;border:1px solid #1A3A28;border-radius:4px;padding:.1rem .4rem;font-size:.7rem;margin:.1rem;display:inline-block">{t}</code>', unsafe_allow_html=True)

# ── Helper: hero banner ────────────────────────────────────────────────────────
def hero(title: str, subtitle: str = "", badges: list[str] = None):
    sub_html = f'<div class="hero-sub">{subtitle}</div>' if subtitle else ""
    badge_html = ""
    if badges:
        badge_html = '<div class="hero-badges">' + "".join(
            f'<span class="badge">{b}</span>' for b in badges
        ) + '</div>'
    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">{title}</div>
        {sub_html}
        {badge_html}
    </div>""", unsafe_allow_html=True)

def sec(label: str):
    st.markdown(f'<p class="sec-head">{label}</p>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Home":
    hero(
        "Agri<span>Vision</span> AI",
        "Real-time pest detection &amp; plant disease diagnosis powered by transformer-based deep learning.",
        ["RT-DETR", "DINOv2 + LoRA", "IP102 Dataset", "mAP@50 79.2%", "44 FPS", "76.6% Accuracy"]
    )

    st.markdown("""
    <div class="stat-grid">
        <div class="stat-card"><div class="stat-val">79.2%</div><div class="stat-lbl">Pest mAP@50</div></div>
        <div class="stat-card"><div class="stat-val">76.6%</div><div class="stat-lbl">Disease Accuracy</div></div>
        <div class="stat-card"><div class="stat-val">44 FPS</div><div class="stat-lbl">Inference Speed</div></div>
        <div class="stat-card"><div class="stat-val">84.0%</div><div class="stat-lbl">Pest Recall</div></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(f"""
        <div class="glass-card">
            <h3>{icon("bug",15,"#4ADE80")} Pest Detection</h3>
            <div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">RT-DETR-L</span></div>
            <div class="kv-row"><span class="kv-key">Classes</span><span class="kv-val">10 pest species</span></div>
            <div class="kv-row"><span class="kv-key">Input size</span><span class="kv-val">640 × 640</span></div>
            <div class="kv-row"><span class="kv-key">Dataset</span><span class="kv-val">IP102 benchmark</span></div>
            <div class="kv-row"><span class="kv-key">mAP@50</span><span class="kv-val">79.2 %</span></div>
            <div class="kv-row"><span class="kv-key">Recall</span><span class="kv-val">84.0 %</span></div>
            <div class="kv-row"><span class="kv-key">Speed</span><span class="kv-val">44 FPS</span></div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="glass-card">
            <h3>{icon("leaf",15,"#4ADE80")} Disease Diagnosis</h3>
            <div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">DINOv2-small + LoRA</span></div>
            <div class="kv-row"><span class="kv-key">Classes</span><span class="kv-val">5 disease types</span></div>
            <div class="kv-row"><span class="kv-key">Input size</span><span class="kv-val">224 × 224</span></div>
            <div class="kv-row"><span class="kv-key">Dataset</span><span class="kv-val">PlantDoc + PlantVillage</span></div>
            <div class="kv-row"><span class="kv-key">Accuracy</span><span class="kv-val">76.6 %</span></div>
            <div class="kv-row"><span class="kv-key">Macro F1</span><span class="kv-val">77.2 %</span></div>
            <div class="kv-row"><span class="kv-key">Trainable params</span><span class="kv-val">298K / 22.4M (1.3%)</span></div>
        </div>
        """, unsafe_allow_html=True)

    sec("Training Progress — Pest Model")
    df = pd.read_csv(TRAIN_RUN / "results.csv"); df.columns = df.columns.str.strip()
    fig = go.Figure()
    for col_n, lbl, clr, dash in [
        ("metrics/mAP50(B)",    "mAP@50",    "#4ADE80", "solid"),
        ("metrics/recall(B)",   "Recall",    "#38BDF8", "dot"),
        ("metrics/precision(B)","Precision", "#FB923C", "dash"),
    ]:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[col_n], name=lbl,
                                 line=dict(color=clr, width=2.5, dash=dash)))
    fig.update_layout(**PLOTLY_LAYOUT, height=260,
                      margin=dict(l=12,r=12,t=16,b=16),
                      legend=dict(bgcolor=BG1, bordercolor=GRN_DIM,
                                  font=dict(family=FONT_MONO, size=10)))
    st.plotly_chart(fig, use_container_width=True, config=NO_TOOLBAR)

# ═══════════════════════════════════════════════════════════════════════════════
# HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "How It Works":
    hero("How It Works", "Two specialized AI models, one unified precision agriculture system.")

    sec("The Pipeline")
    steps = [
        ("Image Capture",     "Drone or handheld camera captures crop field imagery or individual leaf closeups."),
        ("Preprocessing",     "Images resized to 640×640 (pest) or 224×224 (disease). SAM-based leaf segmentation removes background noise for disease classification."),
        ("Model Inference",   "RT-DETR processes field images in real-time at 44 FPS. DINOv2+LoRA classifies isolated leaf images."),
        ("Post-processing",   "NMS applied to detection boxes. Softmax probabilities calibrated with confidence threshold (0.7) for disease."),
        ("Actionable Output", "Farmer receives: detected pest species + count + confidence, OR disease diagnosis + treatment recommendation."),
    ]
    for i, (title, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="t-step">
            <div class="t-step-title">
                <span style="font-family:'JetBrains Mono',monospace;color:#4ADE80;font-size:.8rem">0{i}</span>
                &nbsp;{title}
            </div>
            <p class="t-step-body">{desc}</p>
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        sec("RT-DETR Architecture")
        st.markdown("""
        RT-DETR (Real-Time DEtection TRansformer) replaces the traditional anchor-based pipeline
        with a **hybrid encoder** + **IoU-aware query selection**.

        - **Backbone:** ResNet-based feature extractor
        - **Encoder:** Multi-scale feature fusion with attention
        - **Decoder:** 6-layer transformer with 300 object queries
        - **No NMS during training** — end-to-end differentiable
        - **Loss:** GIoU + Classification + L1 (box regression)

        Trained for **10 epochs** on IP102 with AdamW, cosine LR decay,
        mosaic augmentation, and mixed precision (AMP).
        """)

    with col2:
        sec("DINOv2 + LoRA Architecture")
        st.markdown("""
        DINOv2 is a **Vision Transformer** pre-trained with self-supervised DINO objectives
        on 142M images — giving rich visual features without labels.

        **LoRA (Low-Rank Adaptation)** freezes the backbone and injects trainable
        rank-16 matrices into Q and V attention projections only.

        - **Only 298K of 22.4M parameters trained (1.3%)**
        - Head: `Linear(dim×2, 5)` using CLS + mean patch tokens
        - **SAM preprocessing** segments leaf from background
        - Training: 13 epochs, early stopping, class-weighted loss
        - Saves: `lora_adapter/` + `head.pt` + `classes.json`
        """)

    sec("Dataset Summary")
    col1, col2, col3 = st.columns(3, gap="medium")
    for col, title, rows in [
        (col1, "IP102 — Pest", [
            ("Total species", "102"),("Selected classes","10"),
            ("Min boxes/class","30"),("Split","80 / 10 / 10 %")]),
        (col2, "PlantDoc — Disease", [
            ("Images used","356"),("Classes","5"),
            ("Source","Real-world field"),("Noise level","High")]),
        (col3, "PlantVillage — Disease", [
            ("Cap / class","150"),("Source","Lab-controlled"),
            ("Quality","High"),("Combined with","PlantDoc")]),
    ]:
        rows_html = "".join(
            f'<div class="kv-row"><span class="kv-key">{k}</span><span class="kv-val">{v}</span></div>'
            for k, v in rows
        )
        col.markdown(f'<div class="glass-card"><h3>{title}</h3>{rows_html}</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PEST DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Pest Detection":
    hero("Pest Detection",
         "Upload a field or crop image — RT-DETR identifies pest species with bounding boxes.",
         ["RT-DETR-L", "IP102", "10 classes", "640×640"])

    IP102_NAMES = {
        0:"Beet armyworm",    1:"Locust",
        2:"Migratory locust", 3:"Oriental migratory locust",
        4:"Peach fruit moth", 5:"Wheat phloeothrips",
        6:"Wheat sawfly",     7:"Wheat spider mite",
        8:"Corn borer",       9:"Aphid",
    }
    PEST_INFO = {
        "Beet armyworm":             "Attacks leaves, feeds on plant tissue. Can devastate crops if not controlled early.",
        "Locust":                    "Migratory swarm pest. Can destroy entire fields within hours.",
        "Migratory locust":          "Long-distance migrant, highly destructive in large numbers.",
        "Oriental migratory locust": "Common in Asian croplands, attacks rice and wheat.",
        "Peach fruit moth":          "Larva bores into fruits, causing significant post-harvest losses.",
        "Wheat phloeothrips":        "Sucks plant sap from wheat, causing stunted growth.",
        "Wheat sawfly":              "Larvae bore into wheat stems causing lodging (stem collapse).",
        "Wheat spider mite":         "Causes leaf bronzing and reduced photosynthesis.",
        "Corn borer":                "Major corn pest — larvae tunnel through stalks and ears.",
        "Aphid":                     "Sucks phloem sap, transmits plant viruses, reproduces rapidly.",
    }

    @st.cache_resource
    def load_pest_model():
        if not PEST_WEIGHTS.exists(): return None
        try:
            from ultralytics import RTDETR
            return RTDETR(str(PEST_WEIGHTS))
        except: return None

    model = load_pest_model()
    if model is None:
        st.markdown('<div class="warn-box">Pest model not found — place <code>models/pest_best.pt</code> in the app folder.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        sec("Upload Image")
        uploaded = st.file_uploader("Field or crop image (JPG / PNG)", type=["jpg","jpeg","png"], key="pest")
        conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, use_container_width=True)

    with col2:
        sec("Detection Result")
        if uploaded and model:
            with st.spinner("Running RT-DETR inference..."):
                result = model.predict(np.array(img), conf=conf, verbose=False)[0]
                ann    = Image.fromarray(result.plot()[..., ::-1])

            st.image(ann, use_container_width=True)
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                rows = []
                for cls_id, conf_val, xyxy in zip(
                    boxes.cls.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.xyxy.cpu().numpy()
                ):
                    name = IP102_NAMES.get(int(cls_id), f"Class {int(cls_id)}")
                    rows.append({"Pest": name, "Confidence": f"{conf_val:.1%}",
                                 "X1":int(xyxy[0]),"Y1":int(xyxy[1]),
                                 "X2":int(xyxy[2]),"Y2":int(xyxy[3])})

                st.markdown(f"""
                <div class="res-box">
                    <div class="res-pred">{icon("check",18,"#4ADE80")} &nbsp;{len(boxes)} pest(s) detected</div>
                </div>""", unsafe_allow_html=True)

                df_det = pd.DataFrame(rows)
                st.dataframe(df_det, use_container_width=True, hide_index=True)

                # Horizontal confidence bars
                conf_vals = [float(c.strip('%'))/100 for c in df_det["Confidence"]]
                fig = go.Figure(go.Bar(
                    y=df_det["Pest"], x=conf_vals,
                    orientation="h",
                    marker_color=GRN,
                    text=[f"{v:.0%}" for v in conf_vals],
                    textposition="outside",
                    textfont=dict(family=FONT_MONO, size=10),
                ))
                fig.update_layout(**PLOTLY_LAYOUT, height=max(180, len(rows)*40),
                                  margin=dict(l=130,r=50,t=16,b=16),
                                  showlegend=False, xaxis_tickformat=".0%",
                                  xaxis_range=[0, 1.15])
                st.plotly_chart(fig, use_container_width=True, config=NO_TOOLBAR)

                sec("About Detected Pests")
                shown = set()
                for r in rows:
                    name = r["Pest"]
                    if name not in shown and name in PEST_INFO:
                        st.markdown(f"""
                        <div class="t-step">
                            <div class="t-step-title">{name}</div>
                            <p class="t-step-body">{PEST_INFO[name]}</p>
                        </div>""", unsafe_allow_html=True)
                        shown.add(name)
            else:
                st.markdown("""
                <div class="res-box">
                    <div class="res-pred">No pests detected</div>
                    <p class="res-cause">Try lowering the confidence threshold.</p>
                </div>""", unsafe_allow_html=True)

        elif uploaded and not model:
            st.markdown('<div class="warn-box">Model weights not found.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#4B6358;font-size:.85rem;font-family:Inter,sans-serif">Upload an image to run detection. Sample predictions shown below.</p>', unsafe_allow_html=True)
            for p in [TRAIN_RUN/"val_batch0_pred.jpg", TRAIN_RUN/"val_batch1_pred.jpg"]:
                if p.exists():
                    st.image(str(p), use_container_width=True,
                             caption=p.stem.replace("_"," ").title())

# ═══════════════════════════════════════════════════════════════════════════════
# DISEASE DIAGNOSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Disease Diagnosis":
    hero("Disease Diagnosis",
         "Upload a leaf closeup — DINOv2 + LoRA identifies the plant disease and recommends action.",
         ["DINOv2-small", "LoRA r=16", "5 classes", "224×224"])

    DISEASE_INFO = {
        "Corn Gray leaf spot":  ("Fungal — Cercospora zeae-maydis",  "Remove infected leaves. Apply fungicide (azoxystrobin). Rotate crops."),
        "Corn leaf blight":     ("Fungal — Exserohilum turcicum",    "Use resistant hybrids. Foliar fungicide at early stages. Crop rotation."),
        "Corn rust leaf":       ("Fungal — Puccinia sorghi",         "Apply triazole fungicides. Early detection critical — spreads fast."),
        "grape leaf":           ("Healthy",                          "No treatment needed. Continue regular monitoring."),
        "grape leaf black rot": ("Fungal — Guignardia bidwellii",    "Remove mummified fruit. Apply captan/mancozeb. Prune for airflow."),
    }

    @st.cache_resource
    def load_disease_model():
        missing = [str(p) for p in [D_HEAD, D_CLASSES] if not p.exists()]
        if not D_LORA.exists(): missing.append(str(D_LORA))
        if missing:
            return None, None, f"Missing files: {', '.join(missing)}"
        try:
            from transformers import Dinov2Model
            from peft import PeftModel

            with open(D_CLASSES) as f:
                cfg = json.load(f)
            classes   = cfg["classes"]
            threshold = cfg.get("threshold", 0.7)

            cache_dir = str(BASE / "models" / "hf_cache")
            os.makedirs(cache_dir, exist_ok=True)

            base     = Dinov2Model.from_pretrained("facebook/dinov2-small", cache_dir=cache_dir)
            backbone = PeftModel.from_pretrained(base, str(D_LORA))
            backbone.eval()
            dim = backbone.config.hidden_size

            class Net(nn.Module):
                def __init__(self, bb, dim, n):
                    super().__init__()
                    self.backbone = bb
                    self.drop = nn.Dropout(0.3)
                    self.head = nn.Linear(dim * 2, n)
                def forward(self, x):
                    h = self.backbone(pixel_values=x).last_hidden_state
                    return self.head(self.drop(torch.cat([h[:,0], h[:,1:].mean(1)], 1)))

            model = Net(backbone, dim, len(classes))
            model.head.load_state_dict(
                torch.load(str(D_HEAD), map_location="cpu", weights_only=True)
            )
            model.eval()
            return model, (classes, threshold), None
        except Exception:
            import traceback
            return None, None, traceback.format_exc()

    import torchvision.transforms as T
    eval_tf = T.Compose([T.Resize((224,224)), T.ToTensor(),
                         T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    model, meta, err = load_disease_model()

    if err:
        st.markdown(f"""
        <div class="warn-box">
            Disease model not loaded — {err[:200]}<br><br>
            Run <code>disease_model_export.py</code> in Colab, download
            <code>disease_model.zip</code>, extract into <code>models/</code>.
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        sec("Upload Leaf Image")
        uploaded = st.file_uploader("Leaf closeup (JPG / PNG)", type=["jpg","jpeg","png"], key="disease")
        if uploaded:
            img = ImageOps.exif_transpose(Image.open(uploaded).convert("RGB"))
            st.image(img, use_container_width=True)

    with col2:
        sec("Diagnosis Result")
        if uploaded and model:
            classes, threshold = meta
            with st.spinner("Analysing leaf..."):
                x = eval_tf(img).unsqueeze(0)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].numpy()

            pred_i   = int(probs.argmax())
            pred_cls = classes[pred_i]
            pred_p   = probs[pred_i]
            low_conf = pred_p < threshold

            cause = DISEASE_INFO.get(pred_cls, ("Unknown",""))[0]
            treatment = DISEASE_INFO.get(pred_cls, ("","—"))[1]

            conf_note = " — low confidence" if low_conf else ""
            st.markdown(f"""
            <div class="res-box">
                <div class="res-pred">{pred_cls}{conf_note}</div>
                <p class="res-cause">{cause}</p>
            </div>""", unsafe_allow_html=True)

            if pred_cls != "grape leaf":
                st.markdown(f"""
                <div class="t-step" style="margin-top:.75rem">
                    <div class="t-step-title">Recommended Action</div>
                    <p class="t-step-body">{treatment}</p>
                </div>""", unsafe_allow_html=True)

            # Horizontal confidence chart
            fig = go.Figure(go.Bar(
                y=classes, x=probs,
                orientation="h",
                marker_color=[GRN if i == pred_i else GRN_DIM for i in range(len(classes))],
                text=[f"{p:.1%}" for p in probs],
                textposition="outside",
                textfont=dict(family=FONT_MONO, size=10, color="#8FA89A"),
            ))
            fig.update_layout(
                **PLOTLY_LAYOUT,
                height=240,
                showlegend=False,
                xaxis_tickformat=".0%",
                xaxis_range=[0, 1.2],
                margin=dict(l=160, r=60, t=16, b=16),
            )
            st.plotly_chart(fig, use_container_width=True, config=NO_TOOLBAR)

        elif uploaded and not model:
            st.markdown('<div class="warn-box">Add model files to <code>models/lora_model/</code> — see warning above.</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <p style="color:#4B6358;font-size:.85rem;font-family:Inter,sans-serif">
            Upload a leaf image for diagnosis.</p>""", unsafe_allow_html=True)
            for cls, (cause, _) in DISEASE_INFO.items():
                st.markdown(f"""
                <div class="t-step">
                    <div class="t-step-title">{cls}</div>
                    <p class="t-step-body">{cause}</p>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Training Results":
    hero("Training Results")

    df = pd.read_csv(TRAIN_RUN / "results.csv"); df.columns = df.columns.str.strip()

    sec("Pest Detection — Training Curves")
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["mAP@50 / Recall / Precision", "GIoU Loss",
                        "Classification Loss", "Learning Rate"],
        vertical_spacing=0.14, horizontal_spacing=0.1,
    )
    for col_n, lbl, clr, dash in [
        ("metrics/mAP50(B)",    "mAP@50",    "#4ADE80", "solid"),
        ("metrics/recall(B)",   "Recall",    "#38BDF8", "dot"),
        ("metrics/precision(B)","Precision", "#FB923C", "dash"),
    ]:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[col_n], name=lbl,
                                 line=dict(color=clr, width=2.5, dash=dash)), row=1, col=1)
    for col_n, lbl, clr in [
        ("train/giou_loss","Train GIoU","#4ADE80"),
        ("val/giou_loss",  "Val GIoU",  "#FB923C"),
    ]:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[col_n], name=lbl,
                                 line=dict(color=clr, width=2)), row=1, col=2)
    for col_n, lbl, clr in [
        ("train/cls_loss","Train Cls","#4ADE80"),
        ("val/cls_loss",  "Val Cls",  "#FB923C"),
    ]:
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[col_n], name=lbl,
                                 line=dict(color=clr, width=2, dash="dot")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["lr/pg0"], name="LR",
                             line=dict(color="#C084FC", width=2)), row=2, col=2)

    fig.update_layout(**PLOTLY_LAYOUT, height=520, showlegend=True,
                      legend=dict(bgcolor=BG1, bordercolor=GRN_DIM,
                                  font=dict(family=FONT_MONO,size=10)),
                      margin=dict(l=12,r=12,t=36,b=12))
    for r, c in [(1,1),(1,2),(2,1),(2,2)]:
        fig.update_xaxes(gridcolor=GRID, linecolor=GRN_DIM, row=r, col=c,
                         tickfont=dict(family=FONT_MONO,size=9))
        fig.update_yaxes(gridcolor=GRID, linecolor=GRN_DIM, row=r, col=c,
                         tickfont=dict(family=FONT_MONO,size=9))
    for ann in fig.layout.annotations:
        ann.font.update(family="Plus Jakarta Sans", size=11, color="#8FA89A")
    st.plotly_chart(fig, use_container_width=True, config=NO_TOOLBAR)

    sec("Training Batch Samples")
    cols = st.columns(3)
    for i, col in enumerate(cols):
        p = TRAIN_RUN / f"train_batch{i}.jpg"
        if p.exists():
            col.image(str(p), caption=f"Batch {i}", use_container_width=True)

    sec("Validation — Ground Truth vs Predictions")
    for i in range(3):
        lbl_p  = EVAL_RUN / f"val_batch{i}_labels.jpg"
        pred_p = EVAL_RUN / f"val_batch{i}_pred.jpg"
        if lbl_p.exists() and pred_p.exists():
            c1, c2 = st.columns(2)
            c1.image(str(lbl_p),  caption=f"Ground Truth (batch {i})", use_container_width=True)
            c2.image(str(pred_p), caption=f"Predictions (batch {i})",  use_container_width=True)

    sec("Disease Model — Training Log")
    disease_log = {
        "Epoch":      list(range(1, 14)),
        "Train Loss": [1.054,0.688,0.618,0.604,0.565,0.553,0.533,0.538,0.497,0.491,0.483,0.5,0.477],
        "Train Acc":  [0.653,0.878,0.913,0.922,0.933,0.943,0.949,0.939,0.964,0.973,0.973,0.963,0.977],
        "Val Loss":   [0.836,0.711,0.708,0.672,0.685,0.638,0.677,0.72,0.693,0.708,0.737,0.736,0.698],
        "Val Acc":    [0.776,0.855,0.855,0.855,0.842,0.908,0.868,0.855,0.895,0.882,0.868,0.895,0.855],
    }
    df_d = pd.DataFrame(disease_log)
    fig2 = make_subplots(rows=1, cols=2, subplot_titles=["Loss", "Accuracy"],
                         horizontal_spacing=0.12)
    for col_n, lbl, clr, r, c in [
        ("Train Loss","Train Loss","#4ADE80",1,1),
        ("Val Loss",  "Val Loss",  "#FB923C",1,1),
        ("Train Acc", "Train Acc", "#4ADE80",1,2),
        ("Val Acc",   "Val Acc",   "#38BDF8",1,2),
    ]:
        fig2.add_trace(go.Scatter(x=df_d["Epoch"], y=df_d[col_n], name=lbl,
                                  line=dict(color=clr, width=2.5)), row=r, col=c)
    fig2.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=True,
                       legend=dict(bgcolor=BG1, bordercolor=GRN_DIM,
                                   font=dict(family=FONT_MONO,size=10)),
                       margin=dict(l=12,r=12,t=36,b=12))
    for r, c in [(1,1),(1,2)]:
        fig2.update_xaxes(gridcolor=GRID, linecolor=GRN_DIM, row=r, col=c,
                          tickfont=dict(family=FONT_MONO,size=9))
        fig2.update_yaxes(gridcolor=GRID, linecolor=GRN_DIM, row=r, col=c,
                          tickfont=dict(family=FONT_MONO,size=9))
    for ann in fig2.layout.annotations:
        ann.font.update(family="Plus Jakarta Sans", size=11, color="#8FA89A")
    st.plotly_chart(fig2, use_container_width=True, config=NO_TOOLBAR)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    hero("Model Performance", "Detailed evaluation metrics on held-out test sets.")

    tab1, tab2 = st.tabs(["  Pest Detection  ", "  Disease Classification  "])

    with tab1:
        sec("Overall Metrics")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("mAP@50",    "79.2%", "+79.2% vs epoch 1")
        c2.metric("mAP@50-95", "44.1%")
        c3.metric("Precision", "70.7%")
        c4.metric("Recall",    "84.0%")
        c1.metric("FPS",    "44")
        c2.metric("Model",  "RT-DETR-L")
        c3.metric("Params", "32M")
        c4.metric("Epochs", "10")

        sec("Per-class AP@50")
        pest_df = pd.DataFrame({
            "Pest Class":   ["Beet armyworm","Locust","Migratory locust","Oriental locust",
                             "Peach fruit moth","Wheat phloeothrips","Wheat sawfly",
                             "Wheat spider mite","Corn borer","Aphid"],
            "IP102 ID":     [101,14,15,16,24,48,50,51,70,77],
            "AP@50 (%)":    [96.8,94.8,95.7,86.2,75.3,67.0,62.6,75.3,90.2,48.2],
            "AP@50-95 (%)": [68.2,55.3,49.7,61.5,40.9,31.9,31.7,37.6,42.0,22.5],
        })
        # Horizontal bar for readability
        fig = go.Figure(go.Bar(
            y=pest_df["Pest Class"], x=pest_df["AP@50 (%)"],
            orientation="h",
            marker=dict(
                color=pest_df["AP@50 (%)"],
                colorscale=[[0,"#1A3A28"],[0.5,"#2D6A4F"],[1,"#4ADE80"]],
                showscale=False,
            ),
            text=[f"{v:.1f}%" for v in pest_df["AP@50 (%)"]],
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=10),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=380,
                          xaxis_range=[0,110],
                          margin=dict(l=160,r=60,t=16,b=16),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config=NO_TOOLBAR)

        sec("Confusion Matrix & Curves (Test Set)")
        c1, c2 = st.columns(2)
        for col, path, cap in [
            (c1, EVAL_RUN/"confusion_matrix_normalized.png", "Normalized Confusion Matrix"),
            (c2, EVAL_RUN/"BoxPR_curve.png",                 "Precision-Recall Curve"),
        ]:
            if path.exists(): col.image(str(path), caption=cap, use_container_width=True)

        c1b, c2b = st.columns(2)
        for col, path, cap in [
            (c1b, EVAL_RUN/"BoxF1_curve.png", "F1 Curve"),
            (c2b, EVAL_RUN/"BoxR_curve.png",  "Recall Curve"),
        ]:
            if path.exists(): col.image(str(path), caption=cap, use_container_width=True)

    with tab2:
        sec("Overall Metrics")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",     "76.6%")
        c2.metric("Macro F1",     "77.2%")
        c3.metric("Macro Prec",   "77.6%")
        c4.metric("Macro Recall", "78.8%")
        c1.metric("Backbone",     "DINOv2-small")
        c2.metric("Trainable",    "298K / 22.4M")
        c3.metric("LoRA rank",    "r=16  a=32")
        c4.metric("Test size",    "77 samples")

        sec("Per-class Results")
        dis_df = pd.DataFrame({
            "Disease":   ["Corn Gray leaf spot","Corn leaf blight","Corn rust leaf",
                          "Grape leaf","Grape leaf black rot"],
            "Precision": [0.375,0.905,0.800,0.909,0.889],
            "Recall":    [0.600,0.655,0.889,0.909,0.889],
            "F1-score":  [0.462,0.760,0.842,0.909,0.889],
            "Support":   [10,29,18,11,9],
        })

        fig2 = go.Figure()
        for metric, color in [("Precision","#FB923C"),("Recall","#38BDF8"),("F1-score","#4ADE80")]:
            fig2.add_trace(go.Bar(
                name=metric, x=dis_df["Disease"], y=dis_df[metric],
                marker_color=color,
                text=[f"{v:.2f}" for v in dis_df[metric]],
                textposition="outside",
                textfont=dict(family=FONT_MONO, size=9),
            ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=380, barmode="group",
                           legend=dict(bgcolor=BG1, bordercolor=GRN_DIM,
                                       font=dict(family=FONT_MONO,size=10)),
                           margin=dict(l=12,r=12,t=16,b=100),
                           yaxis_range=[0,1.18])
        fig2.update_xaxes(tickangle=-20, tickfont=dict(family=FONT_MONO,size=9))
        st.plotly_chart(fig2, use_container_width=True, config=NO_TOOLBAR)

        # Radar chart
        sec("Per-class Radar")
        fig3 = go.Figure()
        cats = ["Precision","Recall","F1-score","Precision","Recall"]
        colors = ["#4ADE80","#38BDF8","#FB923C","#C084FC","#F472B6"]
        for idx, (_, row) in enumerate(dis_df.iterrows()):
            fig3.add_trace(go.Scatterpolar(
                r=[row["Precision"],row["Recall"],row["F1-score"],row["Precision"],row["Recall"]],
                theta=cats, fill="toself", name=row["Disease"],
                line=dict(color=colors[idx], width=1.5),
                fillcolor=colors[idx].replace("#","") and f"rgba({int(colors[idx][1:3],16)},{int(colors[idx][3:5],16)},{int(colors[idx][5:7],16)},0.08)",
            ))
        fig3.update_layout(
            paper_bgcolor=BG1, plot_bgcolor=BG0,
            font=dict(color="#8FA89A", family=FONT_MONO, size=10),
            polar=dict(
                bgcolor=BG1,
                radialaxis=dict(visible=True, range=[0,1], gridcolor=GRID,
                                tickfont=dict(family=FONT_MONO,size=8)),
                angularaxis=dict(gridcolor=GRID,
                                 tickfont=dict(family=FONT_MONO,size=9)),
            ),
            height=420,
            legend=dict(bgcolor=BG1, bordercolor=GRN_DIM,
                        font=dict(family=FONT_MONO,size=10)),
            margin=dict(l=20,r=20,t=20,b=20),
        )
        st.plotly_chart(fig3, use_container_width=True, config=NO_TOOLBAR)

        # Confusion matrix heatmap
        sec("Confusion Matrix")
        cm = np.array([
            [6,2,2,0,0],
            [8,19,2,0,0],
            [2,0,16,0,0],
            [0,0,0,10,1],
            [0,1,0,0,8],
        ])
        labels = ["Corn Gray<br>leaf spot","Corn leaf<br>blight","Corn rust<br>leaf",
                  "Grape leaf","Grape leaf<br>black rot"]
        fig4 = px.imshow(cm, x=labels, y=labels,
                         color_continuous_scale=[[0,BG2],[0.4,"#1A3A28"],[1,GRN]],
                         text_auto=True, aspect="auto")
        fig4.update_layout(paper_bgcolor=BG1, plot_bgcolor=BG0,
                           font=dict(color="#8FA89A", family=FONT_MONO, size=10),
                           height=400, margin=dict(t=16,b=16,l=16,r=16),
                           coloraxis_showscale=False)
        fig4.update_xaxes(title="Predicted", linecolor=GRN_DIM,
                          tickfont=dict(family=FONT_MONO,size=9))
        fig4.update_yaxes(title="True", linecolor=GRN_DIM,
                          tickfont=dict(family=FONT_MONO,size=9))
        fig4.update_traces(textfont=dict(family=FONT_MONO, size=12))
        st.plotly_chart(fig4, use_container_width=True, config=NO_TOOLBAR)

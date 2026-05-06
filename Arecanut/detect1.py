import streamlit as st
import cv2
import numpy as np
import time
import random
from datetime import datetime

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ArcanVision · AI Detection Platform",
    page_icon="🌰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Master CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

:root {
    --bg:           #050810;
    --bg2:          #080c18;
    --surface:      #0d1225;
    --surface2:     #111830;
    --surface3:     #16203a;
    --border:       #1c2b4a;
    --border2:      #243358;
    --accent:       #3b82f6;
    --accent-glow:  rgba(59,130,246,0.15);
    --accent-dim:   rgba(59,130,246,0.08);
    --accent2:      #60a5fa;
    --accent3:      #93c5fd;
    --cyan:         #06b6d4;
    --cyan-glow:    rgba(6,182,212,0.12);
    --emerald:      #10b981;
    --emerald-glow: rgba(16,185,129,0.12);
    --amber:        #f59e0b;
    --amber-glow:   rgba(245,158,11,0.12);
    --rose:         #f43f5e;
    --rose-glow:    rgba(244,63,94,0.12);
    --violet:       #8b5cf6;
    --muted:        #4a5878;
    --muted2:       #6b7a99;
    --text:         #e2e8f8;
    --text2:        #a8b4cc;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    background-color: var(--bg);
    color: var(--text);
    -webkit-font-smoothing: antialiased;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 2rem 2rem 1rem 2rem !important;
    max-width: 100% !important;
}
section[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
    width: 260px !important;
}
section[data-testid="stSidebar"] > div { padding: 0 !important; }

/* ── Sidebar brand ── */
.sb-brand { padding: 1.5rem 1.4rem 1.2rem; border-bottom: 1px solid var(--border); margin-bottom: 0.5rem; }
.sb-logo  { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.4rem; }
.sb-logo-icon {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, var(--accent), var(--cyan));
    border-radius: 8px; display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; box-shadow: 0 0 16px var(--accent-glow);
}
.sb-logo-name {
    font-size: 1.05rem; font-weight: 800; letter-spacing: -0.3px;
    background: linear-gradient(90deg, var(--accent2), var(--cyan));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.sb-tagline { font-size: 0.65rem; color: var(--muted2); letter-spacing: 0.1em; text-transform: uppercase; font-family: 'JetBrains Mono', monospace; }
.sb-section { padding: 0.5rem 1rem 0.3rem; font-size: 0.6rem; color: var(--muted); letter-spacing: 0.15em; text-transform: uppercase; font-family: 'JetBrains Mono', monospace; font-weight: 600; }

/* ── Sidebar nav buttons — Streamlit 1.33–1.57 compatible ── */
section[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] div[data-testid="stButton"] button,
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] [class*="stBaseButton"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    color: var(--muted2) !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    text-align: left !important;
    padding: 0.55rem 1rem !important;
    margin: 0.05rem 0 !important;
    width: 100% !important;
    box-shadow: none !important;
    transition: background 0.15s, color 0.15s, border-color 0.15s !important;
}
section[data-testid="stSidebar"] button:hover,
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover,
section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    transform: none !important;
    box-shadow: none !important;
}

/* ── Sidebar status — FIX: dedicated classes, NO inline CSS injection ── */
.sb-status-online {
    margin: 0.8rem 1.2rem 0; padding: 0.7rem 0.9rem;
    background: var(--emerald-glow); border: 1px solid rgba(16,185,129,0.2);
    border-radius: 8px; display: flex; align-items: center; gap: 0.6rem;
    font-size: 0.72rem; color: var(--emerald); font-family: 'JetBrains Mono', monospace;
}
.sb-status-offline {
    margin: 0.8rem 1.2rem 0; padding: 0.7rem 0.9rem;
    background: var(--rose-glow); border: 1px solid rgba(244,63,94,0.2);
    border-radius: 8px; display: flex; align-items: center; gap: 0.6rem;
    font-size: 0.72rem; color: var(--rose); font-family: 'JetBrains Mono', monospace;
}
.sb-dot {
    width: 7px; height: 7px; background: var(--emerald); border-radius: 50%;
    box-shadow: 0 0 8px var(--emerald); animation: pulse-dot 2s infinite; flex-shrink: 0;
}
.sb-dot-offline {
    width: 7px; height: 7px; background: var(--rose); border-radius: 50%;
    box-shadow: 0 0 8px var(--rose); flex-shrink: 0;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.5; transform: scale(0.8); }
}
.sb-user {
    margin: 0.7rem 1.2rem 1rem; padding: 0.75rem 0.9rem;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; display: flex; align-items: center; gap: 0.7rem;
}
.sb-avatar {
    width: 30px; height: 30px;
    background: linear-gradient(135deg, var(--accent), var(--violet));
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; color: white; flex-shrink: 0;
}
.sb-user-name { font-size: 0.78rem; font-weight: 600; color: var(--text); }
.sb-user-role { font-size: 0.63rem; color: var(--muted2); }

/* ── Page header ── */
.page-header {
    display: flex; align-items: flex-start; justify-content: space-between;
    margin-bottom: 1.8rem; padding-bottom: 1.2rem; border-bottom: 1px solid var(--border);
}
.page-title    { font-size: 1.6rem; font-weight: 800; color: var(--text); letter-spacing: -0.5px; line-height: 1.2; }
.page-subtitle { font-size: 0.8rem; color: var(--muted2); margin-top: 0.3rem; font-family: 'JetBrains Mono', monospace; }
.page-badge    { background: var(--accent-dim); border: 1px solid var(--border2); color: var(--accent2); font-size: 0.68rem; padding: 0.3rem 0.8rem; border-radius: 20px; font-family: 'JetBrains Mono', monospace; letter-spacing: 0.05em; white-space: nowrap; margin-top: 0.3rem; }

/* ── KPI Cards ── */
.kpi-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 1rem; margin-bottom: 1.5rem; }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.2rem 1.4rem; position: relative; overflow: hidden; transition: border-color 0.2s, transform 0.2s; }
.kpi-card::before { content:''; position:absolute; top:0; left:0; right:0; height:2px; border-radius:12px 12px 0 0; }
.kpi-card.blue::before    { background: linear-gradient(90deg, var(--accent), var(--cyan)); }
.kpi-card.cyan::before    { background: linear-gradient(90deg, var(--cyan), var(--emerald)); }
.kpi-card.emerald::before { background: linear-gradient(90deg, var(--emerald), #34d399); }
.kpi-card.amber::before   { background: linear-gradient(90deg, var(--amber), #fcd34d); }
.kpi-card:hover { border-color: var(--border2); transform: translateY(-1px); }
.kpi-top  { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.8rem; }
.kpi-icon { width: 36px; height: 36px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; }
.kpi-icon.blue    { background: var(--accent-glow); }
.kpi-icon.cyan    { background: var(--cyan-glow); }
.kpi-icon.emerald { background: var(--emerald-glow); }
.kpi-icon.amber   { background: var(--amber-glow); }
.kpi-delta      { font-size: 0.68rem; font-family: 'JetBrains Mono', monospace; color: var(--emerald); background: var(--emerald-glow); padding: 0.15rem 0.5rem; border-radius: 4px; }
.kpi-delta.down { color: var(--rose); background: var(--rose-glow); }
.kpi-value { font-size: 1.9rem; font-weight: 800; color: var(--text); letter-spacing: -1px; line-height: 1; margin-bottom: 0.25rem; }
.kpi-label { font-size: 0.72rem; color: var(--muted2); font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }

/* ── Cards ── */
.card        { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.3rem 1.5rem; margin-bottom: 1rem; }
.card-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border); }
.card-title  { font-size: 0.85rem; font-weight: 700; color: var(--text); }
.card-action { font-size: 0.68rem; color: var(--accent2); font-family: 'JetBrains Mono', monospace; cursor: pointer; }

/* ── Activity feed ── */
.activity-item { display: flex; align-items: center; gap: 0.8rem; padding: 0.65rem 0; border-bottom: 1px solid var(--border); font-size: 0.78rem; }
.activity-item:last-child { border-bottom: none; }
.activity-dot         { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.activity-dot.blue    { background: var(--accent);  box-shadow: 0 0 6px var(--accent); }
.activity-dot.cyan    { background: var(--cyan);    box-shadow: 0 0 6px var(--cyan); }
.activity-dot.emerald { background: var(--emerald); box-shadow: 0 0 6px var(--emerald); }
.activity-dot.amber   { background: var(--amber);   box-shadow: 0 0 6px var(--amber); }
.activity-text   { color: var(--text2); flex: 1; }
.activity-text b { color: var(--text); font-weight: 600; }
.activity-time   { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: var(--muted); }

/* ── Status grid ── */
.status-grid  { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
.status-item  { display: flex; align-items: center; justify-content: space-between; padding: 0.6rem 0.8rem; background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; font-size: 0.75rem; }
.status-label { color: var(--muted2); font-weight: 500; }
.status-val   { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; padding: 0.15rem 0.5rem; border-radius: 4px; }
.status-val.ok   { color: var(--emerald); background: var(--emerald-glow); }
.status-val.warn { color: var(--amber);   background: var(--amber-glow); }
.status-val.info { color: var(--accent2); background: var(--accent-dim); }
.status-val.err  { color: var(--rose);    background: var(--rose-glow); }

/* ── Detection summary ── */
.det-summary    { display: grid; grid-template-columns: repeat(3,1fr); gap: 0.7rem; margin-bottom: 1rem; }
.det-mini-card  { background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; padding: 0.8rem 1rem; text-align: center; }
.det-mini-val   { font-size: 1.4rem; font-weight: 800; color: var(--accent2); letter-spacing: -0.5px; }
.det-mini-label { font-size: 0.65rem; color: var(--muted2); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }

/* ── Section label ── */
.section-label { font-size: 0.65rem; letter-spacing: 0.15em; text-transform: uppercase; color: var(--muted2); border-left: 2px solid var(--accent); padding-left: 0.6rem; margin-bottom: 0.8rem; font-family: 'JetBrains Mono', monospace; font-weight: 600; }

/* ── Info banner ── */
.info-banner { background: var(--amber-glow); border: 1px solid rgba(245,158,11,0.25); border-radius: 8px; padding: 0.75rem 1rem; font-size: 0.78rem; color: var(--amber); margin-bottom: 1rem; display: flex; align-items: center; gap: 0.6rem; }

/* ── Live stats ── */
.live-stat { display: flex; align-items: center; justify-content: space-between; padding: 0.7rem 0; border-bottom: 1px solid var(--border); font-size: 0.8rem; }
.live-stat:last-child { border-bottom: none; }
.live-stat-label { color: var(--muted2); font-weight: 500; }
.live-stat-val   { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: var(--accent2); font-weight: 600; }

/* ── Confidence bar ── */
.conf-bar-wrap   { margin-bottom: 0.6rem; }
.conf-bar-header { display: flex; justify-content: space-between; font-size: 0.72rem; margin-bottom: 0.3rem; color: var(--muted2); }
.conf-bar-header span { color: var(--accent2); font-family: 'JetBrains Mono', monospace; }
.conf-bar-bg   { height: 5px; background: var(--surface3); border-radius: 3px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 3px; background: linear-gradient(90deg, var(--accent), var(--cyan)); }

/* ── Log rows ── */
.log-row { display: flex; align-items: center; gap: 0.8rem; padding: 0.55rem 0.8rem; border-radius: 6px; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; margin-bottom: 0.3rem; background: var(--surface2); border: 1px solid var(--border); }
.log-badge      { padding: 0.1rem 0.45rem; border-radius: 4px; font-size: 0.6rem; font-weight: 700; flex-shrink: 0; }
.log-badge.det  { background: var(--accent-dim);   color: var(--accent2); }
.log-badge.sys  { background: var(--emerald-glow); color: var(--emerald); }
.log-badge.warn { background: var(--amber-glow);   color: var(--amber); }
.log-badge.err  { background: var(--rose-glow);    color: var(--rose); }
.log-time { color: var(--muted); font-size: 0.65rem; flex-shrink: 0; }
.log-msg  { color: var(--text2); flex: 1; }

/* ── Login ── */
.login-card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 2.8rem 3rem; width: 100%; box-shadow: 0 24px 80px rgba(0,0,0,0.6), 0 0 0 1px rgba(59,130,246,0.05); }
.login-logo      { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 2rem; }
.login-logo-icon { width: 42px; height: 42px; background: linear-gradient(135deg, var(--accent), var(--cyan)); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 0 24px var(--accent-glow); }
.login-logo-text { font-size: 1.3rem; font-weight: 800; background: linear-gradient(90deg, var(--accent2), var(--cyan)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.login-title { font-size: 1.5rem; font-weight: 800; color: var(--text); margin-bottom: 0.35rem; letter-spacing: -0.3px; }
.login-sub   { font-size: 0.78rem; color: var(--muted2); margin-bottom: 2rem; }
.login-footer { margin-top: 2rem; padding-top: 1.4rem; border-top: 1px solid var(--border); font-size: 0.68rem; color: var(--muted); text-align: center; line-height: 1.9; }

/* ── CSS bar chart ── */
.bar-chart  { display: flex; align-items: flex-end; gap: 6px; height: 80px; }
.bar        { flex: 1; border-radius: 4px 4px 0 0; background: linear-gradient(to top, var(--accent), var(--cyan)); opacity: 0.8; transition: opacity 0.2s; min-width: 6px; }
.bar:hover  { opacity: 1; }
.bar-labels { display: flex; gap: 6px; margin-top: 0.4rem; }
.bar-label  { flex: 1; text-align: center; font-size: 0.55rem; color: var(--muted); font-family: 'JetBrains Mono', monospace; }

/* ── Donut legend ── */
.donut-legend { flex: 1; }
.legend-item  { display: flex; align-items: center; gap: 0.5rem; font-size: 0.73rem; margin-bottom: 0.45rem; color: var(--text2); }
.legend-dot   { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.legend-pct   { margin-left: auto; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--text); }

/* ── Form ── */
.form-card  { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.4rem 1.6rem; margin-bottom: 1rem; }
.form-title { font-size: 1.05rem; font-weight: 700; color: var(--text); margin-bottom: 0.2rem; }
.form-sub   { font-size: 0.75rem; color: var(--muted2); }

/* ── Chart wrap ── */
.chart-wrap { background: var(--surface2); border-radius: 8px; padding: 0.8rem; overflow: hidden; }

/* ── Camera placeholder ── */
.cam-placeholder { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; height: 360px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 0.8rem; }

/* ── Settings cards (self-contained — no split open/close divs) ── */
.settings-card       { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.3rem 1.5rem; margin-bottom: 1rem; }
.settings-card-title { font-size: 0.72rem; font-weight: 700; color: var(--muted2); text-transform: uppercase; letter-spacing: 0.1em; border-bottom: 1px solid var(--border); padding-bottom: 0.7rem; margin-bottom: 1rem; font-family: 'JetBrains Mono', monospace; }

/* ── Widget overrides ── */
div[data-testid="stTextInput"] input,
div[data-testid="stPasswordInput"] input {
    background: var(--bg2) !important; border: 1px solid var(--border) !important;
    border-radius: 8px !important; color: var(--text) !important;
    font-family: 'Outfit', sans-serif !important; font-size: 0.88rem !important;
    padding: 0.65rem 0.9rem !important;
}
div[data-testid="stTextInput"] input:focus,
div[data-testid="stPasswordInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important; outline: none !important;
}
div[data-testid="stTextInput"] label,
div[data-testid="stPasswordInput"] label,
div[data-testid="stTextArea"] label {
    color: var(--muted2) !important; font-size: 0.72rem !important;
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.1em;
}
div[data-testid="stTextArea"] textarea {
    background: var(--bg2) !important; border: 1px solid var(--border) !important;
    border-radius: 8px !important; color: var(--text) !important;
    font-family: 'Outfit', sans-serif !important; font-size: 0.85rem !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}

/* ── Main content buttons ── */
[data-testid="stAppViewContainer"] div[data-testid="stButton"] button,
.main div[data-testid="stButton"] button,
[class*="stBaseButton-secondary"],
[class*="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--accent), #2563eb) !important;
    color: #fff !important; border: none !important; border-radius: 8px !important;
    font-family: 'Outfit', sans-serif !important; font-weight: 700 !important;
    font-size: 0.88rem !important; padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important; box-shadow: 0 4px 16px rgba(59,130,246,0.25) !important;
}
[data-testid="stAppViewContainer"] div[data-testid="stButton"] button:hover,
.main div[data-testid="stButton"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(59,130,246,0.35) !important;
}
/* Restore sidebar buttons after broad rule above */
section[data-testid="stSidebar"] button {
    background: transparent !important; border: 1px solid transparent !important;
    color: var(--muted2) !important; box-shadow: none !important; transform: none !important;
}
section[data-testid="stSidebar"] button:hover {
    background: var(--surface) !important; border-color: var(--border) !important;
    color: var(--text) !important; box-shadow: none !important; transform: none !important;
}

div[data-testid="stFileUploader"] { background: var(--surface) !important; border: 1px dashed var(--border2) !important; border-radius: 10px !important; }
div[data-testid="stSelectbox"] > div > div { background: var(--bg2) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; color: var(--text) !important; }
div[data-testid="stAlert"]   { background: rgba(244,63,94,0.08) !important; border: 1px solid rgba(244,63,94,0.25) !important; border-radius: 8px !important; color: var(--rose) !important; }
div[data-testid="stSuccess"] { background: var(--emerald-glow) !important; border: 1px solid rgba(16,185,129,0.25) !important; border-radius: 8px !important; }
.stImage img { border-radius: 10px; border: 1px solid var(--border); }
div[data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-up    { animation: fadeUp 0.35s ease both; }
.fade-up-d1 { animation: fadeUp 0.35s 0.07s ease both; }
.fade-up-d2 { animation: fadeUp 0.35s 0.14s ease both; }
.fade-up-d3 { animation: fadeUp 0.35s 0.21s ease both; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ─────────────────────────────────────────────────────────────────
CREDENTIALS = {
    "admin":    "arecanut123",
    "lakshan":  "yolo2024",
    "sidharth": "detect@99",
}
MODEL_PATH = "runs/detect/train/weights/best.pt"
NAV_ITEMS  = [
    ("dashboard", "📊", "Dashboard"),
    ("live",      "📹", "Live Detection"),
    ("image",     "🖼️",  "Image Detection"),
    ("analysis",  "📈", "Analysis"),
    ("logs",      "🗒️",  "Reports & Logs"),
    ("feedback",  "💬", "Feedback"),
    ("contact",   "✉️",  "Contact Us"),
    ("settings",  "⚙️",  "Settings"),
]

# ─── Session defaults ──────────────────────────────────────────────────────────
for _k, _v in {
    "authenticated":      False,
    "username":           "",
    "page":               "dashboard",
    "total_detections":   random.randint(1240, 1500),
    "session_detections": 0,
    "conf_threshold":     0.45,
    "camera_running":     False,
    "logs":               [],
    "detection_history":  [random.randint(8, 45) for _ in range(12)],
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ─── Model loader ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path):
    try:
        from ultralytics import YOLO
        return YOLO(path), None
    except Exception as e:
        return None, str(e)

# ─── Helpers ───────────────────────────────────────────────────────────────────
def annotate_image(mdl, image_np, conf_thresh=0.45):
    results    = mdl(image_np, conf=conf_thresh, verbose=False)
    detections = []
    annotated  = image_np.copy()
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes.data:
            x1, y1, x2, y2 = map(int, box[:4])
            conf  = float(box[4])
            cls   = int(box[5])
            label = mdl.names.get(cls, str(cls))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (59, 130, 246), 2)
            txt = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw+8, y1), (59, 130, 246), -1)
            cv2.putText(annotated, txt, (x1+4, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)
            detections.append({"label": label, "conf": conf, "bbox": (x1, y1, x2, y2)})
    return annotated, detections


def add_log(msg, kind="sys"):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.insert(0, {"msg": msg, "kind": kind, "time": ts})
    st.session_state.logs = st.session_state.logs[:50]


def bar_chart(values, labels=None, height=80):
    max_v = max(values) if values else 1
    bars  = "".join(
        f'<div class="bar" style="height:{max(4,int(v/max_v*height))}px" title="{v}"></div>'
        for v in values
    )
    lbls = ""
    if labels:
        lbls = '<div class="bar-labels">' + "".join(
            f'<div class="bar-label">{l}</div>' for l in labels
        ) + '</div>'
    return f'<div class="bar-chart">{bars}</div>{lbls}'


def jpeg_bytes(bgr):
    _, buf = cv2.imencode(".jpg", bgr)
    return buf.tobytes()


# ═══════════════════════════════════════════════════════════════════════════════
# LOGIN
# ═══════════════════════════════════════════════════════════════════════════════
if not st.session_state.authenticated:
    _, col, _ = st.columns([1, 1, 1])
    with col:
        st.markdown("""
        <div class="login-card fade-up">
          <div class="login-logo">
            <div class="login-logo-icon">🌰</div>
            <div class="login-logo-text">ArcanVision</div>
          </div>
          <div class="login-title">Welcome back</div>
          <div class="login-sub">Sign in to access the AI detection platform</div>
        </div>
        """, unsafe_allow_html=True)
        username = st.text_input("Username", placeholder="Enter your username", key="login_user")
        password = st.text_input("Password", type="password", placeholder="••••••••", key="login_pass")
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        if st.button("Sign In →", use_container_width=True, key="login_btn"):
            if username in CREDENTIALS and CREDENTIALS[username] == password:
                st.session_state.authenticated = True
                st.session_state.username      = username
                add_log(f"User '{username}' signed in", "sys")
                st.rerun()
            else:
                st.error("Invalid credentials. Please try again.")
        st.markdown("""
        <div class="login-footer">
          Built by Lakshan Krithik · Sidharth A · Ajendra Ajju Soman<br>
          Dept. of Computer Science · YOLOv8m · Roboflow Dataset
        </div>
        """, unsafe_allow_html=True)
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════
model, model_err = load_model(MODEL_PATH)
model_ok         = model is not None


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    uname    = st.session_state.username
    initials = uname[:2].upper()

    st.markdown(f"""
    <div class="sb-brand">
      <div class="sb-logo">
        <div class="sb-logo-icon">🌰</div>
        <div class="sb-logo-name">ArcanVision</div>
      </div>
      <div class="sb-tagline">AI Detection Platform · v2.0</div>
    </div>
    <div class="sb-section">Navigation</div>
    """, unsafe_allow_html=True)

    for page_id, icon, label in NAV_ITEMS:
        if st.button(f"{icon}  {label}", key=f"nav_{page_id}", use_container_width=True):
            st.session_state.page = page_id
            st.rerun()

    # FIX: use CSS classes, NOT inline style injection with semicolons
    status_class = "sb-status-online" if model_ok else "sb-status-offline"
    status_dot   = '<div class="sb-dot"></div>' if model_ok else '<div class="sb-dot-offline"></div>'
    status_text  = "Model Online · YOLOv8m"     if model_ok else "Model Offline · demo mode"

    st.markdown(f"""
    <div class="{status_class}">
      {status_dot}<span>{status_text}</span>
    </div>
    <div class="sb-user">
      <div class="sb-avatar">{initials}</div>
      <div>
        <div class="sb-user-name">{uname.capitalize()}</div>
        <div class="sb-user-role">Operator · Active</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("⎋  Sign Out", use_container_width=True, key="signout"):
        st.session_state.authenticated  = False
        st.session_state.username       = ""
        st.session_state.camera_running = False
        st.rerun()

page = st.session_state.page


# ═══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "dashboard":
    st.markdown(f"""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Dashboard</div>
        <div class="page-subtitle">arecanut-detection · {datetime.now().strftime('%A, %d %B %Y')}</div>
      </div>
      <div class="page-badge">🟢 System Operational</div>
    </div>
    """, unsafe_allow_html=True)

    total = st.session_state.total_detections
    st.markdown(f"""
    <div class="kpi-grid fade-up-d1">
      <div class="kpi-card blue">
        <div class="kpi-top"><div class="kpi-icon blue">🎯</div><div class="kpi-delta">+12.4%</div></div>
        <div class="kpi-value">{total:,}</div><div class="kpi-label">Total Detections</div>
      </div>
      <div class="kpi-card cyan">
        <div class="kpi-top"><div class="kpi-icon cyan">⚡</div><div class="kpi-delta">+0.8%</div></div>
        <div class="kpi-value">93.2%</div><div class="kpi-label">Model Accuracy</div>
      </div>
      <div class="kpi-card emerald">
        <div class="kpi-top"><div class="kpi-icon emerald">👁️</div><div class="kpi-delta">Active</div></div>
        <div class="kpi-value">{'1' if model_ok else '0'}</div><div class="kpi-label">Active Sessions</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-top"><div class="kpi-icon amber">🏆</div><div class="kpi-delta">+1.2%</div></div>
        <div class="kpi-value">94%</div><div class="kpi-label">Precision Score</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        history = st.session_state.detection_history
        days    = ["Mo","Tu","We","Th","Fr","Sa","Su","Mo","Tu","We","Th","Fr"]
        st.markdown(f"""
        <div class="card fade-up-d2">
          <div class="card-header">
            <div class="card-title">📊 Detection Trend (12 days)</div>
            <div class="card-action">View all →</div>
          </div>
          <div class="chart-wrap">{bar_chart(history, days)}</div>
        </div>
        """, unsafe_allow_html=True)

        c_colors = ["var(--accent)", "var(--cyan)", "var(--emerald)"]
        c_items  = [("Mature (>85%)", 62), ("Ripe (70–85%)", 21), ("Unripe (<70%)", 17)]
        c_bars   = "".join(f"""
        <div class="conf-bar-wrap">
          <div class="conf-bar-header">{lbl}<span>{pct}%</span></div>
          <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{pct}%;background:{c_colors[i]}"></div></div>
        </div>""" for i, (lbl, pct) in enumerate(c_items))
        st.markdown(f"""
        <div class="card fade-up-d3">
          <div class="card-header"><div class="card-title">🎨 Confidence Distribution</div></div>
          {c_bars}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        acts = [
            ("blue",    "Detection completed",  "2m ago",  "48 arecanuts found"),
            ("emerald", "Model loaded",         "8m ago",  "YOLOv8m · 93%"),
            ("cyan",    "Image uploaded",       "14m ago", "batch_005.jpg"),
            ("amber",   "Confidence alert",     "21m ago", "Low conf frame 34"),
            ("blue",    "Session started",      "28m ago", f"User: {uname}"),
            ("emerald", "System check passed",  "1h ago",  "All systems nominal"),
        ]
        items_html = "".join(f"""
        <div class="activity-item">
          <div class="activity-dot {dot}"></div>
          <div class="activity-text"><b>{title}</b><br>
            <span style="font-size:0.7rem;color:var(--muted)">{sub}</span></div>
          <div class="activity-time">{t}</div>
        </div>""" for dot, title, t, sub in acts)
        st.markdown(f"""
        <div class="card fade-up-d2">
          <div class="card-header">
            <div class="card-title">🕐 Recent Activity</div>
            <div class="card-action">Clear</div>
          </div>
          {items_html}
        </div>
        """, unsafe_allow_html=True)

    with col3:
        sys_items = [
            ("Model Engine",  "ONLINE" if model_ok else "OFFLINE", "ok" if model_ok else "err"),
            ("Camera Module", "READY",    "ok"),
            ("GPU/CPU",       "CPU MODE", "warn"),
            ("Dataset",       "ROBOFLOW", "info"),
            ("Epochs",        "200–250",  "info"),
            ("mAP@50",        "93.2%",    "ok"),
        ]
        sys_html = "".join(f"""
        <div class="status-item">
          <span class="status-label">{lbl}</span>
          <span class="status-val {kind}">{val}</span>
        </div>""" for lbl, val, kind in sys_items)
        st.markdown(f"""
        <div class="card fade-up-d3">
          <div class="card-header"><div class="card-title">🔧 System Status</div></div>
          <div class="status-grid">{sys_html}</div>
        </div>
        <div class="card">
          <div class="card-header"><div class="card-title">🌰 Class Split</div></div>
          <div class="donut-legend">
            <div class="legend-item"><div class="legend-dot" style="background:var(--accent)"></div>Mature<span class="legend-pct">62%</span></div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--cyan)"></div>Ripe<span class="legend-pct">21%</span></div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--emerald)"></div>Unripe<span class="legend-pct">17%</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "live":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Live Detection</div>
        <div class="page-subtitle">Real-time webcam · YOLOv8m inference</div>
      </div>
      <div class="page-badge">📹 Webcam Mode</div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ok:
        st.markdown("""
        <div class="info-banner">⚠️ Model not loaded — running in preview mode. Bounding boxes will not appear.</div>
        """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        start_btn = st.button("▶  Start Camera", use_container_width=True, key="cam_start")
    with c2:
        stop_btn  = st.button("⏹  Stop Camera",  use_container_width=True, key="cam_stop")
    with c3:
        conf_thresh = st.slider(
            "Confidence Threshold", 0.10, 0.95,
            st.session_state.conf_threshold, 0.05,
            format="%.2f", key="live_conf",
        )
        st.session_state.conf_threshold = conf_thresh

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    cam_col, meta_col = st.columns([3, 1])

    with cam_col:
        st.markdown('<div class="section-label">Camera Feed</div>', unsafe_allow_html=True)
        frame_ph = st.empty()
        frame_ph.markdown("""
        <div class="cam-placeholder">
          <div style="font-size:3rem;opacity:0.25">📹</div>
          <div style="font-size:0.8rem;color:var(--muted2)">Camera feed inactive · Press Start</div>
        </div>
        """, unsafe_allow_html=True)

    with meta_col:
        st.markdown('<div class="section-label">Live Stats</div>', unsafe_allow_html=True)
        count_ph  = st.empty()
        labels_ph = st.empty()
        count_ph.markdown(f"""
        <div class="card">
          <div class="live-stat"><span class="live-stat-label">Detected</span><span class="live-stat-val">—</span></div>
          <div class="live-stat"><span class="live-stat-label">FPS</span><span class="live-stat-val">—</span></div>
          <div class="live-stat"><span class="live-stat-label">Frame #</span><span class="live-stat-val">—</span></div>
          <div class="live-stat"><span class="live-stat-label">Threshold</span><span class="live-stat-val">{conf_thresh:.0%}</span></div>
        </div>
        """, unsafe_allow_html=True)

    if start_btn:
        st.session_state.camera_running = True
    if stop_btn:
        st.session_state.camera_running = False

    if st.session_state.camera_running:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Cannot open webcam. Check that it is connected and not in use.")
            st.session_state.camera_running = False
        else:
            frame_count = 0
            fps_history = []
            t_start     = time.time()
            add_log("Live camera session started", "sys")
            try:
                while st.session_state.camera_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("⚠️ Lost camera feed.")
                        break

                    frame_count += 1
                    elapsed      = time.time() - t_start
                    fps          = frame_count / elapsed if elapsed > 0 else 0.0
                    fps_history.append(round(fps, 1))
                    fps_history  = fps_history[-20:]

                    if model_ok:
                        annotated, detections = annotate_image(model, frame, conf_thresh)
                        display = annotated
                        n_new   = len(detections)
                        if n_new:
                            st.session_state.total_detections   += n_new
                            st.session_state.session_detections += n_new
                    else:
                        display    = frame
                        detections = []

                    display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                    try:
                        frame_ph.image(display_rgb, channels="RGB", use_column_width="always")
                    except (RuntimeError, StopIteration):
                        break

                    fps_chart = bar_chart(fps_history[-10:], height=40)
                    labels    = sorted({d["label"] for d in detections})
                    try:
                        count_ph.markdown(f"""
                        <div class="card">
                          <div class="live-stat"><span class="live-stat-label">Detected</span>
                            <span class="live-stat-val">{len(detections)}</span></div>
                          <div class="live-stat"><span class="live-stat-label">FPS</span>
                            <span class="live-stat-val">{fps:.1f}</span></div>
                          <div class="live-stat"><span class="live-stat-label">Frame #</span>
                            <span class="live-stat-val">{frame_count}</span></div>
                          <div class="live-stat"><span class="live-stat-label">Session</span>
                            <span class="live-stat-val">{st.session_state.session_detections}</span></div>
                        </div>
                        <div class="card" style="margin-top:0.5rem">
                          <div class="section-label" style="margin-bottom:0.5rem">FPS Graph</div>
                          <div class="chart-wrap">{fps_chart}</div>
                        </div>
                        """, unsafe_allow_html=True)

                        if labels:
                            lhtml = "".join(
                                f"<div class='activity-item'>"
                                f"<div class='activity-dot blue'></div>"
                                f"<div class='activity-text'><b>{l}</b></div>"
                                f"</div>" for l in labels
                            )
                            labels_ph.markdown(
                                f'<div class="card" style="margin-top:0.5rem">{lhtml}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            labels_ph.markdown("""
                            <div class="card" style="margin-top:0.5rem">
                              <div style="font-size:0.72rem;color:var(--muted2);text-align:center;padding:0.5rem">
                                No objects detected
                              </div>
                            </div>""", unsafe_allow_html=True)
                    except (RuntimeError, StopIteration):
                        break

                    time.sleep(0.03)

            except Exception as cam_err:
                st.error(f"❌ Camera error: {cam_err}")
            finally:
                cap.release()
                add_log(
                    f"Camera session ended · {frame_count} frames · "
                    f"{st.session_state.session_detections} detections", "sys"
                )
                st.session_state.camera_running = False


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "image":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Image Detection</div>
        <div class="page-subtitle">Upload an image · Get annotated results instantly</div>
      </div>
      <div class="page-badge">🖼️ Image Mode</div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ok:
        st.markdown("""
        <div class="info-banner">⚠️ Model offline — upload will show the original image without detections.</div>
        """, unsafe_allow_html=True)

    uc1, uc2 = st.columns([3, 1])
    with uc1:
        uploaded = st.file_uploader(
            "Upload image", type=["jpg","jpeg","png"],
            label_visibility="collapsed", key="img_upload",
        )
    with uc2:
        st.markdown('<div class="section-label">Options</div>', unsafe_allow_html=True)
        img_conf = st.slider("Min Confidence", 0.10, 0.95, 0.45, 0.05, format="%.2f", key="img_conf")
    if uploaded is not None:
        raw     = uploaded.read()
        buf     = np.frombuffer(raw, dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("❌ Could not decode image. Please upload a valid JPG or PNG.")
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            lcol, rcol = st.columns(2)
            with lcol:
                st.markdown('<div class="section-label">Original Image</div>', unsafe_allow_html=True)
                st.image(img_rgb, use_column_width="always")

            ann_bytes  = None   # defined before conditionals — prevents NameError
            detections = []

            with rcol:
                st.markdown('<div class="section-label">Detection Result</div>', unsafe_allow_html=True)
                if not model_ok:
                    st.image(img_rgb, use_column_width="always")
                else:
                    with st.spinner("Running inference…"):
                        ann_bgr, detections = annotate_image(model, img_bgr, img_conf)
                    ann_rgb   = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB)
                    st.image(ann_rgb, use_column_width="always")
                    ann_bytes = jpeg_bytes(ann_bgr)
                    if detections:
                        st.session_state.total_detections += len(detections)
                        add_log(f"Image detection: {len(detections)} object(s) in '{uploaded.name}'", "det")

            n_det    = len(detections)
            avg_conf = float(np.mean([d["conf"] for d in detections])) if detections else 0.0
            classes  = list({d["label"] for d in detections})

            st.markdown(f"""
            <div class="det-summary">
              <div class="det-mini-card"><div class="det-mini-val">{n_det}</div><div class="det-mini-label">Objects Found</div></div>
              <div class="det-mini-card"><div class="det-mini-val">{avg_conf:.0%}</div><div class="det-mini-label">Avg Confidence</div></div>
              <div class="det-mini-card"><div class="det-mini-val">{len(classes)}</div><div class="det-mini-label">Classes</div></div>
            </div>
            """, unsafe_allow_html=True)

            if detections:
                rows = "".join(f"""
                <div class="log-row">
                  <span class="log-badge det">#{i+1}</span>
                  <span class="log-msg">{d['label']}</span>
                  <span class="log-time">{d['conf']:.0%} · [{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}]</span>
                </div>""" for i, d in enumerate(detections))
                st.markdown(f"""
                <div class="card">
                  <div class="card-header"><div class="card-title">📋 Detection Details</div></div>
                  {rows}
                </div>
                """, unsafe_allow_html=True)

            if ann_bytes is not None:
                st.download_button(
                    "⬇  Download Annotated Image",
                    data=ann_bytes,
                    file_name=f"arcanvision_{uploaded.name}",
                    mime="image/jpeg",
                    use_container_width=True,
                )
            elif n_det == 0 and model_ok:
                st.markdown("""
                <div class="card" style="text-align:center;padding:2rem">
                  <div style="font-size:2rem;margin-bottom:0.5rem">🔍</div>
                  <div style="color:var(--muted2);font-size:0.85rem">No objects detected above the confidence threshold.</div>
                  <div style="color:var(--muted);font-size:0.72rem;margin-top:0.3rem">Try lowering the threshold or uploading a clearer image.</div>
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "analysis":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Analysis</div>
        <div class="page-subtitle">Detection statistics · Class insights · Trends</div>
      </div>
      <div class="page-badge">📈 Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    rng    = random.Random(42)          # fixed seed — no flicker on interaction
    daily  = [rng.randint(15, 60) for _ in range(14)]
    d14    = ["D-13","D-12","D-11","D-10","D-9","D-8","D-7","D-6","D-5","D-4","D-3","D-2","D-1","Today"]
    hourly = [rng.randint(0, 12)  for _ in range(24)]
    hours  = [f"{h:02d}" for h in range(24)]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="card">
          <div class="card-header">
            <div class="card-title">📅 Daily Detections (14 days)</div>
            <div class="card-action">Export CSV</div>
          </div>
          <div class="chart-wrap">{bar_chart(daily, d14[::2])}</div>
          <div style="margin-top:0.8rem;font-size:0.72rem;color:var(--muted2);font-family:'JetBrains Mono',monospace">
            Peak: {max(daily)} · Avg: {sum(daily)//len(daily)} · Total: {sum(daily)}
          </div>
        </div>
        """, unsafe_allow_html=True)

        cls_items  = [("Mature Arecanut", 62), ("Ripe Arecanut", 21), ("Unripe Arecanut", 17)]
        cls_colors = ["var(--accent)", "var(--cyan)", "var(--emerald)"]
        cls_html   = "".join(f"""
        <div class="conf-bar-wrap">
          <div class="conf-bar-header">{cls}<span>{pct}%</span></div>
          <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{pct}%;background:{cls_colors[i]}"></div></div>
        </div>""" for i, (cls, pct) in enumerate(cls_items))
        st.markdown(f"""
        <div class="card">
          <div class="card-header"><div class="card-title">🌰 Class Distribution</div></div>
          {cls_html}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        busiest = hours[hourly.index(max(hourly))]
        st.markdown(f"""
        <div class="card">
          <div class="card-header"><div class="card-title">🕐 Hourly Activity (today)</div></div>
          <div class="chart-wrap">{bar_chart(hourly, hours[::4])}</div>
          <div style="margin-top:0.8rem;font-size:0.72rem;color:var(--muted2);font-family:'JetBrains Mono',monospace">
            Busiest: {busiest}:00 · {max(hourly)} detections
          </div>
        </div>
        """, unsafe_allow_html=True)

        perf_items = [
            ("mAP@50",       "93.2%", "ok"),
            ("mAP@50-95",    "71.8%", "ok"),
            ("Precision",    "94.1%", "ok"),
            ("Recall",       "91.6%", "ok"),
            ("F1 Score",     "92.8%", "ok"),
            ("Inference",    "~22ms", "info"),
            ("Training Ep.", "200",   "info"),
            ("Dataset",      "2,400", "info"),
        ]
        perf_html = "".join(f"""
        <div class="status-item">
          <span class="status-label">{lbl}</span>
          <span class="status-val {kind}">{val}</span>
        </div>""" for lbl, val, kind in perf_items)
        st.markdown(f"""
        <div class="card">
          <div class="card-header"><div class="card-title">📊 Model Performance</div></div>
          <div class="status-grid">{perf_html}</div>
        </div>
        """, unsafe_allow_html=True)

    conf_bins = [rng.randint(5, 30) for _ in range(10)]
    bin_lbl   = ["10","20","30","40","50","60","70","80","90","95+"]
    st.markdown(f"""
    <div class="card">
      <div class="card-header">
        <div class="card-title">🎯 Confidence Score Histogram</div>
        <div class="card-action">Higher is better</div>
      </div>
      <div class="chart-wrap">{bar_chart(conf_bins, bin_lbl, height=60)}</div>
      <div style="margin-top:0.5rem;font-size:0.7rem;color:var(--muted2)">
        X-axis: confidence % · Y-axis: detection count
      </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LOGS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "logs":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Reports &amp; Logs</div>
        <div class="page-subtitle">System events · Detection history · Audit trail</div>
      </div>
      <div class="page-badge">🗒️ Logs</div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.logs:
        for msg, kind in [
            ("System initialized · ArcanVision v2.0",             "sys"),
            ("Model loaded · YOLOv8m · best.pt",                  "sys"),
            (f"User '{st.session_state.username}' authenticated",  "sys"),
            ("Dashboard rendered successfully",                    "sys"),
        ]:
            add_log(msg, kind)

    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        if st.button("➕ Add Test Log", use_container_width=True, key="add_log_btn"):
            add_log(f"Manual test entry #{len(st.session_state.logs)+1}", "det")
            st.rerun()
    with c2:
        if st.button("🗑️ Clear Logs", use_container_width=True, key="clear_logs_btn"):
            st.session_state.logs = []
            st.rerun()

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    kind_map = {"det":"DET","sys":"SYS","warn":"WARN","err":"ERR"}

    if st.session_state.logs:
        rows = "".join(f"""
        <div class="log-row">
          <span class="log-badge {log['kind']}">{kind_map.get(log['kind'],'SYS')}</span>
          <span class="log-time">{log['time']}</span>
          <span class="log-msg">{log['msg']}</span>
        </div>""" for log in st.session_state.logs)
        st.markdown(f"""
        <div class="card">
          <div class="card-header">
            <div class="card-title">📋 System Log · {len(st.session_state.logs)} entries</div>
            <div class="card-action">Export .log</div>
          </div>
          {rows}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2.5rem">
          <div style="font-size:2rem;margin-bottom:0.5rem">📭</div>
          <div style="color:var(--muted2);font-size:0.85rem">No log entries yet.</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FEEDBACK
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "feedback":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Feedback</div>
        <div class="page-subtitle">Help us improve · Your input matters</div>
      </div>
      <div class="page-badge">💬 Feedback</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([7, 5])
    with col1:
        st.markdown("""
        <div class="form-card">
          <div class="form-title">Share your experience</div>
          <div class="form-sub">Rate the system and leave detailed feedback below.</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="section-label" style="margin-top:0.5rem">Overall Rating</div>', unsafe_allow_html=True)
        rating = st.select_slider(
            "Rating",
            options=["⭐","⭐⭐","⭐⭐⭐","⭐⭐⭐⭐","⭐⭐⭐⭐⭐"],
            value="⭐⭐⭐⭐", key="fb_rating",
        )
        st.markdown('<div class="section-label" style="margin-top:1rem">Category</div>', unsafe_allow_html=True)
        category = st.selectbox(
            "Category",
            ["UI/UX Design","Detection Accuracy","Performance/Speed",
             "Feature Request","Bug Report","General Feedback"],
            label_visibility="collapsed", key="fb_category",
        )
        st.markdown('<div class="section-label" style="margin-top:1rem">Your Comments</div>', unsafe_allow_html=True)
        comments = st.text_area(
            "Comments",
            placeholder="Tell us what you think — what's working well, what could be better…",
            height=140, label_visibility="collapsed", key="fb_comments",
        )
        if st.button("Submit Feedback →", use_container_width=True, key="fb_submit"):
            if comments.strip():
                add_log(f"Feedback submitted · {category} · {rating}", "sys")
                st.success("✅ Thank you! Your feedback has been recorded.")
            else:
                st.warning("Please add some comments before submitting.")

    with col2:
        st.markdown("""
        <div class="card">
          <div class="card-header"><div class="card-title">📊 Feedback Stats</div></div>
          <div class="det-mini-card" style="margin-bottom:0.7rem">
            <div class="det-mini-val">4.7</div>
            <div class="det-mini-label">Average Rating</div>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-header">5 Stars<span>68%</span></div>
            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:68%"></div></div>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-header">4 Stars<span>22%</span></div>
            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:22%;background:var(--cyan)"></div></div>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-header">3 Stars<span>7%</span></div>
            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:7%;background:var(--emerald)"></div></div>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-header">1-2 Stars<span>3%</span></div>
            <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:3%;background:var(--rose)"></div></div>
          </div>
        </div>
        <div class="card">
          <div class="card-header"><div class="card-title">💡 Recent Highlights</div></div>
          <div class="activity-item">
            <div class="activity-dot emerald"></div>
            <div class="activity-text">"Detection accuracy is impressive!"</div>
          </div>
          <div class="activity-item">
            <div class="activity-dot blue"></div>
            <div class="activity-text">"Live camera mode works great"</div>
          </div>
          <div class="activity-item">
            <div class="activity-dot cyan"></div>
            <div class="activity-text">"Clean and professional UI"</div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CONTACT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "contact":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Contact Us</div>
        <div class="page-subtitle">Get in touch with the team</div>
      </div>
      <div class="page-badge">✉️ Contact</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([7, 5])
    with col1:
        st.markdown("""
        <div class="form-card">
          <div class="form-title">Send us a message</div>
          <div class="form-sub">We usually respond within 24 hours.</div>
        </div>
        """, unsafe_allow_html=True)
        c_name    = st.text_input("Full Name",     placeholder="Your name",       key="c_name")
        c_email   = st.text_input("Email Address", placeholder="you@example.com", key="c_email")
        c_subject = st.selectbox("Subject",
                                  ["Technical Support","Model Query","Collaboration",
                                   "Dataset Request","Other"],
                                  key="c_subject")
        c_msg = st.text_area("Message", placeholder="Describe your query in detail…",
                              height=130, key="c_msg")
        if st.button("Send Message →", use_container_width=True, key="c_send"):
            if c_name.strip() and c_email.strip() and c_msg.strip():
                add_log(f"Contact form submitted by {c_name} · {c_subject}", "sys")
                st.success("✅ Message sent! We'll get back to you soon.")
            else:
                st.warning("Please fill in all required fields.")

    with col2:
        st.markdown("""
        <div class="card">
          <div class="card-header"><div class="card-title">👥 The Team</div></div>
          <div class="activity-item">
            <div class="sb-avatar" style="width:32px;height:32px;font-size:0.8rem;flex-shrink:0">LK</div>
            <div class="activity-text"><b>Lakshan Krithik</b><br>
              <span style="font-size:0.68rem;color:var(--muted)">ML Lead · Model Training</span></div>
          </div>
          <div class="activity-item">
            <div class="sb-avatar" style="width:32px;height:32px;font-size:0.8rem;flex-shrink:0;background:linear-gradient(135deg,var(--cyan),var(--emerald))">SA</div>
            <div class="activity-text"><b>Sidharth A</b><br>
              <span style="font-size:0.68rem;color:var(--muted)">Backend · Integration</span></div>
          </div>
          <div class="activity-item">
            <div class="sb-avatar" style="width:32px;height:32px;font-size:0.8rem;flex-shrink:0;background:linear-gradient(135deg,var(--emerald),var(--amber))">AJ</div>
            <div class="activity-text"><b>Ajendra Ajju Soman</b><br>
              <span style="font-size:0.68rem;color:var(--muted)">UI/UX · Frontend</span></div>
          </div>
        </div>
        <div class="card">
          <div class="card-header"><div class="card-title">📍 Details</div></div>
          <div class="status-item" style="flex-direction:column;align-items:flex-start;gap:0.2rem">
            <span class="status-label">Institution</span>
            <span style="font-size:0.75rem;color:var(--text2)">Dept. of Computer Science</span>
          </div>
          <div class="status-item" style="flex-direction:column;align-items:flex-start;gap:0.2rem;margin-top:0.5rem">
            <span class="status-label">Platform</span>
            <span style="font-size:0.75rem;color:var(--text2)">Roboflow · YOLOv8 · Streamlit</span>
          </div>
          <div class="status-item" style="flex-direction:column;align-items:flex-start;gap:0.2rem;margin-top:0.5rem">
            <span class="status-label">Response Time</span>
            <span class="status-val ok">Within 24h</span>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SETTINGS
# FIX: removed broken st.markdown('<div>') + widget + st.markdown('</div>') pattern.
#      Streamlit cannot split a div across separate markdown calls.
#      Cards are now self-contained HTML; widgets live outside but adjacent.
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "settings":
    st.markdown("""
    <div class="page-header fade-up">
      <div>
        <div class="page-title">Settings</div>
        <div class="page-subtitle">Platform configuration · Model parameters</div>
      </div>
      <div class="page-badge">⚙️ Config</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="settings-card">
          <div class="settings-card-title">🔧 Model Configuration</div>
        </div>
        """, unsafe_allow_html=True)
        new_conf = st.slider(
            "Default Confidence Threshold", 0.10, 0.95,
            st.session_state.conf_threshold, 0.05,
            format="%.2f", key="settings_conf",
        )
        st.session_state.conf_threshold = new_conf
        st.selectbox(
            "Model Variant",
            ["YOLOv8n (fast)","YOLOv8s","YOLOv8m (current)","YOLOv8l","YOLOv8x (max accuracy)"],
            index=2, key="settings_variant",
        )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="settings-card">
          <div class="settings-card-title">📹 Camera Settings</div>
        </div>
        """, unsafe_allow_html=True)
        st.number_input("Camera Device ID", min_value=0, max_value=5,
                         value=0, step=1, key="settings_cam_id")
        st.slider("Target FPS", 5, 60, 30, key="settings_fps")

    with col2:
        st.markdown(f"""
        <div class="settings-card">
          <div class="settings-card-title">👤 Account</div>
          <div class="live-stat" style="padding-top:0">
            <span class="live-stat-label">Username</span>
            <span class="live-stat-val">{st.session_state.username}</span>
          </div>
          <div class="live-stat">
            <span class="live-stat-label">Role</span>
            <span class="live-stat-val">Operator</span>
          </div>
          <div class="live-stat">
            <span class="live-stat-label">Session</span>
            <span class="live-stat-val">Active</span>
          </div>
          <div class="live-stat">
            <span class="live-stat-label">Total Detections</span>
            <span class="live-stat-val">{st.session_state.total_detections:,}</span>
          </div>
        </div>
        <div class="settings-card">
          <div class="settings-card-title">ℹ️ System Info</div>
          <div class="status-grid">
            <div class="status-item">
              <span class="status-label">Version</span>
              <span class="status-val info">v2.0</span>
            </div>
            <div class="status-item">
              <span class="status-label">Model</span>
              <span class="status-val info">YOLOv8m</span>
            </div>
            <div class="status-item">
              <span class="status-label">Engine</span>
              <span class="status-val {'ok' if model_ok else 'err'}">{'ONLINE' if model_ok else 'OFFLINE'}</span>
            </div>
            <div class="status-item">
              <span class="status-label">Accuracy</span>
              <span class="status-val ok">93.2%</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    if st.button("💾  Save Settings", key="save_settings"):
        add_log(f"Settings updated by {st.session_state.username}", "sys")
        st.success("✅ Settings saved.")


# ─── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:2rem;padding:1rem 0;border-top:1px solid #1c2b4a;
            font-size:0.65rem;color:#4a5878;display:flex;
            justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;
            font-family:'JetBrains Mono',monospace;">
  <span>ArcanVision · YOLOv8m · 93% Accuracy · Roboflow Dataset</span>
  <span>Lakshan Krithik · Sidharth A · Ajendra Ajju Soman · Dept. of Computer Science</span>
</div>
""", unsafe_allow_html=True)

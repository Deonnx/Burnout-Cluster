import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.tree import plot_tree


st.set_page_config(
    page_title="Burnout & Depression Classification",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "classification_data.joblib"
CSV_PATH = BASE_DIR / "hasil_klasifikasi.csv"


CUSTOM_CSS = (
    "<style>"
    ":root{"
    "--bg-main:#000000;--bg-surface:#0D0D0D;--bg-card:rgba(18,18,18,0.92);"
    "--border-subtle:rgba(255,122,0,0.22);--border-hover:rgba(255,122,0,0.65);"
    "--accent:#FF7A00;--accent-soft:rgba(255,122,0,0.14);"
    "--text-main:#F5F5F5;--text-muted:#A3A3A3;"
    "}"
    ".stApp{background-color:var(--bg-main);color:var(--text-main);}"
    "[data-testid='stHeader']{background:rgba(0,0,0,0.78);backdrop-filter:blur(8px);}"
    "section[data-testid='stSidebar']{background-color:#070707;border-right:1px solid var(--border-subtle);}"
    "section[data-testid='stSidebar'] *{color:var(--text-main);}"
    ".brand-box{padding:14px;border:1px solid var(--border-subtle);border-radius:12px;"
    "background:linear-gradient(145deg,rgba(255,122,0,0.10),rgba(13,13,13,0.95));margin-bottom:16px;}"
    ".brand-title{font-size:1.05rem;font-weight:700;color:#FFFFFF;margin:0 0 2px 0;}"
    ".brand-sub{font-size:0.78rem;color:#FF9A3C;margin:0;}"
    ".hero-card{padding:18px 22px;border:1px solid var(--border-subtle);"
    "border-left:4px solid var(--accent);border-radius:14px;"
    "background:linear-gradient(120deg,rgba(255,122,0,0.08),rgba(10,10,10,0.96));margin-bottom:18px;}"
    ".hero-title{font-size:1.55rem;font-weight:700;color:#FFFFFF;margin:0 0 4px 0;}"
    ".hero-desc{font-size:0.92rem;color:var(--text-muted);margin:0;}"
    ".accent-pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:0.75rem;"
    "font-weight:600;color:#FF9A3C;background:var(--accent-soft);"
    "border:1px solid rgba(255,122,0,0.35);margin-bottom:8px;}"
    ".kpi-card{background:var(--bg-card);border:1px solid var(--border-subtle);"
    "border-radius:12px;padding:14px 16px;transition:border-color .2s ease,transform .2s ease;}"
    ".kpi-card:hover{border-color:var(--border-hover);transform:translateY(-1px);}"
    ".kpi-label{font-size:0.78rem;text-transform:uppercase;letter-spacing:0.6px;"
    "color:var(--text-muted);margin-bottom:4px;}"
    ".kpi-value{font-size:1.55rem;font-weight:700;color:var(--accent);line-height:1.2;}"
    ".kpi-note{font-size:0.75rem;color:#808080;margin-top:3px;}"
    "div[data-baseweb='select']>div,div[data-baseweb='input']>div,div[data-baseweb='base-input']{"
    "background-color:rgba(255,255,255,0.02)!important;"
    "border:1px solid rgba(255,122,0,0.32)!important;border-radius:8px!important;color:var(--text-main)!important;}"
    "div[data-baseweb='select']>div:focus-within,div[data-baseweb='input']>div:focus-within{"
    "border-color:var(--accent)!important;box-shadow:0 0 0 1px rgba(255,122,0,0.45)!important;}"
    "input[type='number'],input[type='text']{background:transparent!important;color:#FFFFFF!important;}"
    ".stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{"
    "background-color:rgba(255,122,0,0.14)!important;color:#FFFFFF!important;"
    "border:1px solid var(--accent)!important;border-radius:9px!important;font-weight:600!important;}"
    ".stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover{"
    "background-color:var(--accent)!important;color:#000000!important;}"
    ".result-box{padding:20px 22px;border-radius:14px;background:#0D0D0D;"
    "border:1px solid var(--border-subtle);margin-top:12px;}"
    ".result-box-high{border-left:5px solid #FF5A1F;"
    "background:linear-gradient(120deg,rgba(255,90,31,0.12),rgba(13,13,13,0.98));}"
    ".result-box-low{border-left:5px solid #22C55E;"
    "background:linear-gradient(120deg,rgba(34,197,94,0.10),rgba(13,13,13,0.98));}"
    ".result-status{font-size:1.45rem;font-weight:800;margin:4px 0 6px 0;}"
    ".result-prob{font-size:0.95rem;color:#D4D4D4;margin:0;}"
    "@keyframes shimmer{0%{background-position:-600px 0;}100%{background-position:600px 0;}}"
    ".skeleton-wrap{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:12px 0 18px 0;}"
    ".skeleton-box{height:78px;border-radius:12px;border:1px solid rgba(255,122,0,0.15);"
    "background:linear-gradient(90deg,#111111 25%,#23180F 50%,#111111 75%);"
    "background-size:1200px 100%;animation:shimmer 1.4s infinite linear;}"
    ".skeleton-bar{height:18px;border-radius:8px;margin:8px 0;"
    "background:linear-gradient(90deg,#111111 25%,#261A10 50%,#111111 75%);"
    "background-size:1200px 100%;animation:shimmer 1.4s infinite linear;}"
    "[data-testid='stExpander']{background-color:rgba(15,15,15,0.85);"
    "border:1px solid var(--border-subtle);border-radius:10px;}"
    "hr{border-color:rgba(255,122,0,0.18)!important;}"
    "</style>"
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)



@st.cache_resource(show_spinner=False)
def load_artifacts(path: str) -> dict:
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_results_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def show_skeleton(placeholder, bars: int = 1, cards: bool = True) -> None:
    parts = []
    if cards:
        parts.append('<div class="skeleton-wrap">' + '<div class="skeleton-box"></div>' * 4 + "</div>")
    for _ in range(bars):
        parts.append('<div class="skeleton-bar"></div>')
    placeholder.markdown("".join(parts), unsafe_allow_html=True)


def render_kpi(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{note_html}</div>",
        unsafe_allow_html=True,
    )


def render_hero(badge: str, title: str, desc: str) -> None:
    st.markdown(
        f'<div class="hero-card">'
        f'<div class="accent-pill">{badge}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<div class="hero-desc">{desc}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def style_dark_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#0A0A0A")
    if title:
        ax.set_title(title, color="#FFFFFF", fontsize=12, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color="#FF9A3C", fontsize=10, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color="#FF9A3C", fontsize=10, labelpad=8)
    ax.tick_params(colors="#D4D4D4", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#333333")


def is_integer_like_feature(col_name: str, series: pd.Series | None) -> bool:
    if col_name.lower() == "cgpa":
        return False
    if series is not None and not series.dropna().empty:
        vals = pd.to_numeric(series, errors="coerce").dropna()
        if not vals.empty and np.all(np.isclose(vals, np.round(vals))):
            return True
    return col_name in {
        "Age",
        "Academic Pressure",
        "Work Pressure",
        "Study Satisfaction",
        "Job Satisfaction",
        "Work/Study Hours",
        "Financial Stress",
    }


def build_default_value(col: str, artifacts: dict, df_ref: pd.DataFrame):
    if col in artifacts["cat_cols"]:
        options = artifacts["label_mappings"][col]
        if col in df_ref.columns and not df_ref[col].dropna().empty:
            mode_val = str(df_ref[col].mode().iloc[0])
            if mode_val in options:
                return mode_val
        return options[0]
    return float(artifacts["numeric_ranges"][col]["median"])



missing_files = [p.name for p in (ARTIFACT_PATH, CSV_PATH) if not p.exists()]
if missing_files:
    st.error(
        "File berikut belum ditemukan di folder aplikasi: "
        + ", ".join(f"`{f}`" for f in missing_files)
        + ". Pastikan sudah di-upload sejajar dengan `app.py` di repository GitHub."
    )
    st.stop()

loader_slot = st.empty()
if "clf_initialized" not in st.session_state:
    show_skeleton(loader_slot, bars=2, cards=True)
    time.sleep(0.35)
    st.session_state["clf_initialized"] = True

try:
    artifacts = load_artifacts(str(ARTIFACT_PATH))
    df_hasil = load_results_csv(str(CSV_PATH))
except Exception as exc:
    loader_slot.empty()
    st.error(
        "Gagal memuat model `.joblib` atau dataset `.csv`. "
        "Pastikan versi `scikit-learn` dan `joblib` di `requirements.txt` sama persis dengan Colab.\n

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Burnout Analytics | ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ALA PHOENIX BOOTSTRAP ADMIN ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f111a;
        color: #e3e6ed;
    }
    [data-testid="stSidebar"] {
        background-color: #141824;
        border-right: 1px solid #222834;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }
    .phoenix-brand {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: 0.3px;
        margin-bottom: 0.15rem;
    }
    .phoenix-brand span {
        color: #ff6b00;
    }
    .phoenix-sub {
        font-size: 0.75rem;
        color: #8a94ad;
        margin-bottom: 1.2rem;
    }
    .nav-section-label {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6e7891;
        margin-top: 1rem;
        margin-bottom: 0.4rem;
    }
    .kpi-card {
        background-color: #141824;
        border: 1px solid #222834;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .kpi-title {
        font-size: 0.78rem;
        color: #8a94ad;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    .kpi-badge {
        display: inline-block;
        margin-top: 0.45rem;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 6px;
        background-color: rgba(56, 116, 255, 0.16);
        color: #6090ff;
    }
    .kpi-badge.green {
        background-color: rgba(37, 176, 3, 0.16);
        color: #4cd964;
    }
    .kpi-badge.orange {
        background-color: rgba(255, 107, 0, 0.16);
        color: #ff8c38;
    }
    .card-header {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.1rem;
    }
    .card-subtitle {
        font-size: 0.78rem;
        color: #8a94ad;
        margin-bottom: 0.6rem;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv("hasil_clustering.csv")


@st.cache_resource
def load_artifacts():
    return joblib.load("cluster_artifacts.joblib")


df = load_data()
art = load_artifacts()
kmeans, pca = art["kmeans"], art["pca"]

# --- SIDEBAR NAVIGASI ---
with st.sidebar:
    st.markdown('<div class="phoenix-brand">phoenix<span>ML</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="phoenix-sub">Burnout Clustering Analytics</div>', unsafe_allow_html=True)

    st.markdown('<div class="nav-section-label">Menu Dashboard</div>', unsafe_allow_html=True)
    menu = st.radio(
        "Navigasi",
        ["Dashboard Overview", "Analisis Fitur & Profil", "Data Hasil Klaster"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="nav-section-label">Filter Kluster</div>', unsafe_allow_html=True)
    all_clusters = sorted(df["Cluster"].unique().tolist())
    selected_clusters = st.multiselect(
        "Pilih Kluster",
        options=all_clusters,
        default=all_clusters,
        format_func=lambda x: f"Kluster {x}",
        label_visibility="collapsed",
    )

    st.markdown('<div class="nav-section-label">Ringkasan Model</div>', unsafe_allow_html=True)
    st.caption(f"Algoritma: K-Means (k = {kmeans.n_clusters})")
    st.caption(f"Fitur Numerik: {len(art['num_cols'])} kolom")
    st.caption(f"Fitur Kategorikal: {len(art['cat_cols'])} kolom")

df_filtered = df[df["Cluster"].isin(selected_clusters)] if selected_clusters else df

if menu == "Dashboard Overview":
    st.markdown("### Burnout Clustering Dashboard")
    st.caption("Visualisasi performa klasterisasi K-Means, proyeksi PCA 2D, dan karakteristik tiap kelompok.")

    # --- ROW 1: 4 KARTU KPI ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">TOTAL DATA TERFILTER</div>
                <div class="kpi-value">{len(df_filtered):,}</div>
                <span class="kpi-badge">Dari {len

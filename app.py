import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Burnout & Depression ML Dashboard",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

CLUSTER_ARTIFACT_PATH = BASE_DIR / "cluster_artifacts.joblib"
CLUSTER_CSV_PATH = BASE_DIR / "hasil_clustering.csv"

CLF_ARTIFACT_PATH = BASE_DIR / "classification_data.joblib"
CLF_CSV_PATH = BASE_DIR / "hasil_klasifikasi.csv"

CLUSTER_PALETTE = [
    "#FF7A00",
    "#38BDF8",
    "#22C55E",
    "#EAB308",
    "#A855F7",
    "#F43F5E",
    "#14B8A6",
    "#FB923C",
]

# ==============================================================================
# CUSTOM CSS — DARK MODE HITAM, INPUT TRANSPARAN, AKSEN ORANYE, SKELETON LOADER
# ==============================================================================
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
    "background:linear-gradient(145deg,rgba(255,122,0,0.10),rgba(13,13,13,0.95));margin-bottom:14px;}"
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
    ".kpi-value{font-size:1.5rem;font-weight:700;color:var(--accent);line-height:1.2;}"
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
    ".result-box-cluster{border-left:5px solid #FF7A00;"
    "background:linear-gradient(120deg,rgba(255,122,0,0.12),rgba(13,13,13,0.98));}"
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


# ==============================================================================
# HELPER UMUM
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_joblib_file(path: str) -> dict:
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_csv_file(path: str) -> pd.DataFrame:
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


def draw_matrix_heatmap(
    ax,
    matrix: np.ndarray,
    x_labels: list[str],
    y_labels: list[str],
    cmap_name: str,
    fmt_type: str = "float",
    vmin=None,
    vmax=None,
    fontsize: int = 10,
):
    im = ax.imshow(matrix, cmap=cmap_name, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)
    mat_min = float(np.nanmin(matrix)) if matrix.size > 0 else 0.0
    mat_max = float(np.nanmax(matrix)) if matrix.size > 0 else 1.0
    span = mat_max - mat_min if mat_max > mat_min else 1.0

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            norm_v = (float(val) - (vmin if vmin is not None else mat_min)) / (
                (vmax - vmin) if (vmin is not None and vmax is not None and vmax > vmin) else span
            )
            if cmap_name == "PuOr_r":
                txt_col = "#FFFFFF" if abs(norm_v - 0.5) > 0.25 else "#111111"
            else:
                txt_col = "#FFFFFF" if norm_v > 0.5 else "#111111"
            label_str = f"{int(val):,}" if fmt_type == "int" else f"{float(val):.2f}"
            ax.text(c, r, label_str, ha="center", va="center", color=txt_col, fontsize=fontsize, fontweight="bold")
    return im


def is_integer_like_feature(col_name: str, series: pd.Series | None) -> bool:
    if col_name.lower() in {"cgpa", "sleep_hours", "sleep hours"}:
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


def detect_cluster_col(df: pd.DataFrame) -> str | None:
    for cand in ("Cluster", "cluster", "Klaster", "klaster", "Cluster_Label"):
        if cand in df.columns:
            return cand
    for col in df.columns:
        low = col.lower()
        if "cluster" in low or "klaster" in low:
            return col
    return None


def detect_pca_cols(df: pd.DataFrame) -> tuple[str, str] | None:
    for x_col, y_col in [("PCA1", "PCA2"), ("PC1", "PC2"), ("pca1", "pca2"), ("pc1", "pc2")]:
        if x_col in df.columns and y_col in df.columns:
            return (x_col, y_col)
    return None


def extract_num_stat(num_stats: dict, col: str, series: pd.Series | None, key: str, fallback: float) -> float:
    info = num_stats.get(col) if isinstance(num_stats, dict) else None
    if isinstance(info, dict):
        if key in info and info[key] is not None:
            return float(info[key])
        if key == "median" and "mean" in info and info["mean"] is not None:
            return float(info["mean"])
        if key == "mean" and "median" in info and info["median"] is not None:
            return float(info["median"])
    elif isinstance(info, (list, tuple)) and len(info) >= 3:
        idx_map = {"min": 0, "max": 1, "median": 2, "mean": 2}
        return float(info[idx_map.get(key, 0)])
    if series is not None and not series.dropna().empty:
        vals = pd.to_numeric(series, errors="coerce").dropna()
        if not vals.empty:
            if key == "min":
                return float(vals.min())
            if key == "max":
                return float(vals.max())
            if key == "median":
                return float(vals.median())
            if key == "mean":
                return float(vals.mean())
    return float(fallback)


def align_and_scale(df_input: pd.DataFrame, cat_cols: list, encoded_cols: list, scaler):
    work = df_input.copy()
    valid_cats = [c for c in cat_cols if c in work.columns]
    work_ohe = pd.get_dummies(work, columns=valid_cats, drop_first=False, dtype=float) if valid_cats else work.copy()
    work_aligned = work_ohe.reindex(columns=encoded_cols, fill_value=0.0) if encoded_cols else work_ohe
    if hasattr(scaler, "feature_names_in_"):
        expected = list(scaler.feature_names_in_)
        work_aligned = work_aligned.reindex(columns=expected, fill_value=0.0)
        return scaler.transform(work_aligned)
    return scaler.transform(work_aligned.to_numpy(dtype=float))


def build_clf_default(col: str, artifacts: dict, df_ref: pd.DataFrame):
    if col in artifacts["cat_cols"]:
        options = artifacts["label_mappings"][col]
        if col in df_ref.columns and not df_ref[col].dropna().empty:
            mode_val = str(df_ref[col].mode().iloc[0])
            if mode_val in options:
                return mode_val
        return options[0]
    return float(artifacts["numeric_ranges"][col]["median"])


# ==============================================================================
# SIDEBAR — PEMILIH MODUL UTAMA
# ==============================================================================
with st.sidebar:
    st.markdown(
        '<div class="brand-box">'
        '<p class="brand-title">🔥 Burnout & Depression ML</p>'
        '<p class="brand-sub">K-Means Clustering • Decision Tree</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    module = st.radio(
        "Pilih Modul Analisis",
        [
            "Clustering (K-Means)",
            "Classification (Decision Tree)",
        ],
        index=0,
    )

    st.divider()

if "app_initialized" not in st.session_state:
    init_slot = st.empty()
    show_skeleton(init_slot, bars=2, cards=True)
    time.sleep(0.3)
    init_slot.empty()
    st.session_state["app_initialized"] = True


# ==============================================================================
# MODUL 1 — CLUSTERING (K-MEANS)
# ==============================================================================
if module == "Clustering (K-Means)":
    missing_c = [p.name for p in (CLUSTER_ARTIFACT_PATH, CLUSTER_CSV_PATH) if not p.exists()]
    if missing_c:
        st.error(
            "File Clustering belum ditemukan sejajar dengan `app.py`: "
            + ", ".join(f"`{f}`" for f in missing_c)
        )
        st.stop()

    try:
        c_art = load_joblib_file(str(CLUSTER_ARTIFACT_PATH))
        df_clust = load_csv_file(str(CLUSTER_CSV_PATH))
    except Exception as exc:
        st.error(
            "Gagal memuat `cluster_artifacts.joblib` atau `hasil_clustering.csv`. "
            "Cek kesesuaian versi `scikit-learn` saat export artifact dengan `requirements.txt`."
        )
        st.code(str(exc), language="text")
        st.stop()

    scaler = c_art.get("scaler")
    kmeans = c_art.get("kmeans")
    pca = c_art.get("pca")
    encoded_columns = list(c_art.get("encoded_columns", []))
    c_num_cols = [c for c in c_art.get("num_cols", []) if c in df_clust.columns or c in c_art.get("num_stats", {})]
    c_cat_cols = [c for c in c_art.get("cat_cols", []) if c in df_clust.columns or c in c_art.get("cat_options", {})]
    c_target_cols = [c for c in c_art.get("target_cols", []) if c in df_clust.columns]
    cat_options = c_art.get("cat_options", {}) or {}
    num_stats = c_art.get("num_stats", {}) or {}
    var_ratio_raw = c_art.get("var_ratio")
    var_ratio = np.asarray(var_ratio_raw, dtype=float) if var_ratio_raw is not None else np.array([], dtype=float)
    sil_score = c_art.get("sil_score")
    db_score = c_art.get("db_score")

    cluster_col = detect_cluster_col(df_clust)
    if cluster_col is None and scaler is not None and kmeans is not None:
        try:
            X_all_s = align_and_scale(df_clust, c_cat_cols, encoded_columns, scaler)
            df_clust = df_clust.copy()
            df_clust["Cluster"] = kmeans.predict(X_all_s)
            cluster_col = "Cluster"
        except Exception:
            cluster_col = None

    pca_cols = detect_pca_cols(df_clust)
    if pca_cols is None and scaler is not None and pca is not None:
        try:
            X_all_s = align_and_scale(df_clust, c_cat_cols, encoded_columns, scaler)
            coords = pca.transform(X_all_s)
            if coords.shape[1] >= 2:
                df_clust = df_clust.copy()
                df_clust["PCA1"] = coords[:, 0]
                df_clust["PCA2"] = coords[:, 1]
                pca_cols = ("PCA1", "PCA2")
        except Exception:
            pca_cols = None

    n_clusters = int(getattr(kmeans, "n_clusters", df_clust[cluster_col].nunique() if cluster_col else 0))
    total_pca_var = float(np.sum(var_ratio)) * 100 if var_ratio.size > 0 else None

    with st.sidebar:
        c_page = st.radio(
            "Navigasi Clustering",
            [
                "Ringkasan & PCA",
                "Profil & Validasi Klaster",
                "Data Hasil Klaster",
                "Simulasi Cek Klaster",
            ],
            index=0,
        )
        st.divider()
        st.markdown("**Ringkasan Model Cluster**")
        st.caption("Algoritma: `KMeans`")
        st.caption(f"Jumlah Klaster (k): `{n_clusters}`")
        st.caption(f"Total Data: `{len(df_clust):,}` baris")
        if sil_score is not None:
            st.caption(f"Silhouette: `{float(sil_score):.4f}`")
        if db_score is not None:
            st.caption(f"Davies-Bouldin: `{float(db_score):.4f}`")

    # ---------------- HALAMAN C1: RINGKASAN & PCA ----------------
    if c_page == "Ringkasan & PCA":
        render_hero(
            "CLUSTERING PIPELINE • K-MEANS",
            "Segmentasi Risiko Burnout & Kesehatan Mental",
            "Visualisasi sebaran klaster pada ruang PCA 2D beserta distribusi anggota dan metrik kualitas pengelompokan.",
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi("Jumlah Klaster (k)", str(n_clusters), f"{len(df_clust):,} total responden")
        with k2:
            sil_txt = f"{float(sil_score):.4f}" if sil_score is not None else "—"
            render_kpi("Silhouette Score", sil_txt, "Mendekati 1 semakin baik")
        with k3:
            db_txt = f"{float(db_score):.4f}" if db_score is not None else "—"
            render_kpi("Davies-Bouldin", db_txt, "Mendekati 0 semakin baik")
        with k4:
            var_txt = f"{total_pca_var:.1f}%" if total_pca_var is not None else "—"
            render_kpi("Variansi PCA 2D", var_txt, "Total informasi PC1 + PC2")

        st.markdown("### ")
        col_left, col_right = st.columns([1.45, 1.0], gap="large")

        with col_left:
            st.subheader("Sebaran Klaster (PCA 2D)")
            if pca_cols is not None and cluster_col is not None:
                px, py = pca_cols
                fig_pca, ax_pca = plt.subplots(figsize=(7.5, 4.6), facecolor="#0A0A0A")
                uniq_clusters = sorted(df_clust[cluster_col].dropna().unique().tolist())
                for idx, cl in enumerate(uniq_clusters):
                    sub = df_clust[df_clust[cluster_col] == cl]
                    color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
                    ax_pca.scatter(
                        sub[px],
                        sub[py],
                        s=28,
                        alpha=0.72,
                        color=color,
                        edgecolors="none",
                        label=f"Cluster {cl} (n={len(sub):,})",
                    )
                if kmeans is not None and pca is not None:
                    try:
                        centers_2d = pca.transform(kmeans.cluster_centers_)
                        if centers_2d.shape[1] >= 2:
                            ax_pca.scatter(
                                centers_2d[:, 0],
                                centers_2d[:, 1],
                                s=180,
                                marker="X",
                                color="#FFFFFF",
                                edgecolors="#000000",
                                linewidths=1.2,
                                label="Centroid",
                                zorder=5,
                            )
                    except Exception:
                        pass
                xl = f"{px} ({var_ratio[0]*100:.1f}%)" if var_ratio.size >= 1 else px
                yl = f"{py} ({var_ratio[1]*100:.1f}%)" if var_ratio.size >= 2 else py
                ax_pca.grid(color="#1E1E1E", linestyle="--", linewidth=0.6)
                ax_pca.set_axisbelow(True)
                style_dark_axes(ax_pca, "Proyeksi Klaster K-Means ke 2 Komponen PCA", xl, yl)
                ax_pca.legend(facecolor="#111111", edgecolor="#333333", labelcolor="#F5F5F5", fontsize=8.5, loc="best")
                plt.tight_layout()
                st.pyplot(fig_pca, width="stretch")
                plt.close(fig_pca)
            else:
                st.info("Kolom PCA1/PCA2 atau Cluster tidak tersedia pada `hasil_clustering.csv`.")

        with col_right:
            st.subheader("Distribusi Anggota Klaster")
            if cluster_col is not None:
                counts = df_clust[cluster_col].value_counts().sort_index()
                fig_bar, ax_bar = plt.subplots(figsize=(5.2, 4.6), facecolor="#0A0A0A")
                labels_bar = [f"Cluster {i}" for i in counts.index]
                colors_bar = [CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)] for idx in range(len(counts))]
                bars = ax_bar.bar(labels_bar, counts.values, color=colors_bar, width=0.58)
                max_v = float(counts.max()) if len(counts) > 0 else 1.0
                for rect, val in zip(bars, counts.values):
                    pct = val / max(len(df_clust), 1) * 100
                    ax_bar.text(
                        rect.get_x() + rect.get_width() / 2,
                        val + max_v * 0.02,
                        f"{val:,} ({pct:.1f}%)",
                        ha="center",
                        va="bottom",
                        color="#FFFFFF",
                        fontsize=8.5,
                        fontweight="bold",
                    )
                ax_bar.set_ylim(0, max_v * 1.18)
                ax_bar.grid(axis="y", color="#222222", linestyle="--", linewidth=0.6)
                ax_bar.set_axisbelow(True)
                style_dark_axes(ax_bar, "Jumlah Data per Klaster", "", "Jumlah Baris")
                plt.tight_layout()
                st.pyplot(fig_bar, width="stretch")
                plt.close(fig_bar)

                dist_df = pd.DataFrame(
                    {
                        "Klaster": [f"Cluster {i}" for i in counts.index],
                        "Jumlah": counts.values,
                        "Persentase": [f"{v / max(len(df_clust), 1) * 100:.2f}%" for v in counts.values],
                    }
                )
                st.dataframe(dist_df, width="stretch", hide_index=True)

    # ---------------- HALAMAN C2: PROFIL & VALIDASI KLASTER ----------------
    elif c_page == "Profil & Validasi Klaster":
        render_hero(
            "CLUSTER PROFILING",
            "Karakteristik Numerik & Validasi Target Klaster",
            "Bandingkan nilai rata-rata fitur numerik antar klaster (Z-Score) serta proporsi label target di tiap segmen.",
        )

        valid_nums = [c for c in c_num_cols if c in df_clust.columns]
        if cluster_col is not None and valid_nums:
            st.subheader("Heatmap Profil Klaster (Z-Score Rata-rata Fitur)")
            prof_mean = df_clust.groupby(cluster_col)[valid_nums].mean(numeric_only=True)
            global_mean = df_clust[valid_nums].mean(numeric_only=True)
            global_std = df_clust[valid_nums].std(numeric_only=True).replace(0, 1.0)
            prof_z = (prof_mean - global_mean) / global_std
            lim = max(1.0, float(np.nanmax(np.abs(prof_z.to_numpy(dtype=float)))))

            fig_h, ax_h = plt.subplots(
                figsize=(max(8.0, len(valid_nums) * 0.9), max(3.6, len(prof_z) * 0.95)),
                facecolor="#0A0A0A",
            )
            im = draw_matrix_heatmap(
                ax_h,
                prof_z.to_numpy(dtype=float),
                list(prof_z.columns),
                [f"Cluster {i}" for i in prof_z.index],
                cmap_name="PuOr_r",
                fmt_type="float",
                vmin=-lim,
                vmax=lim,
                fontsize=9,
            )
            cbar = fig_h.colorbar(im, ax=ax_h, fraction=0.03, pad=0.02)
            cbar.ax.tick_params(colors="#D4D4D4")
            style_dark_axes(ax_h, "Deviasi Standar (Z-Score) Rata-rata Fitur per Klaster", "", "")
            plt.xticks(rotation=30, ha="right", color="#E5E5E5")
            plt.yticks(rotation=0, color="#E5E5E5")
            plt.tight_layout()
            st.pyplot(fig_h, width="stretch")
            plt.close(fig_h)

            st.subheader("Tabel Rata-rata Fitur Numerik per Klaster")
            disp_mean = prof_mean.copy()
            disp_mean.index = [f"Cluster {i}" for i in disp_mean.index]
            st.dataframe(disp_mean.round(2), width="stretch")

        if cluster_col is not None and c_target_cols:
            st.divider()
            st.subheader("Validasi Klaster terhadap Kolom Target")
            chosen_target = st.selectbox("Pilih kolom target", c_target_cols)
            ct_pct = pd.crosstab(df_clust[cluster_col], df_clust[chosen_target], normalize="index") * 100
            ct_cnt = pd.crosstab(df_clust[cluster_col], df_clust[chosen_target])

            col_t1, col_t2 = st.columns([1.25, 1.0], gap="large")
            with col_t1:
                fig_ct, ax_ct = plt.subplots(figsize=(6.8, 4.2), facecolor="#0A0A0A")
                bottom = np.zeros(len(ct_pct))
                x_labels = [f"Cluster {i}" for i in ct_pct.index]
                for idx, t_val in enumerate(ct_pct.columns):
                    vals = ct_pct[t_val].to_numpy(dtype=float)
                    ax_ct.bar(
                        x_labels,
                        vals,
                        bottom=bottom,
                        color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
                        label=str(t_val),
                        width=0.58,
                    )
                    bottom += vals
                ax_ct.set_ylim(0, 112)
                style_dark_axes(ax_ct, f"Proporsi {chosen_target} (%) per Klaster", "", "Persentase (%)")
                ax_ct.legend(
                    facecolor="#111111",
                    edgecolor="#333333",
                    labelcolor="#F5F5F5",
                    fontsize=8.5,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.02),
                    ncol=min(len(ct_pct.columns), 4),
                )
                plt.tight_layout()
                st.pyplot(fig_ct, width="stretch")
                plt.close(fig_ct)

            with col_t2:
                st.markdown("**Jumlah Responden (Cross-tab)**")
                ct_disp = ct_cnt.copy()
                ct_disp.index = [f"Cluster {i}" for i in ct_disp.index]
                st.dataframe(ct_disp, width="stretch")
                st.markdown("**Persentase per Klaster (%)**")
                ct_pct_disp = ct_pct.round(2).copy()
                ct_pct_disp.index = [f"Cluster {i}" for i in ct_pct_disp.index]
                st.dataframe(ct_pct_disp, width="stretch")

    # ---------------- HALAMAN C3: DATA HASIL KLASTER ----------------
    elif c_page == "Data Hasil Klaster":
        render_hero(
            "CLUSTER EXPLORER",
            "Eksplorasi Dataset Hasil Clustering",
            "Filter responden berdasarkan label klaster, kolom target, atau kata kunci tertentu.",
        )

        f1, f2, f3 = st.columns([1.0, 1.0, 1.6])
        filt_df = df_clust.copy()
        with f1:
            if cluster_col is not None:
                c_opts = ["Semua"] + sorted(df_clust[cluster_col].dropna().unique().tolist())
                sel_cl = st.selectbox("Filter Klaster", c_opts)
                if sel_cl != "Semua":
                    filt_df = filt_df[filt_df[cluster_col] == sel_cl]
        with f2:
            if c_target_cols:
                t_col = c_target_cols[0]
                t_opts = ["Semua"] + sorted(df_clust[t_col].dropna().astype(str).unique().tolist())
                sel_t = st.selectbox(f"Filter {t_col}", t_opts)
                if sel_t != "Semua":
                    filt_df = filt_df[filt_df[t_col].astype(str) == sel_t]
        with f3:
            kw = st.text_input("Cari kata kunci (opsional)", "")
            if kw.strip():
                q = kw.strip().lower()
                mask = filt_df.astype(str).apply(
                    lambda col: col.str.lower().str.contains(q, na=False)
                ).any(axis=1)
                filt_df = filt_df[mask]

        m1, m2 = st.columns(2)
        with m1:
            render_kpi("Baris Terfilter", f"{len(filt_df):,}", f"dari {len(df_clust):,} total data")
        with m2:
            ratio_pct = len(filt_df) / max(len(df_clust), 1) * 100
            render_kpi("Proporsi Subset", f"{ratio_pct:.2f}%", "Terhadap seluruh dataset")

        st.markdown("### ")
        st.dataframe(filt_df, width="stretch", hide_index=True, height=440)
        st.download_button(
            label="Download Hasil Filter (CSV)",
            data=filt_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_clustering_filtered.csv",
            mime="text/csv",
            width="content",
        )

    # ---------------- HALAMAN C4: SIMULASI CEK KLASTER ----------------
    elif c_page == "Simulasi Cek Klaster":
        render_hero(
            "CLUSTER ASSIGNMENT",
            "Simulasi Penentuan Klaster Responden Baru",
            "Masukkan profil fitur numerik dan kategorikal untuk mengetahui klaster K-Means terdekat dan posisinya pada ruang PCA.",
        )

        if scaler is None or kmeans is None:
            st.error("Objek `scaler` atau `kmeans` tidak tersedia di `cluster_artifacts.joblib`.")
            st.stop()

        input_feats = c_num_cols + c_cat_cols
        user_row: dict = {}

        with st.form("cluster_sim_form"):
            cols = st.columns(2)
            for idx, col_name in enumerate(input_feats):
                with cols[idx % 2]:
                    if col_name in c_cat_cols:
                        opts = cat_options.get(col_name)
                        if not opts and col_name in df_clust.columns:
                            opts = sorted(df_clust[col_name].dropna().astype(str).unique().tolist())
                        if not opts:
                            opts = ["Unknown"]
                        user_row[col_name] = st.selectbox(col_name, opts, key=f"cl_cat_{col_name}")
                    else:
                        ref_s = df_clust[col_name] if col_name in df_clust.columns else None
                        min_v = extract_num_stat(num_stats, col_name, ref_s, "min", 0.0)
                        max_v = extract_num_stat(num_stats, col_name, ref_s, "max", min_v + 10.0)
                        if max_v <= min_v:
                            max_v = min_v + 1.0
                        med_v = float(np.clip(extract_num_stat(num_stats, col_name, ref_s, "median", min_v), min_v, max_v))
                        if is_integer_like_feature(col_name, ref_s):
                            user_row[col_name] = st.number_input(
                                col_name,
                                min_value=min_v,
                                max_value=max_v,
                                value=float(round(med_v)),
                                step=1.0,
                                format="%.0f",
                                key=f"cl_num_{col_name}",
                            )
                        else:
                            user_row[col_name] = st.number_input(
                                col_name,
                                min_value=min_v,
                                max_value=max_v,
                                value=round(med_v, 2),
                                step=0.1,
                                format="%.2f",
                                key=f"cl_num_{col_name}",
                            )
            cl_submit = st.form_submit_button("Cek Klaster", width="stretch")

        if cl_submit:
            slot = st.empty()
            show_skeleton(slot, bars=2, cards=False)
            time.sleep(0.4)
            try:
                in_df = pd.DataFrame([user_row])
                X_in_scaled = align_and_scale(in_df, c_cat_cols, encoded_columns, scaler)
                assigned_cl = int(kmeans.predict(X_in_scaled)[0])
                dists = kmeans.transform(X_in_scaled)[0]
                slot.empty()

                color_hex = CLUSTER_PALETTE[assigned_cl % len(CLUSTER_PALETTE)]
                size_cl = int((df_clust[cluster_col] == assigned_cl).sum()) if cluster_col is not None else 0
                pct_cl = size_cl / max(len(df_clust), 1) * 100

                st.markdown(
                    f'<div class="result-box result-box-cluster">'
                    f'<div class="accent-pill">HASIL ASSIGNMENT K-MEANS</div>'
                    f'<div class="result-status" style="color:{color_hex};">'
                    f"Termasuk dalam Cluster {assigned_cl}</div>"
                    f'<p class="result-prob">'
                    f"Jarak ke Centroid Cluster {assigned_cl}: <b>{dists[assigned_cl]:.4f}</b> &nbsp;|&nbsp; "
                    f"Ukuran segmen: <b>{size_cl:,} baris ({pct_cl:.1f}%)</b></p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                if pca is not None and pca_cols is not None and cluster_col is not None:
                    pt_2d = pca.transform(X_in_scaled)[0]
                    px, py = pca_cols
                    fig_pt, ax_pt = plt.subplots(figsize=(7.2, 4.1), facecolor="#0A0A0A")
                    uniq_cl = sorted(df_clust[cluster_col].dropna().unique().tolist())
                    for idx, cl in enumerate(uniq_cl):
                        sub = df_clust[df_clust[cluster_col] == cl]
                        ax_pt.scatter(
                            sub[px],
                            sub[py],
                            s=20,
                            alpha=0.45,
                            color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
                            edgecolors="none",
                            label=f"Cluster {cl}",
                        )
                    ax_pt.scatter(
                        [pt_2d[0]],
                        [pt_2d[1]],
                        s=240,
                        marker="*",
                        color="#FFFFFF",
                        edgecolors="#FF7A00",
                        linewidths=1.5,
                        label=f"Input Anda (Cluster {assigned_cl})",
                        zorder=6,
                    )
                    ax_pt.grid(color="#1E1E1E", linestyle="--", linewidth=0.6)
                    style_dark_axes(ax_pt, "Posisi Input Baru pada Peta PCA 2D", px, py)
                    ax_pt.legend(facecolor="#111111", edgecolor="#333333", labelcolor="#F5F5F5", fontsize=8.5)
                    plt.tight_layout()
                    st.pyplot(fig_pt, width="stretch")
                    plt.close(fig_pt)

            except Exception as exc:
                slot.empty()
                st.error("Gagal memprediksi klaster untuk input tersebut.")
                st.code(str(exc), language="text")


# ==============================================================================
# MODUL 2 — CLASSIFICATION (DECISION TREE)
# ==============================================================================
else:
    missing_clf = [p.name for p in (CLF_ARTIFACT_PATH, CLF_CSV_PATH) if not p.exists()]
    if missing_clf:
        st.error(
            "File Classification belum ditemukan sejajar dengan `app.py`: "
            + ", ".join(f"`{f}`" for f in missing_clf)
        )
        st.stop()

    try:
        artifacts = load_joblib_file(str(CLF_ARTIFACT_PATH))
        df_hasil = load_csv_file(str(CLF_CSV_PATH))
    except Exception as exc:
        st.error(
            "Gagal memuat `classification_data.joblib` atau `hasil_klasifikasi.csv`. "
            "Pastikan versi `scikit-learn` dan `joblib` di `requirements.txt` sama persis dengan Colab."
        )
        st.code(str(exc), language="text")
        st.stop()

    model = artifacts["model"]
    selector = artifacts["selector"]
    encoders = artifacts["encoders"]
    label_mappings = artifacts["label_mappings"]
    cat_cols = artifacts["cat_cols"]
    num_cols = artifacts["num_cols"]
    all_features = artifacts["all_features"]
    selected_features = artifacts["selected_features"]
    feature_scores = pd.DataFrame(artifacts["feature_scores"])
    numeric_ranges = artifacts["numeric_ranges"]
    target_labels = {
        int(k): v
        for k, v in artifacts.get("target_labels", {0: "Tidak Depresi", 1: "Depresi"}).items()
    }
    metrics = artifacts["metrics"]
    clf_report = artifacts["classification_report"]
    cm = np.asarray(artifacts["confusion_matrix"])
    scenario_comp = pd.DataFrame(artifacts.get("scenario_comparison", []))
    versions = artifacts.get("versions", {})

    with st.sidebar:
        page = st.radio(
            "Navigasi Classification",
            [
                "Ringkasan & Evaluasi",
                "Fitur & Pohon Keputusan",
                "Data & Hasil Prediksi",
                "Simulasi Prediksi",
            ],
            index=0,
        )
        st.divider()
        st.markdown("**Ringkasan Model**")
        st.caption("Algoritma: `DecisionTreeClassifier`")
        st.caption(f"Seleksi Fitur: `SelectKBest (chi2, k={len(selected_features)})`")
        st.caption(f"Total Data Uji: `{len(df_hasil):,}` baris")
        if versions:
            st.divider()
            st.markdown("**Versi Library Artifact**")
            for k, v in versions.items():
                st.caption(f"`{k}=={v}`")

    # ---------------- HALAMAN K1: RINGKASAN & EVALUASI ----------------
    if page == "Ringkasan & Evaluasi":
        render_hero(
            "CLASSIFICATION PIPELINE",
            "Evaluasi Model Prediksi Depresi Mahasiswa",
            "Perbandingan baseline, oversampling SMOTE, dan seleksi fitur Chi-Square (k=10) dengan algoritma Decision Tree.",
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi("Accuracy", f"{metrics['accuracy']*100:.2f}%", "Ketepatan keseluruhan")
        with c2:
            render_kpi("Precision", f"{metrics['precision']*100:.2f}%", "Kelas Depresi (1)")
        with c3:
            render_kpi("Recall", f"{metrics['recall']*100:.2f}%", "Sensitivitas deteksi")
        with c4:
            render_kpi("F1-Score", f"{metrics['f1']*100:.2f}%", "Keseimbangan P & R")
        with c5:
            render_kpi("ROC-AUC", f"{metrics['roc_auc']*100:.2f}%", "Daya pemisah kelas")

        st.markdown("### ")
        col_left, col_right = st.columns([1.05, 1.35], gap="large")

        with col_left:
            st.subheader("Confusion Matrix")
            fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.3), facecolor="#0A0A0A")
            class_order = [int(c) for c in getattr(model, "classes_", [0, 1])]
            tick_names = [f"{target_labels.get(c, str(c))} ({c})" for c in class_order]
            draw_matrix_heatmap(ax_cm, cm, tick_names, tick_names, cmap_name="Oranges", fmt_type="int", fontsize=14)
            style_dark_axes(ax_cm, "Hasil Uji — Skenario Final", "Prediksi Model", "Label Aktual")
            plt.tight_layout()
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)

        with col_right:
            st.subheader("Perbandingan Skenario")
            if not scenario_comp.empty:
                metric_keys = [
                    k for k in ("accuracy", "precision", "recall", "f1", "roc_auc")
                    if k in scenario_comp.columns
                ]
                fig_cmp, ax_cmp = plt.subplots(figsize=(7.2, 4.3), facecolor="#0A0A0A")
                x = np.arange(len(metric_keys))
                n_scen = len(scenario_comp)
                bar_w = min(0.25, 0.72 / max(n_scen, 1))
                palette = ["#4B5563", "#A64F00", "#FF7A00", "#FFB366"]

                for idx, row in scenario_comp.iterrows():
                    vals = [float(row[m]) * 100 for m in metric_keys]
                    offset = (idx - (n_scen - 1) / 2) * bar_w
                    ax_cmp.bar(
                        x + offset,
                        vals,
                        width=bar_w,
                        color=palette[idx % len(palette)],
                        label=str(row.get("skenario", f"Skenario {idx+1}")),
                    )

                ax_cmp.set_xticks(x)
                ax_cmp.set_xticklabels([k.replace("_", "-").title() for k in metric_keys])
                ax_cmp.set_ylim(0, 108)
                ax_cmp.grid(axis="y", color="#222222", linestyle="--", linewidth=0.7)
                ax_cmp.set_axisbelow(True)
                style_dark_axes(ax_cmp, "", "", "Skor (%)")
                ax_cmp.legend(
                    facecolor="#111111",
                    edgecolor="#333333",
                    labelcolor="#F5F5F5",
                    fontsize=8,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.02),
                    ncol=min(n_scen, 2),
                )
                plt.tight_layout()
                st.pyplot(fig_cmp, width="stretch")
                plt.close(fig_cmp)

                disp_comp = scenario_comp.copy()
                for col in metric_keys:
                    disp_comp[col] = disp_comp[col].apply(lambda v: f"{float(v)*100:.2f}%")
                disp_comp = disp_comp.rename(
                    columns={
                        "skenario": "Skenario",
                        "jumlah_fitur": "Jumlah Fitur",
                        "accuracy": "Accuracy",
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1": "F1-Score",
                        "roc_auc": "ROC-AUC",
                    }
                )
                st.dataframe(disp_comp, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Classification Report per Kelas")
        rep_rows = []
        for key in ["0", "1", "macro avg", "weighted avg"]:
            entry = clf_report.get(key)
            if isinstance(entry, dict):
                label = {
                    "0": f"{target_labels.get(0, 'Tidak Depresi')} (0)",
                    "1": f"{target_labels.get(1, 'Depresi')} (1)",
                }.get(key, key.title())
                rep_rows.append(
                    {
                        "Kelas / Rata-rata": label,
                        "Precision": f"{entry['precision']*100:.2f}%",
                        "Recall": f"{entry['recall']*100:.2f}%",
                        "F1-Score": f"{entry['f1-score']*100:.2f}%",
                        "Support": int(entry["support"]),
                    }
                )
        if rep_rows:
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

    # ---------------- HALAMAN K2: FITUR & POHON KEPUTUSAN ----------------
    elif page == "Fitur & Pohon Keputusan":
        render_hero(
            "FEATURE SELECTION & EXPLAINABILITY",
            "Skor Chi-Square & Struktur Decision Tree",
            "Fitur dengan nilai statistik Chi-Square tertinggi yang lolos ke model final serta cabang aturan keputusannya.",
        )

        col_chart, col_tbl = st.columns([1.2, 1.0], gap="large")
        with col_chart:
            st.subheader(f"Top {len(selected_features)} Fitur Terpilih (Chi-Square)")
            if not feature_scores.empty:
                top_df = (
                    feature_scores.sort_values("chi2_score", ascending=False)
                    .head(max(len(selected_features), 10))
                    .sort_values("chi2_score", ascending=True)
                )
                bar_colors = ["#FF7A00" if flag else "#404040" for flag in top_df["selected"]]
                fig_chi, ax_chi = plt.subplots(figsize=(7.0, 4.8), facecolor="#0A0A0A")
                ax_chi.barh(top_df["feature"], top_df["chi2_score"], color=bar_colors)
                ax_chi.grid(axis="x", color="#222222", linestyle="--", linewidth=0.7)
                ax_chi.set_axisbelow(True)
                style_dark_axes(ax_chi, "Ranking Skor SelectKBest (chi2)", "Nilai Chi-Square", "")
                plt.tight_layout()
                st.pyplot(fig_chi, width="stretch")
                plt.close(fig_chi)

        with col_tbl:
            st.subheader("Daftar Skor Semua Fitur")
            if not feature_scores.empty:
                fs_disp = feature_scores.copy().sort_values("chi2_score", ascending=False)
                fs_disp["Status"] = np.where(fs_disp["selected"], "Terpilih", "Dieliminasi")
                fs_disp["Chi-Square"] = fs_disp["chi2_score"].apply(lambda v: f"{float(v):,.2f}")
                fs_disp["P-Value"] = fs_disp["p_value"].apply(
                    lambda v: "< 0.0001" if float(v) < 1e-4 else f"{float(v):.4f}"
                )
                st.dataframe(
                    fs_disp[["feature", "Chi-Square", "P-Value", "Status"]].rename(
                        columns={"feature": "Fitur"}
                    ),
                    width="stretch",
                    hide_index=True,
                    height=390,
                )

        st.divider()
        st.subheader("Visualisasi Cabang Decision Tree")
        actual_depth = max(1, int(model.get_depth()))
        view_depth = (
            st.slider(
                "Kedalaman tampilan pohon (depth)",
                min_value=1,
                max_value=min(actual_depth, 5),
                value=min(3, actual_depth),
            )
            if actual_depth > 1
            else 1
        )

        fig_tree, ax_tree = plt.subplots(figsize=(18, 8.5), facecolor="#F8FAFC")
        class_names = [target_labels.get(int(c), str(c)) for c in getattr(model, "classes_", [0, 1])]
        plot_tree(
            model,
            feature_names=selected_features,
            class_names=class_names,
            filled=True,
            rounded=True,
            max_depth=view_depth,
            fontsize=8,
            ax=ax_tree,
        )
        ax_tree.set_title(
            f"Struktur Decision Tree (Menampilkan hingga Depth {view_depth})",
            color="#111111",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        plt.tight_layout()
        st.pyplot(fig_tree, width="stretch")
        plt.close(fig_tree)

    # ---------------- HALAMAN K3: DATA & HASIL PREDIKSI ----------------
    elif page == "Data & Hasil Prediksi":
        render_hero(
            "TEST SET EXPLORER",
            "Eksplorasi Data Uji & Hasil Prediksi",
            "Filter baris berdasarkan status kebenaran prediksi, kelas aktual/prediksi, serta rentang probabilitas depresi.",
        )

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            status_opt = st.selectbox("Status Prediksi", ["Semua", "Benar", "Salah"])
        with f2:
            actual_opt = st.selectbox("Label Aktual (y_true)", ["Semua", 0, 1])
        with f3:
            pred_opt = st.selectbox("Label Prediksi (y_pred)", ["Semua", 0, 1])
        with f4:
            prob_range = st.slider("Rentang Probabilitas Depresi", 0.0, 1.0, (0.0, 1.0), 0.01)

        filtered = df_hasil.copy()
        if status_opt != "Semua" and "status_prediksi" in filtered.columns:
            filtered = filtered[filtered["status_prediksi"] == status_opt]
        if actual_opt != "Semua" and "y_true" in filtered.columns:
            filtered = filtered[filtered["y_true"] == actual_opt]
        if pred_opt != "Semua" and "y_pred" in filtered.columns:
            filtered = filtered[filtered["y_pred"] == pred_opt]
        if "prob_depresi" in filtered.columns:
            filtered = filtered[filtered["prob_depresi"].between(prob_range[0], prob_range[1])]

        search_query = st.text_input("Cari kata kunci (opsional, contoh: kota, jurusan, durasi tidur)", "")
        if search_query.strip():
            q = search_query.strip().lower()
            mask = filtered.astype(str).apply(
                lambda col: col.str.lower().str.contains(q, na=False)
            ).any(axis=1)
            filtered = filtered[mask]

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi("Baris Terfilter", f"{len(filtered):,}", f"dari {len(df_hasil):,} data uji")
        with k2:
            acc_filt = (
                (filtered["status_prediksi"] == "Benar").mean() * 100
                if len(filtered) > 0 and "status_prediksi" in filtered.columns
                else 0.0
            )
            render_kpi("Prediksi Benar", f"{acc_filt:.2f}%", "Pada subset terfilter")
        with k3:
            avg_prob = (
                filtered["prob_depresi"].mean() * 100
                if len(filtered) > 0 and "prob_depresi" in filtered.columns
                else 0.0
            )
            render_kpi("Rata-rata Prob. Depresi", f"{avg_prob:.2f}%", "Estimasi kelas 1")

        st.markdown("### ")
        st.dataframe(filtered, width="stretch", hide_index=True, height=440)

        st.download_button(
            label="Download Hasil Filter (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="hasil_klasifikasi_filtered.csv",
            mime="text/csv",
            width="content",
        )

    # ---------------- HALAMAN K4: SIMULASI PREDIKSI ----------------
    elif page == "Simulasi Prediksi":
        render_hero(
            "INTERACTIVE INFERENCE",
            "Simulasi Prediksi Risiko Depresi",
            f"Masukkan {len(selected_features)} fitur utama hasil seleksi Chi-Square untuk menguji prediksi model Decision Tree.",
        )

        non_selected_features = [f for f in all_features if f not in selected_features]
        input_values: dict = {}

        with st.form("prediction_form"):
            st.markdown("#### Fitur Utama (Memengaruhi Keputusan Pohon)")
            cols = st.columns(2)
            for idx, col_name in enumerate(selected_features):
                with cols[idx % 2]:
                    if col_name in cat_cols:
                        options = label_mappings[col_name]
                        default_val = build_clf_default(col_name, artifacts, df_hasil)
                        default_idx = options.index(default_val) if default_val in options else 0
                        input_values[col_name] = st.selectbox(
                            col_name, options, index=default_idx, key=f"sel_{col_name}"
                        )
                    else:
                        rng = numeric_ranges[col_name]
                        min_v = float(rng["min"])
                        max_v = float(rng["max"]) if float(rng["max"]) > min_v else min_v + 1.0
                        med_v = float(np.clip(rng["median"], min_v, max_v))
                        ref_series = df_hasil[col_name] if col_name in df_hasil.columns else None
                        if is_integer_like_feature(col_name, ref_series):
                            input_values[col_name] = st.number_input(
                                col_name,
                                min_value=min_v,
                                max_value=max_v,
                                value=float(round(med_v)),
                                step=1.0,
                                format="%.0f",
                                key=f"num_{col_name}",
                            )
                        else:
                            input_values[col_name] = st.number_input(
                                col_name,
                                min_value=min_v,
                                max_value=max_v,
                                value=round(med_v, 2),
                                step=0.05,
                                format="%.2f",
                                key=f"num_{col_name}",
                            )

            if non_selected_features:
                with st.expander("Atur fitur non-terpilih (opsional — tidak dipakai oleh pohon final)"):
                    opt_cols = st.columns(2)
                    for idx, col_name in enumerate(non_selected_features):
                        with opt_cols[idx % 2]:
                            if col_name in cat_cols:
                                options = label_mappings[col_name]
                                default_val = build_clf_default(col_name, artifacts, df_hasil)
                                default_idx = options.index(default_val) if default_val in options else 0
                                input_values[col_name] = st.selectbox(
                                    col_name, options, index=default_idx, key=f"opt_sel_{col_name}"
                                )
                            else:
                                rng = numeric_ranges[col_name]
                                min_v = float(rng["min"])
                                max_v = float(rng["max"]) if float(rng["max"]) > min_v else min_v + 1.0
                                med_v = float(np.clip(rng["median"], min_v, max_v))
                                input_values[col_name] = st.number_input(
                                    col_name,
                                    min_value=min_v,
                                    max_value=max_v,
                                    value=round(med_v, 2),
                                    step=0.5,
                                    key=f"opt_num_{col_name}",
                                )

            submitted = st.form_submit_button("Jalankan Prediksi", width="stretch")

        if submitted:
            res_slot = st.empty()
            show_skeleton(res_slot, bars=2, cards=False)
            time.sleep(0.45)

            try:
                complete_row = {
                    feat: input_values.get(feat, build_clf_default(feat, artifacts, df_hasil))
                    for feat in all_features
                }
                row_df = pd.DataFrame([complete_row])
                for c in cat_cols:
                    row_df[c] = encoders[c].transform(row_df[c].astype(str))
                for c in num_cols:
                    row_df[c] = pd.to_numeric(row_df[c], errors="coerce").fillna(numeric_ranges[c]["median"])

                row_df = row_df[all_features]
                X_sel = selector.transform(row_df)

                pred_class = int(model.predict(X_sel)[0])
                proba_arr = model.predict_proba(X_sel)[0]
                model_classes = [int(c) for c in model.classes_]
                proba_dict = {cls: float(p) for cls, p in zip(model_classes, proba_arr)}
                prob_depresi = proba_dict.get(1, 0.0)
                prob_tidak = proba_dict.get(0, 0.0)
                label_text = target_labels.get(pred_class, str(pred_class))

                res_slot.empty()
                box_class = "result-box result-box-high" if pred_class == 1 else "result-box result-box-low"
                status_color = "#FF6B2B" if pred_class == 1 else "#22C55E"

                st.markdown(
                    f'<div class="{box_class}">'
                    f'<div class="accent-pill">HASIL SIMULASI MODEL</div>'
                    f'<div class="result-status" style="color:{status_color};">'
                    f"Prediksi: {label_text} (Kelas {pred_class})</div>"
                    f'<p class="result-prob">'
                    f"Probabilitas Depresi (1): <b>{prob_depresi*100:.2f}%</b> &nbsp;|&nbsp; "
                    f"Probabilitas Tidak Depresi (0): <b>{prob_tidak*100:.2f}%</b></p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.progress(
                    min(max(prob_depresi, 0.0), 1.0),
                    text=f"Tingkat probabilitas kelas Depresi: {prob_depresi*100:.1f}%",
                )
                st.caption(
                    "Catatan: Output ini adalah hasil simulasi model machine learning berbasis dataset akademik, "
                    "bukan alat diagnosis medis atau klinis."
                )
            except Exception as exc:
                res_slot.empty()
                st.error("Terjadi kesalahan saat melakukan prediksi.")
                st.code(str(exc), language="text")

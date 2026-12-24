import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.tree import plot_tree

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Burnout & Depression Classification",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "classification_data.joblib"
CSV_PATH = BASE_DIR / "hasil_klasifikasi.csv"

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
        "Pastikan versi `scikit-learn` dan `joblib` di `requirements.txt` sama persis dengan Colab.\n\n"
        f"Detail error: `{exc}`"
    )
    st.stop()

loader_slot.empty()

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

# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
with st.sidebar:
    st.markdown(
        '<div class="brand-box">'
        '<p class="brand-title">🔥 Student Depression ML</p>'
        '<p class="brand-sub">Decision Tree • SMOTE • Chi-Square</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigasi Dashboard",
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
        st.caption("  \n".join(f"`{k}=={v}`" for k, v in versions.items()))

# ==============================================================================
# HALAMAN 1 — RINGKASAN & EVALUASI
# ==============================================================================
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
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Oranges",
            cbar=False,
            xticklabels=tick_names,
            yticklabels=tick_names,
            linewidths=1.5,
            linecolor="#1C1C1C",
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax_cm,
        )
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
        else:
            st.info("Data perbandingan skenario tidak tersedia pada file artifact.")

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
    if actual_depth > 1:
        view_depth = st.slider(
            "Kedalaman tampilan pohon (depth)",
            min_value=1,
            max_value=min(actual_depth, 5),
            value=min(3, actual_depth),
        )
    else:
        view_depth = 1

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
                    default_val = build_default_value(col_name, artifacts, df_hasil)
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
                            default_val = build_default_value(col_name, artifacts, df_hasil)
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
                feat: input_values.get(feat, build_default_value(feat, artifacts, df_hasil))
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
            st.error(f"Terjadi kesalahan saat melakukan prediksi: `{exc}`")

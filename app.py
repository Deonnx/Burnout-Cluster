import time
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Machine Learning",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = ["#ff6b00", "#3874ff", "#25b003", "#e5780b", "#854fff"]

if "menu" not in st.session_state:
    st.session_state.menu = "Dashboard Overview"
if "show_skeleton" not in st.session_state:
    st.session_state.show_skeleton = True

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f111a;
        color: #f1f5f9;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
    [data-testid="stWidgetLabel"] p {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #141824;
        border-right: 1px solid #242b3d;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] button[kind="secondary"] {
        background-color: #1b2132;
        color: #f1f5f9;
        border: 1px solid #242b3d;
        border-radius: 8px;
        justify-content: flex-start;
        font-weight: 500;
        padding: 0.55rem 0.9rem;
    }
    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #252d44;
        border-color: #ff6b00;
    }
    [data-testid="stSidebar"] button[kind="primary"] {
        background-color: #ff6b00;
        color: #ffffff;
        border: 1px solid #ff6b00;
        border-radius: 8px;
        justify-content: flex-start;
        font-weight: 600;
        padding: 0.55rem 0.9rem;
    }
    [data-testid="stDataFrame"] {
        --gdg-bg-cell: #1a2030;
        --gdg-bg-cell-medium: #20273a;
        --gdg-bg-header: #252e44;
        --gdg-bg-header-has-focus: #2e3954;
        --gdg-bg-header-hovered: #2e3954;
        --gdg-text-dark: #f8fafc;
        --gdg-text-medium: #e2e8f0;
        --gdg-text-light: #cbd5e1;
        --gdg-text-header: #ffffff;
        --gdg-border-color: #2f3a54;
        --gdg-horizontal-border-color: #2f3a54;
    }
    .brand-title {
        font-size: 1.4rem;
        font-weight: 800;
        color: #ffffff;
    }
    .brand-title span {
        color: #ff6b00;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-bottom: 0.8rem;
    }
    .nav-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1rem 0 0.45rem 0;
    }
    .kpi-card {
        background-color: #141824;
        border: 1px solid #242b3d;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .kpi-title {
        font-size: 0.76rem;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0.25rem 0;
    }
    .kpi-badge {
        display: inline-block;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 6px;
        background: rgba(56, 116, 255, 0.16);
        color: #6090ff;
    }
    .kpi-badge.green {
        background: rgba(37, 176, 3, 0.16);
        color: #4cd964;
    }
    .kpi-badge.orange {
        background: rgba(255, 107, 0, 0.16);
        color: #ff8c38;
    }
    .card-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
    }
    .card-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-bottom: 0.5rem;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }

    /* --- SKELETON SHIMMER ANIMATION --- */
    @keyframes shimmer {
        0% { background-position: -600px 0; }
        100% { background-position: 600px 0; }
    }
    .skel-box {
        background: linear-gradient(90deg, #1a2030 25%, #262f47 50%, #1a2030 75%);
        background-size: 1200px 100%;
        animation: shimmer 1.4s infinite linear;
        border-radius: 6px;
    }
    .skel-card {
        background-color: #141824;
        border: 1px solid #242b3d;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_skeleton():
    st.markdown(
        '<div class="skel-box" style="width:240px;height:28px;margin-bottom:8px;"></div>'
        '<div class="skel-box" style="width:420px;height:14px;margin-bottom:20px;"></div>',
        unsafe_allow_html=True,
    )
    s_cols = st.columns(4)
    for col in s_cols:
        with col:
            st.markdown(
                '<div class="skel-card">'
                '<div class="skel-box" style="width:55%;height:12px;margin-bottom:12px;"></div>'
                '<div class="skel-box" style="width:75%;height:28px;margin-bottom:12px;"></div>'
                '<div class="skel-box" style="width:45%;height:18px;"></div>'
                '</div>',
                unsafe_allow_html=True,
            )
    c_left, c_right = st.columns([1.65, 1])
    with c_left:
        st.markdown(
            '<div class="skel-card">'
            '<div class="skel-box" style="width:40%;height:16px;margin-bottom:8px;"></div>'
            '<div class="skel-box" style="width:65%;height:12px;margin-bottom:16px;"></div>'
            '<div class="skel-box" style="width:100%;height:310px;"></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            '<div class="skel-card">'
            '<div class="skel-box" style="width:50%;height:16px;margin-bottom:8px;"></div>'
            '<div class="skel-box" style="width:70%;height:12px;margin-bottom:16px;"></div>'
            '<div class="skel-box" style="width:100%;height:310px;"></div>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_kpi(title, value, badge, color=""):
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<span class="kpi-badge {color}">{badge}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, show_legend=True):
    fig.update_layout(
        margin=dict(l=10, r=10, t=15, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f1f5f9"),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    fig.update_xaxes(gridcolor="#242b3d", zerolinecolor="#242b3d")
    fig.update_yaxes(gridcolor="#242b3d", zerolinecolor="#242b3d")
    return fig


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv("hasil_clustering.csv")


@st.cache_resource(show_spinner=False)
def load_artifacts():
    return joblib.load("cluster_artifacts.joblib")


# --- SIDEBAR NAVIGASI ---
with st.sidebar:
    st.markdown(
        '<div class="brand-title">Machine <span>Learning</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-sub">Clustering Analytics Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nav-label">Menu Dashboard</div>', unsafe_allow_html=True)
    nav_items = [
        ("Dashboard Overview", "📊"),
        ("Analisis Fitur & Profil", "📈"),
        ("Data Hasil Klaster", "📋"),
    ]
    for label, icon in nav_items:
        is_active = st.session_state.menu == label
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            f"{icon}  {label}",
            key=f"btn_{label}",
            type=btn_type,
            use_container_width=True,
        ):
            st.session_state.menu = label
            st.session_state.show_skeleton = True
            st.rerun()

# --- WADAH SKELETON LOADER ---
skeleton_holder = st.empty()
if st.session_state.show_skeleton:
    with skeleton_holder.container():
        render_skeleton()

df = load_data()
art = load_artifacts()
kmeans = art["kmeans"]
pca = art["pca"]

with st.sidebar:
    st.markdown('<div class="nav-label">Filter Kluster</div>', unsafe_allow_html=True)
    clusters = sorted(df["Cluster"].unique().tolist())
    selected = st.multiselect(
        "Kluster",
        options=clusters,
        default=clusters,
        format_func=lambda x: f"Kluster {x}",
        label_visibility="collapsed",
    )

if st.session_state.show_skeleton:
    time.sleep(0.45)
    skeleton_holder.empty()
    st.session_state.show_skeleton = False

if not selected:
    st.warning("Pilih minimal satu kluster pada filter di sidebar.")
    st.stop()

df_f = df[df["Cluster"].isin(selected)]
menu = st.session_state.menu

if menu == "Dashboard Overview":
    st.markdown("### Machine Learning")
    st.caption(
        "Visualisasi performa klasterisasi K-Means, proyeksi PCA 2D, dan karakteristik tiap kelompok."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("TOTAL DATA TERFILTER", f"{len(df_f):,}", f"Dari {len(df):,} total sampel")
    with k2:
        render_kpi("JUMLAH KLASTER (K)", f"{kmeans.n_clusters} Kluster", "K-Means Clustering", "green")
    with k3:
        render_kpi("SILHOUETTE SCORE", f"{art['sil_score']:.4f}", "Metrik Separasi Kluster", "orange")
    with k4:
        render_kpi("DAVIES-BOULDIN INDEX", f"{art['db_score']:.4f}", "Semakin rendah semakin baik")

    col_l, col_r = st.columns([1.65, 1])

    with col_l:
        with st.container(border=True):
            pc1, pc2 = art["var_ratio"][0], art["var_ratio"][1]
            st.markdown(
                '<div class="card-title">Peta Sebaran Kluster (PCA 2D)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="card-sub">PC1 ({pc1:.1f}% variance) vs PC2 ({pc2:.1f}% variance) & Centroid</div>',
                unsafe_allow_html=True,
            )
            df_plot = df_f.copy()
            df_plot["Kluster"] = "Kluster " + df_plot["Cluster"].astype(str)
            fig_pca = px.scatter(
                df_plot,
                x="PCA1",
                y="PCA2",
                color="Kluster",
                hover_data=art["num_cols"][:3],
                color_discrete_sequence=PALETTE,
                opacity=0.78,
                height=350,
            )
            c_pca = pca.transform(kmeans.cluster_centers_)
            fig_pca.add_trace(
                go.Scatter(
                    x=c_pca[:, 0],
                    y=c_pca[:, 1],
                    mode="markers+text",
                    marker=dict(
                        color="#ffffff",
                        size=12,
                        symbol="x",
                        line=dict(width=2, color="#141824"),
                    ),
                    text=[f"C{i}" for i in range(len(c_pca))],
                    textposition="top center",
                    name="Centroid",
                )
            )
            st.plotly_chart(style_fig(fig_pca), use_container_width=True)

    with col_r:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Proporsi Anggota Kluster</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="card-sub">Distribusi jumlah data tiap kluster</div>',
                unsafe_allow_html=True,
            )
            cnt = df_f["Cluster"].value_counts().sort_index().reset_index()
            cnt.columns = ["Cluster", "Jumlah"]
            cnt["Label"] = "Kluster " + cnt["Cluster"].astype(str)
            fig_pie = px.pie(
                cnt,
                values="Jumlah",
                names="Label",
                hole=0.58,
                color_discrete_sequence=PALETTE,
                height=350,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(style_fig(fig_pie, show_legend=False), use_container_width=True)

    col_b1, col_b2 = st.columns(2)

    with col_b1:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Heatmap Rata-Rata Fitur</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="card-sub">Perbandingan indikator numerik utama antar kluster</div>',
                unsafe_allow_html=True,
            )
            prof = df_f.groupby("Cluster")[art["num_cols"]].mean().iloc[:, :10]
            prof_norm = pd.DataFrame(
                MinMaxScaler().fit_transform(prof),
                index=[f"Kluster {i}" for i in prof.index],
                columns=prof.columns,
            )
            fig_heat = px.imshow(
                prof_norm,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                height=330,
            )
            fig_heat.update_traces(text=prof.round(1).values, texttemplate="%{text}")
            fig_heat.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_heat, show_legend=False), use_container_width=True)

    with col_b2:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Komposisi Kategori per Kluster</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="card-sub">Proporsi kategori di setiap kluster (%)</div>',
                unsafe_allow_html=True,
            )
            cols_cat = art["target_cols"] if art["target_cols"] else art["cat_cols"]
            kolom = st.selectbox("Pilih Kolom:", options=cols_cat, label_visibility="collapsed")
            ct = pd.crosstab(df_f["Cluster"], df_f[kolom], normalize="index").reset_index()
            ct_m = ct.melt(id_vars="Cluster", var_name=kolom, value_name="Proporsi")
            ct_m["Persentase"] = ct_m["Proporsi"] * 100
            ct_m["Kluster"] = "Kluster " + ct_m["Cluster"].astype(str)
            fig_bar = px.bar(
                ct_m,
                x="Kluster",
                y="Persentase",
                color=kolom,
                barmode="stack",
                color_discrete_sequence=PALETTE,
                height=285,
            )
            st.plotly_chart(style_fig(fig_bar), use_container_width=True)

elif menu == "Analisis Fitur & Profil":
    st.markdown("### Machine Learning — Analisis Fitur & Profil")
    st.caption("Bandingkan distribusi tiap indikator numerik serta tabel rata-rata lengkap antar kluster.")

    with st.container(border=True):
        c1, c2 = st.columns(2)
        fitur = c1.selectbox("Pilih Fitur Numerik:", options=art["num_cols"])
        tipe = c2.radio("Jenis Grafik:", ["Box Plot", "Violin Plot"], horizontal=True)
        df_box = df_f.copy()
        df_box["Kluster"] = "Kluster " + df_box["Cluster"].astype(str)

        if tipe == "Box Plot":
            fig_d = px.box(
                df_box,
                x="Kluster",
                y=fitur,
                color="Kluster",
                color_discrete_sequence=PALETTE,
                height=370,
            )
        else:
            fig_d = px.violin(
                df_box,
                x="Kluster",
                y=fitur,
                color="Kluster",
                box=True,
                color_discrete_sequence=PALETTE,
                height=370,
            )
        st.plotly_chart(style_fig(fig_d, show_legend=False), use_container_width=True)

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Tabel Rata-Rata Seluruh Fitur Numerik</div>',
            unsafe_allow_html=True,
        )
        prof_full = df_f.groupby("Cluster")[art["num_cols"]].mean().round(2)
        prof_full.index = [f"Kluster {i}" for i in prof_full.index]
        st.dataframe(prof_full.T, use_container_width=True, height=400)

elif menu == "Data Hasil Klaster":
    st.markdown("### Machine Learning — Dataset Hasil Klasterisasi")
    st.caption("Tabel data lengkap beserta label kluster hasil model K-Means.")

    with st.container(border=True):
        res_df = df_f.drop(columns=["PCA1", "PCA2"], errors="ignore")
        c_info, c_dl = st.columns([3, 1])
        c_info.write(f"Menampilkan **{len(res_df):,}** baris data.")
        c_dl.download_button(
            "Download CSV",
            data=res_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_clustering_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(res_df, use_container_width=True, height=500)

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

PALETTE = ["#3874ff", "#ff6b00", "#25b003", "#e5780b", "#854fff"]

if "menu" not in st.session_state:
    st.session_state.menu = "Dashboard Overview"

@st.cache_data
def load_data():
    return pd.read_csv("hasil_clustering.csv")

@st.cache_resource
def load_artifacts():
    return joblib.load("cluster_artifacts.joblib")

df = load_data()
art = load_artifacts()
kmeans = art["kmeans"]
pca = art["pca"]

with st.sidebar:
    st.markdown(
        '<div class="brand-title">Machine <span>Learning</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-sub">Clustering Analytics Dashboard</div>',
        unsafe_allow_html=True,
    )

    dark_mode = st.toggle("Dark Mode", value=False)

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
            st.rerun()

    st.markdown('<div class="nav-label">Filter Kluster</div>', unsafe_allow_html=True)
    clusters = sorted(df["Cluster"].unique().tolist())
    selected = st.multiselect(
        "Kluster",
        options=clusters,
        default=clusters,
        format_func=lambda x: f"Kluster {x}",
        label_visibility="collapsed",
    )

if dark_mode:
    bg_app = "#0f111a"
    bg_side = "#141824"
    bg_card = "#141824"
    border_col = "#242b3d"
    txt_main = "#f1f5f9"
    txt_sub = "#94a3b8"
    btn_sec_bg = "#1b2132"
    btn_sec_hover = "#252d44"
    grid_col = "#242b3d"
    centroid_col = "#ffffff"
    df_css = """
        --gdg-bg-cell: #181d2c;
        --gdg-bg-cell-medium: #1e2436;
        --gdg-bg-header: #22293d;
        --gdg-bg-header-has-focus: #2a334d;
        --gdg-bg-header-hovered: #2a334d;
        --gdg-text-dark: #f8fafc;
        --gdg-text-medium: #cbd5e1;
        --gdg-text-light: #94a3b8;
        --gdg-text-header: #ffffff;
        --gdg-border-color: #2d364f;
        --gdg-horizontal-border-color: #2d364f;
    """
else:
    bg_app = "#f5f7fa"
    bg_side = "#ffffff"
    bg_card = "#ffffff"
    border_col = "#e2e8f0"
    txt_main = "#0f172a"
    txt_sub = "#64748b"
    btn_sec_bg = "#f1f5f9"
    btn_sec_hover = "#e2e8f0"
    grid_col = "#e2e8f0"
    centroid_col = "#0f172a"
    df_css = """
        --gdg-bg-cell: #ffffff;
        --gdg-bg-cell-medium: #f8fafc;
        --gdg-bg-header: #f1f5f9;
        --gdg-bg-header-has-focus: #e2e8f0;
        --gdg-bg-header-hovered: #e2e8f0;
        --gdg-text-dark: #0f172a;
        --gdg-text-medium: #334155;
        --gdg-text-light: #64748b;
        --gdg-text-header: #0f172a;
        --gdg-border-color: #e2e8f0;
        --gdg-horizontal-border-color: #e2e8f0;
    """

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {bg_app};
        color: {txt_main};
    }}
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {{
        color: {txt_main};
    }}
    [data-testid="stSidebar"] {{
        background-color: {bg_side};
        border-right: 1px solid {border_col};
    }}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {{
        color: {txt_main};
    }}
    [data-testid="stSidebar"] button[kind="secondary"] {{
        background-color: {btn_sec_bg};
        color: {txt_main};
        border: 1px solid {border_col};
        border-radius: 8px;
        justify-content: flex-start;
        font-weight: 500;
        padding: 0.55rem 0.9rem;
    }}
    [data-testid="stSidebar"] button[kind="secondary"]:hover {{
        background-color: {btn_sec_hover};
        border-color: #3874ff;
    }}
    [data-testid="stSidebar"] button[kind="primary"] {{
        background-color: #3874ff;
        color: #ffffff;
        border: 1px solid #3874ff;
        border-radius: 8px;
        justify-content: flex-start;
        font-weight: 600;
        padding: 0.55rem 0.9rem;
    }}
    [data-testid="stDataFrame"] {{
        {df_css}
    }}
    .brand-title {{
        font-size: 1.4rem;
        font-weight: 800;
        color: {txt_main};
    }}
    .brand-title span {{
        color: #3874ff;
    }}
    .brand-sub {{
        font-size: 0.78rem;
        color: {txt_sub};
        margin-bottom: 0.8rem;
    }}
    .nav-label {{
        font-size: 0.7rem;
        font-weight: 700;
        color: {txt_sub};
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1rem 0 0.45rem 0;
    }}
    .kpi-card {{
        background-color: {bg_card};
        border: 1px solid {border_col};
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }}
    .kpi-title {{
        font-size: 0.76rem;
        color: {txt_sub};
        font-weight: 600;
    }}
    .kpi-value {{
        font-size: 1.6rem;
        font-weight: 700;
        color: {txt_main};
        margin: 0.25rem 0;
    }}
    .kpi-badge {{
        display: inline-block;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 6px;
        background: rgba(56, 116, 255, 0.14);
        color: #3874ff;
    }}
    .kpi-badge.green {{
        background: rgba(37, 176, 3, 0.14);
        color: #25b003;
    }}
    .kpi-badge.orange {{
        background: rgba(255, 107, 0, 0.14);
        color: #ff6b00;
    }}
    .card-title {{
        font-size: 1rem;
        font-weight: 700;
        color: {txt_main};
    }}
    .card-sub {{
        font-size: 0.78rem;
        color: {txt_sub};
        margin-bottom: 0.5rem;
    }}
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }}
    </style>
    """,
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
        font=dict(color=txt_main),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    fig.update_xaxes(gridcolor=grid_col, zerolinecolor=grid_col)
    fig.update_yaxes(gridcolor=grid_col, zerolinecolor=grid_col)
    return fig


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
                        color=centroid_col,
                        size=12,
                        symbol="x",
                        line=dict(width=2, color=bg_card),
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

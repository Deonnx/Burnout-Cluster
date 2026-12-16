import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Burnout Cluster Search Engine", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("hasil_clustering.csv")

@st.cache_resource
def load_artifacts():
    return joblib.load("cluster_artifacts.joblib")

df = load_data()
art = load_artifacts()
scaler, kmeans, pca = art["scaler"], art["kmeans"], art["pca"]

st.title("Burnout Cluster Search Engine & Analytics")
st.caption("Masukkan parameter query untuk mengecek masuk ke kluster mana atau cari data pada dataset.")

with st.container(border=True):
    st.subheader("Cek Kluster Query")
    with st.form("query_form"):
        all_features = art["num_cols"] + art["cat_cols"]
        cols_ui = st.columns(3)
        user_input = {}

        for idx, col in enumerate(all_features):
            with cols_ui[idx % 3]:
                if col in art["num_cols"]:
                    s = art["num_stats"][col]
                    user_input[col] = st.number_input(
                        col, min_value=s["min"], max_value=s["max"], value=s["median"]
                    )
                else:
                    user_input[col] = st.selectbox(col, options=art["cat_options"][col])

        submitted = st.form_submit_button("Cari Kluster Query", type="primary", use_container_width=True)

query_pca, pred_cluster = None, None

if submitted:
    q_df = pd.DataFrame([user_input])
    q_enc = pd.get_dummies(q_df, columns=art["cat_cols"], drop_first=False, dtype=int)
    q_aligned = q_enc.reindex(columns=art["encoded_columns"], fill_value=0)
    q_scaled = scaler.transform(q_aligned)

    pred_cluster = int(kmeans.predict(q_scaled)[0])
    query_pca = pca.transform(q_scaled)[0]
    distances = kmeans.transform(q_scaled)[0]
    dist_text = " | ".join([f"Kluster {i}: {d:.2f}" for i, d in enumerate(distances)])

    st.success(f"Hasil Query: Data ini masuk ke dalam **Kluster {pred_cluster}**")
    st.info(f"Jarak ke masing-masing Centroid: {dist_text}")

tab1, tab2, tab3 = st.tabs(["Peta Sebaran Kluster (PCA)", "Cari Data di Dataset", "Profil & Evaluasi Kluster"])

with tab1:
    df_plot = df.copy()
    df_plot["Cluster_Label"] = "Kluster " + df_plot["Cluster"].astype(str)
    fig = px.scatter(
        df_plot,
        x="PCA1",
        y="PCA2",
        color="Cluster_Label",
        hover_data=art["num_cols"][:4],
        title="Proyeksi Sebaran Kluster (PCA 2D)",
        labels={
            "PCA1": f"PC 1 ({art['var_ratio'][0]:.1f}% Variance)",
            "PCA2": f"PC 2 ({art['var_ratio'][1]:.1f}% Variance)",
            "Cluster_Label": "Kluster",
        },
        opacity=0.75,
    )
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    fig.add_trace(go.Scatter(
        x=centroids_pca[:, 0],
        y=centroids_pca[:, 1],
        mode="markers+text",
        marker=dict(color="black", size=14, symbol="x"),
        text=[f"C{i}" for i in range(len(centroids_pca))],
        textposition="top center",
        name="Centroid",
    ))
    if query_pca is not None:
        fig.add_trace(go.Scatter(
            x=[query_pca[0]],
            y=[query_pca[1]],
            mode="markers+text",
            marker=dict(color="#FF6B00", size=20, symbol="star"),
            text=[f"Query (Kluster {pred_cluster})"],
            textposition="top center",
            name="Query Anda",
        ))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    col_s, col_f = st.columns([3, 1])
    keyword = col_s.text_input("Ketik kata kunci atau nilai untuk mencari baris data:")
    pilih_kluster = col_f.multiselect(
        "Filter Kluster:", sorted(df["Cluster"].unique()), default=sorted(df["Cluster"].unique())
    )
    res = df[df["Cluster"].isin(pilih_kluster)]
    if keyword:
        res = res[res.astype(str).apply(lambda r: r.str.contains(keyword, case=False).any(), axis=1)]
    st.write(f"Menampilkan **{len(res)}** data.")
    st.dataframe(res.drop(columns=["PCA1", "PCA2"], errors="ignore"), use_container_width=True)

with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Kluster (k)", kmeans.n_clusters)
    c2.metric("Silhouette Score", f"{art['sil_score']:.4f}")
    c3.metric("Davies-Bouldin Index", f"{art['db_score']:.4f}")

    prof = df.groupby("Cluster")[art["num_cols"]].mean()
    prof_norm = pd.DataFrame(
        MinMaxScaler().fit_transform(prof),
        index=[f"Kluster {i}" for i in prof.index],
        columns=prof.columns,
    )
    fig_heat = px.imshow(
        prof_norm, color_continuous_scale="YlOrRd", aspect="auto",
        title="Heatmap Rata-Rata Fitur Tiap Kluster"
    )
    fig_heat.update_traces(text=prof.round(2).values, texttemplate="%{text}")
    st.plotly_chart(fig_heat, use_container_width=True)

    for t_col in art["target_cols"]:
        if t_col in df.columns:
            ct = pd.crosstab(df["Cluster"], df[t_col], normalize="index").reset_index()
            ct_melt = ct.melt(id_vars="Cluster", var_name=t_col, value_name="Proporsi")
            ct_melt["Persentase"] = ct_melt["Proporsi"] * 100
            fig_bar = px.bar(
                ct_melt, x="Cluster", y="Persentase", color=t_col, barmode="stack",
                title=f"Komposisi {t_col} per Kluster (%)"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

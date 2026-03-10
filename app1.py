import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Clustering Studio ✨", layout="wide")

# -------------------------------------------------
# GIRLY PREMIUM CSS
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #fff0f6, #ffe3ec, #fff6fb);
}
h1 {
    text-align: center;
    color: #c2185b;
    font-weight: 800;
}
h2, h3 {
    color: #ad1457;
}
.stButton>button {
    background-color: #f8bbd0;
    color: #880e4f;
    border-radius: 15px;
    font-weight: 600;
    border: none;
}
.stButton>button:hover {
    background-color: #f48fb1;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🎀 Clustering Studio 🎀")

# -------------------------------------------------
# CLUSTERING FUNCTION (UNCHANGED)
# -------------------------------------------------
def run_clustering(X, algorithm, params):
    if algorithm == "K-Means":
        model = KMeans(n_clusters=params["k"], random_state=42)
        labels = model.fit_predict(X)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"])
        labels = model.fit_predict(X)
    elif algorithm == "Agglomerative Clustering":
        model = AgglomerativeClustering(n_clusters=params["n_clusters"])
        labels = model.fit_predict(X)
    return model, labels

# -------------------------------------------------
# PREPROCESSING (UNCHANGED)
# -------------------------------------------------
def preprocess_data(data):
    data = data.copy()

    for col in data.columns:
        if data[col].nunique() == len(data):
            data = data.drop(columns=[col])

    numeric_cols = data.select_dtypes(include=np.number).columns
    categorical_cols = data.select_dtypes(exclude=np.number).columns

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    return preprocessor, data

# -------------------------------------------------
# UI
# -------------------------------------------------
uploaded_file = st.file_uploader("🌷 Upload your dataset (CSV)", type=["csv"])

algorithm = st.selectbox(
    "🎀 Choose Clustering Algorithm",
    ["K-Means", "DBSCAN", "Agglomerative Clustering"]
)

params = {}

if algorithm == "K-Means":
    params["k"] = st.number_input("Number of clusters (k)", min_value=2, value=3)

elif algorithm == "DBSCAN":
    params["eps"] = st.number_input("Epsilon (eps)", value=0.5)
    params["min_samples"] = st.number_input("Min Samples", min_value=1, value=5)

elif algorithm == "Agglomerative Clustering":
    params["n_clusters"] = st.number_input("Number of clusters", min_value=2, value=3)

run_button = st.button("💟 Run Clustering")

# -------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------
if uploaded_file is not None:

    raw_data = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(raw_data.head())

    if raw_data.shape[0] >= 2:

        preprocessor, clean_data = preprocess_data(raw_data)

        if run_button:

            X_processed = preprocessor.fit_transform(clean_data)
            if hasattr(X_processed, "toarray"):
                X_processed = X_processed.toarray()

            model, labels = run_clustering(X_processed, algorithm, params)

            # ---------------------------
            # PCA + INTERACTIVE PLOTLY
            # ---------------------------
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_processed)

            plot_df = pd.DataFrame({
                "Component 1": X_pca[:, 0],
                "Component 2": X_pca[:, 1],
                "Cluster": labels.astype(str)
            })

            fig = px.scatter(
                plot_df,
                x="Component 1",
                y="Component 2",
                color="Cluster",
                title="🌸 Interactive Cluster Visualization",
                color_discrete_sequence=px.colors.sequential.RdPu
            )

            st.plotly_chart(fig, use_container_width=True)

            # ---------------------------
            # SILHOUETTE
            # ---------------------------
            if len(set(labels)) > 1 and -1 not in set(labels):
                score = silhouette_score(X_processed, labels)
                st.success(f"💝 Silhouette Score: {score:.4f}")

            # ---------------------------
            # ELBOW METHOD (Auto Best K)
            # ---------------------------
            if algorithm == "K-Means":
                st.subheader("💎 Elbow Method")

                inertias = []
                k_range = range(2, 10)

                for k in k_range:
                    km = KMeans(n_clusters=k, random_state=42)
                    km.fit(X_processed)
                    inertias.append(km.inertia_)

                elbow_fig = px.line(
                    x=list(k_range),
                    y=inertias,
                    markers=True,
                    title="Elbow Curve",
                    color_discrete_sequence=["#d81b60"]
                )

                elbow_fig.update_layout(
                    xaxis_title="Number of Clusters",
                    yaxis_title="Inertia"
                )

                st.plotly_chart(elbow_fig, use_container_width=True)

            # ---------------------------
            # CLUSTER SUMMARY
            # ---------------------------
            clustered_data = clean_data.copy()
            clustered_data["Cluster"] = labels

            summary = clustered_data.groupby("Cluster").mean(numeric_only=True)
            st.subheader("💕 Cluster Summary")
            st.dataframe(summary)

            # ---------------------------
            # CLUSTER PROFILE TEXT
            # ---------------------------
            st.subheader("🌷 Cluster Profiles")

            for cluster_id in summary.index:
                profile = summary.loc[cluster_id]
                description = ", ".join(
                    [f"{col} ≈ {round(val,2)}" for col, val in profile.items()]
                )
                st.markdown(f"**Cluster {cluster_id}** → {description}")

            # ---------------------------
            # DOWNLOAD DATASET
            # ---------------------------
            st.subheader("💌 Download Clustered Dataset")

            csv = clustered_data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="clustered_dataset.csv",
                mime="text/csv"
            )

            # SAVE STATE
            st.session_state["model"] = model
            st.session_state["preprocessor"] = preprocessor
            st.session_state["algorithm"] = algorithm
            st.session_state["clean_data"] = clean_data
            st.session_state["summary"] = summary

# -------------------------------------------------
# DYNAMIC PREDICTION
# -------------------------------------------------
if "clean_data" in st.session_state:

    st.subheader("🌟 Predict New Data Point")

    clean_data = st.session_state["clean_data"]
    summary = st.session_state["summary"]

    input_values = {}

    for col in clean_data.columns:
        if clean_data[col].dtype == "object":
            options = clean_data[col].dropna().unique().tolist()
            input_values[col] = st.selectbox(f"{col}", options)
        else:
            input_values[col] = st.number_input(f"{col}", value=0.0)

    if st.button("💗 Predict Cluster"):

        model = st.session_state["model"]
        preprocessor = st.session_state["preprocessor"]

        input_df = pd.DataFrame([input_values])
        input_processed = preprocessor.transform(input_df)

        if hasattr(input_processed, "toarray"):
            input_processed = input_processed.toarray()

        cluster = model.predict(input_processed)[0]

        st.success(f" This point belongs to cluster {cluster}")

        if cluster in summary.index:
            st.dataframe(summary.loc[[cluster]])
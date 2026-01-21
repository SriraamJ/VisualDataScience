import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px

st.set_page_config(page_title="Video Game Visual Analytics", layout="wide")
st.title("🎮 Video Game Market Visual Analytics Dashboard")
st.markdown("PCA-based Market Segmentation with Coordinated Multiple Views")

@st.cache_data
def load_data():
    df = pd.read_csv("vgchartz-2024.csv")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date"].dt.year
    return df.dropna(subset=["year"])

df = load_data()

# ---------------- MODEL ----------------
features = ["na_sales", "jp_sales", "pal_sales", "other_sales", "total_sales"]
X = df[features].fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
df["PC1"], df["PC2"] = pca.fit_transform(X_scaled).T

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled).astype(str)

# ---------------- BRUSH (SELECTION CONTROL) ----------------
selected_cluster = st.selectbox(
    "Brush: Select a Market Cluster (Linked to All Views)",
    options=["All"] + sorted(df["Cluster"].unique().tolist())
)

if selected_cluster == "All":
    linked_df = df.copy()
else:
    linked_df = df[df["Cluster"] == selected_cluster]

# ---------------- VIEWS ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("PCA Market Map (Model View) (Click on the cluster legend to filter)")
    fig_pca = px.scatter(
        df,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data=["title", "console", "genre", "total_sales"],
        template="plotly_dark"
    )
    st.plotly_chart(fig_pca, use_container_width=True)

with col2:
    st.subheader("Total Sales Over Time (Linked View)")
    time_df = linked_df.groupby("year")["total_sales"].sum().reset_index()
    fig_time = px.line(time_df, x="year", y="total_sales", template="plotly_dark")
    st.plotly_chart(fig_time, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.subheader("Sales by Genre (Linked View)")
    genre_df = linked_df.groupby("genre")["total_sales"].sum().reset_index()
    fig_genre = px.bar(genre_df, x="genre", y="total_sales", template="plotly_dark")
    st.plotly_chart(fig_genre, use_container_width=True)

with col4:
    st.subheader("Console Market Share (Linked View)")
    console_df = (
        linked_df.groupby("console")["total_sales"]
        .sum().reset_index()
        .sort_values(by="total_sales", ascending=False)
        .head(10)
    )
    fig_console = px.bar(console_df, x="console", y="total_sales", template="plotly_dark")
    st.plotly_chart(fig_console, use_container_width=True)

# ---------------- TABLE ----------------
st.subheader("Top Games (Linked Detail View)")
st.dataframe(
    linked_df.sort_values("total_sales", ascending=False)[
        ["title", "console", "genre", "publisher", "year", "total_sales", "Cluster"]
    ].head(20),
    use_container_width=True
)

# ---------------- MODEL QUALITY VIEW ----------------
st.subheader("PCA Explained Variance")
var_df = pd.DataFrame({
    "Component": ["PC1", "PC2"],
    "Explained Variance Ratio": pca.explained_variance_ratio_
})

fig_var = px.bar(var_df, x="Component", y="Explained Variance Ratio", template="plotly_dark")
st.plotly_chart(fig_var, use_container_width=True)

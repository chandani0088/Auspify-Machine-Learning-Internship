
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "labeled_clusters.csv"
METRICS_PATH = ROOT / "outputs" / "figures" / "evaluation_metrics.csv"
PROFILE_PATH = ROOT / "outputs" / "figures" / "cluster_profile.csv"

st.set_page_config(
    page_title="Netflix Content Segmentation",
    page_icon="🎬",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("Netflix Content Segmentation Dashboard")
st.write("Explore Netflix content groups using K-Means clustering.")

# Dataset overview
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric("Number of Clusters", df["cluster"].nunique())

with col3:
    st.metric("Content Types", df["type"].nunique())

# Cluster distribution
st.header("Cluster Distribution")

cluster_counts = df["cluster_name"].value_counts()

fig, ax = plt.subplots(figsize=(10, 5))
cluster_counts.plot(kind="bar", ax=ax)
ax.set_xlabel("Cluster")
ax.set_ylabel("Number of Titles")
ax.set_title("Netflix Content Distribution")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# Cluster filter
st.header("Explore Clusters")

selected_cluster = st.selectbox(
    "Select a cluster",
    ["All Clusters"] + sorted(df["cluster_name"].unique().tolist())
)

if selected_cluster == "All Clusters":
    filtered_df = df
else:
    filtered_df = df[df["cluster_name"] == selected_cluster]

st.metric("Filtered Records", f"{len(filtered_df):,}")

# Content type distribution
st.subheader("Content Type Distribution")

type_counts = filtered_df["type"].value_counts()

fig, ax = plt.subplots(figsize=(7, 4))
type_counts.plot(kind="bar", ax=ax)
ax.set_xlabel("Content Type")
ax.set_ylabel("Count")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# Genre analysis
st.subheader("Top Genres")

genres = (
    filtered_df["listed_in"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

top_genres = genres.value_counts().head(10)

st.bar_chart(top_genres)

# Dataset preview
st.subheader("Content Preview")

st.dataframe(
    filtered_df.head(100),
    width="stretch"
)

# Model evaluation
st.header("Model Evaluation")

if METRICS_PATH.exists():
    metrics = pd.read_csv(METRICS_PATH)
    st.dataframe(metrics, width="stretch")
else:
    st.warning("Evaluation metrics file not found.")

# Cluster profile
st.header("Cluster Profiles")

if PROFILE_PATH.exists():
    profile = pd.read_csv(PROFILE_PATH)
    st.dataframe(profile, width="stretch")

st.success("Dashboard loaded successfully!")

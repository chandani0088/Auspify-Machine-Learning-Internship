
import streamlit as st
import pandas as pd
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Netflix Content Analytics",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"

INSIGHTS_PATH = BASE_DIR / "outputs" / "automated_business_insights.txt"

CLUSTER_PATH = BASE_DIR / "outputs" / "cluster_business_summary.csv"

METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"


# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Processed dataset not found.")

    return pd.read_csv(DATA_PATH)


try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

st.title("📊 Netflix Content Success Analytics")

st.caption(
    "Metadata-Based Business Intelligence "
    "and Machine Learning Dashboard"
)

st.divider()


# ==========================================
# 5. SIDEBAR FILTERS
# ==========================================

st.sidebar.title("Dashboard Filters")

content_types = st.sidebar.multiselect(
    "Select Content Type",
    options=sorted(df["type"].dropna().unique()),
    default=sorted(df["type"].dropna().unique())
)

filtered_df = df[df["type"].isin(content_types)]

if filtered_df.empty:
    st.warning("Please select at least one content type.")
    st.stop()


# ==========================================
# 6. KPI CARDS
# ==========================================

st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Titles",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Movies",
    f"{(filtered_df['type'] == 'Movie').sum():,}"
)

col3.metric(
    "TV Shows",
    f"{(filtered_df['type'] == 'TV Show').sum():,}"
)

col4.metric(
    "Average Genres",
    f"{filtered_df['genre_count'].mean():.2f}"
)

st.divider()


# ==========================================
# 7. CONTENT TYPE DISTRIBUTION
# ==========================================

st.subheader("Content Type Distribution")

type_counts = filtered_df["type"].value_counts()

st.bar_chart(type_counts, width="stretch")


# ==========================================
# 8. YEARLY CONTENT ADDITIONS
# ==========================================

st.subheader("Yearly Content Additions")

yearly = (
    filtered_df.dropna(subset=["added_year"])
    .groupby("added_year")
    .size()
    .sort_index()
    .rename("Content Added")
)

st.bar_chart(yearly, width="stretch")


# ==========================================
# 9. TOP COUNTRIES
# ==========================================

st.subheader("Top 10 Countries")

countries = (
    filtered_df[filtered_df["country"] != "Not Given"]
    ["country"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
    .value_counts()
    .head(10)
)

if not countries.empty:
    st.bar_chart(countries, width="stretch")
else:
    st.info("No country information available.")


# ==========================================
# 10. TOP GENRES
# ==========================================

st.subheader("Top 10 Genres")

genres = (
    filtered_df["listed_in"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
    .value_counts()
    .head(10)
)

if not genres.empty:
    st.bar_chart(genres, width="stretch")
else:
    st.info("No genre information available.")


# ==========================================
# 11. AUTOMATED BUSINESS INSIGHTS
# ==========================================

st.divider()

st.subheader("🤖 Automated Business Insights")

if INSIGHTS_PATH.exists():

    with open(INSIGHTS_PATH, "r", encoding="utf-8") as file:
        insights = file.readlines()

    for line in insights:

        line = line.strip()

        if (
            line
            and line != "=" * 45
            and not line.startswith("NETFLIX")
        ):
            st.info(line)

else:
    st.warning("Business insights file not found.")


# ==========================================
# 12. ML-BASED CONTENT CLUSTERS
# ==========================================

st.divider()

st.subheader("🧠 ML-Based Content Clusters")

if CLUSTER_PATH.exists():

    cluster_df = pd.read_csv(CLUSTER_PATH)

    st.dataframe(
        cluster_df.round(2),
        width="stretch"
    )

    st.subheader("Cluster Distribution")

    if {"cluster", "total_titles"}.issubset(cluster_df.columns):

        cluster_chart = cluster_df.set_index("cluster")[
            "total_titles"
        ]

        st.bar_chart(cluster_chart, width="stretch")

    else:
        st.warning("Required cluster columns are missing.")

else:
    st.warning("Cluster summary file not found.")


# ==========================================
# 13. MODEL PERFORMANCE
# ==========================================

st.divider()

st.subheader("📈 Machine Learning Model Performance")

if METADATA_PATH.exists():

    import json

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algorithm",
        metadata["algorithm"]
    )

    col2.metric(
        "Number of Clusters",
        metadata["n_clusters"]
    )

    col3.metric(
        "Silhouette Score",
        f"{metadata['silhouette_score']:.4f}"
    )

else:
    st.warning("Model metadata not found.")


# ==========================================
# 14. DATASET PREVIEW
# ==========================================

st.divider()

st.subheader("Dataset Preview")

st.dataframe(
    filtered_df.head(100),
    width="stretch"
)


# ==========================================
# 15. PROJECT DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "Note: This dashboard analyzes Netflix content metadata "
    "and identifies content patterns using machine learning. "
    "It does not measure actual audience popularity, views, "
    "watch time, or revenue."
)

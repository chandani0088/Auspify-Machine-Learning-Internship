
import pandas as pd
import joblib

from pathlib import Path


# 1. Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"

MODEL_PATH = BASE_DIR / "artifacts" / "best_content_pattern_model.pkl"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load dataset and trained model

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

print("Dataset and model loaded successfully.")


# 3. Prepare model input

numerical_features = [
    "release_year",
    "duration_value",
    "genre_count",
    "country_count",
    "added_year",
    "added_month",
    "content_age"
]

categorical_features = [
    "type",
    "rating",
    "duration_type",
    "country"
]

feature_columns = numerical_features + categorical_features

X = df[feature_columns].copy()

for col in numerical_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X[col] = X[col].fillna(X[col].median())

for col in categorical_features:
    X[col] = X[col].fillna("Unknown").astype(str)


# 4. Generate cluster predictions

df["cluster"] = model.predict(X)

print("Cluster predictions generated.")


# 5. Create cluster-level summary

cluster_summary = (
    df.groupby("cluster")
    .agg(
        total_titles=("title", "count"),
        average_release_year=("release_year", "mean"),
        average_genres=("genre_count", "mean"),
        average_content_age=("content_age", "mean")
    )
    .reset_index()
)

cluster_summary["content_share_percent"] = (
    cluster_summary["total_titles"] / len(df) * 100
)

cluster_summary.to_csv(
    OUTPUT_DIR / "cluster_business_summary.csv",
    index=False
)


# 6. Generate automated insights

insights = []

total_titles = len(df)

movie_count = (df["type"] == "Movie").sum()
tv_count = (df["type"] == "TV Show").sum()

insights.append(
    f"Dataset contains {total_titles} Netflix titles."
)

if movie_count > tv_count:
    insights.append(
        f"Movies dominate the dataset with {movie_count} titles."
    )
else:
    insights.append(
        f"TV Shows dominate the dataset with {tv_count} titles."
    )


# Country insights

country_counts = (
    df[df["country"].notna() & (df["country"] != "Not Given")]
    ["country"]
    .value_counts()
)

if not country_counts.empty:
    top_country = country_counts.index[0]

    insights.append(
        f"{top_country} has the highest number of titles "
        f"({country_counts.iloc[0]})."
    )


# Genre insights

genre_counts = (
    df["listed_in"]
    .dropna()
    .str.split(", ")
    .explode()
    .value_counts()
)

if not genre_counts.empty:
    top_genre = genre_counts.index[0]

    insights.append(
        f"{top_genre} is the most frequently listed genre "
        f"with {genre_counts.iloc[0]} occurrences."
    )


# Cluster insights

largest_cluster = cluster_summary.loc[
    cluster_summary["total_titles"].idxmax()
]

smallest_cluster = cluster_summary.loc[
    cluster_summary["total_titles"].idxmin()
]

insights.append(
    f"Cluster {int(largest_cluster['cluster'])} is the largest "
    f"content group with {int(largest_cluster['total_titles'])} titles."
)

insights.append(
    f"Cluster {int(smallest_cluster['cluster'])} is the smallest "
    f"content group with {int(smallest_cluster['total_titles'])} titles."
)


# 7. Save automated insights

insights_path = OUTPUT_DIR / "automated_business_insights.txt"

with open(insights_path, "w", encoding="utf-8") as file:
    file.write("NETFLIX AUTOMATED BUSINESS INSIGHTS\n")
    file.write("=" * 45 + "\n\n")

    for index, insight in enumerate(insights, start=1):
        file.write(f"{index}. {insight}\n")


# 8. Display results

print("\nCLUSTER BUSINESS SUMMARY")
print(cluster_summary.round(2).to_string(index=False))

print("\nAUTOMATED BUSINESS INSIGHTS")

for index, insight in enumerate(insights, start=1):
    print(f"{index}. {insight}")

print("\nFiles saved successfully:")
print(OUTPUT_DIR / "cluster_business_summary.csv")
print(insights_path)

print("\nAutomated insights generation completed!")

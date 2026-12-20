
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "clustered_data.csv"
OUTPUT_PATH = ROOT / "outputs" / "figures" / "cluster_analysis.csv"


def analyze_clusters():
    df = pd.read_csv(DATA_PATH)

    # Cluster-wise content type distribution
    type_analysis = pd.crosstab(
        df["cluster"],
        df["type"],
        normalize="index"
    ) * 100

    # Most common genres in each cluster
    genre_analysis = (
        df.groupby("cluster")["listed_in"]
        .apply(
            lambda x: x.str.split(", ")
            .explode()
            .value_counts()
            .head(5)
            .to_dict()
        )
    )

    # Combine cluster statistics
    summary = df.groupby("cluster").agg(
        total_titles=("cluster", "size"),
        avg_release_year=("release_year", "mean"),
        avg_duration=("duration_value", "mean"),
        avg_genres=("genre_count", "mean")
    ).round(2)

    print("\nCLUSTER SUMMARY")
    print(summary)

    print("\nCONTENT TYPE DISTRIBUTION (%)")
    print(type_analysis.round(2))


    print("\nTOP GENRES IN EACH CLUSTER")

    for cluster_id, group in df.groupby("cluster"):
        all_genres = (
            group["listed_in"]
            .dropna()
            .str.split(",")
            .explode()
            .str.strip()
        )

        top_genres = all_genres.value_counts().head(5)

        print(f"\nCluster {cluster_id}:")
        print(top_genres.to_string())


if __name__ == "__main__":
    analyze_clusters()


import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "clustered_data.csv"
MODEL_PATH = ROOT / "artifacts" / "kmeans_segmentation.pkl"
OUTPUT_DIR = ROOT / "outputs" / "figures"


def create_visualizations():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    saved = joblib.load(MODEL_PATH)

    preprocessor = saved["preprocessor"]
    X = preprocessor.transform(df)

    # 1. Elbow Method
    inertias = []

    for k in range(2, 11):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        model.fit(X)
        inertias.append(model.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 11), inertias, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.xticks(range(2, 11))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_method.png")
    plt.close()

    # 2. Cluster Distribution
    cluster_counts = df["cluster"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    cluster_counts.plot(kind="bar")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Titles")
    plt.title("Netflix Content Cluster Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_distribution.png")
    plt.close()

    # 3. Reduce dimensions for 2D visualization
    svd = TruncatedSVD(n_components=2, random_state=42)
    reduced = svd.fit_transform(X)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=df["cluster"],
        cmap="viridis",
        s=10,
        alpha=0.6
    )
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title("Netflix Content Segmentation (2D)")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_visualization.png")
    plt.close()

    # 4. Cluster profile
    profile = df.groupby("cluster").agg(
        total_titles=("cluster", "size"),
        average_release_year=("release_year", "mean"),
        average_duration=("duration_value", "mean"),
        average_genres=("genre_count", "mean")
    ).round(2)

    profile.to_csv(OUTPUT_DIR / "cluster_profile.csv")

    print("Visualizations created successfully!")
    print("Saved files:", OUTPUT_DIR)
    print("\nCluster Profile:")
    print(profile)


if __name__ == "__main__":
    create_visualizations()

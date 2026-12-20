
import pandas as pd
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "segmentation_data.csv"
MODEL_PATH = ROOT / "artifacts" / "kmeans_segmentation.pkl"
RESULT_PATH = ROOT / "data" / "processed" / "clustered_data.csv"


def run_clustering():

    df = pd.read_csv(DATA_PATH)

    categorical_features = [
        "type",
        "country",
        "duration_type"
    ]

    numerical_features = [
        "release_year",
        "duration_value",
        "added_year",
        "added_month",
        "genre_count"
    ]

    # Preprocess categorical and numerical data
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "genres",
                TfidfVectorizer(max_features=100),
                "listed_in"
            )
        ]
    )

    X = preprocessor.fit_transform(df)

    print("Feature matrix shape:", X.shape)

    # Find optimal clusters using Elbow Method
    inertias = []

    for k in range(2, 11):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X)
        inertias.append(model.inertia_)

        print(f"K={k}, Inertia={model.inertia_:.2f}")

    # Train final KMeans model
    best_k = 5

    kmeans = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    # Calculate Silhouette Score
    score = silhouette_score(
        X,
        labels,
        sample_size=min(2000, X.shape[0]),
        random_state=42
    )

    print("\nSelected clusters:", best_k)
    print("Silhouette Score:", round(score, 4))

    df["cluster"] = labels

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "kmeans": kmeans
        },
        MODEL_PATH
    )

    df.to_csv(RESULT_PATH, index=False)

    print("\nClustering completed successfully!")
    print("Model saved:", MODEL_PATH)
    print("Clustered data saved:", RESULT_PATH)

    print("\nCluster distribution:")
    print(df["cluster"].value_counts().sort_index())


if __name__ == "__main__":
    run_clustering()

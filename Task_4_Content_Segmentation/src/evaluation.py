
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "segmentation_data.csv"
MODEL_PATH = ROOT / "artifacts" / "kmeans_segmentation.pkl"

OUTPUT_PATH = ROOT / "outputs" / "figures" / "k_comparison.csv"
METRICS_PATH = ROOT / "outputs" / "figures" / "evaluation_metrics.csv"


def compare_clusters():
    df = pd.read_csv(DATA_PATH)
    saved = joblib.load(MODEL_PATH)

    preprocessor = saved["preprocessor"]
    final_model = saved["kmeans"]

    X = preprocessor.transform(df)

    results = []

    # Compare different cluster counts
    for k in range(2, 11):
        print(f"Evaluating K={k}...")

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        score = silhouette_score(
            X,
            labels,
            sample_size=min(2000, X.shape[0]),
            random_state=42
        )

        results.append({
            "K": k,
            "Inertia": round(model.inertia_, 2),
            "Silhouette Score": round(score, 4)
        })

    comparison = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)

    print("\nK COMPARISON")
    print(comparison.to_string(index=False))

    best_k = int(
        comparison.loc[
            comparison["Silhouette Score"].idxmax(), "K"
        ]
    )

    print("\nHighest Silhouette Score K:", best_k)

    # Evaluate the final saved K-Means model
    final_labels = final_model.predict(X)

    final_score = silhouette_score(
        X,
        final_labels,
        sample_size=min(2000, X.shape[0]),
        random_state=42
    )

    final_metrics = pd.DataFrame([{
        "Algorithm": "K-Means",
        "Number of Clusters": final_model.n_clusters,
        "Inertia": round(final_model.inertia_, 2),
        "Silhouette Score": round(final_score, 4),
        "Total Records": len(df)
    }])

    final_metrics.to_csv(METRICS_PATH, index=False)

    print("\nFINAL MODEL EVALUATION")
    print(final_metrics.to_string(index=False))

    print("\nComparison saved:", OUTPUT_PATH)
    print("Final metrics saved:", METRICS_PATH)


if __name__ == "__main__":
    compare_clusters()


import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


# 1. Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load dataset

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


# 3. Select features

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


# 4. Feature preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

X_processed = preprocessor.fit_transform(X)

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

print("Processed features:", X_processed.shape)


# 5. Hyperparameter combinations

cluster_values = range(2, 9)
n_init_values = [10, 20, 30]

results = []

total_experiments = len(cluster_values) * len(n_init_values)

print("\nStarting optimization...")
print("Total experiments:", total_experiments)


# 6. Train and evaluate

for k in cluster_values:

    for n_init in n_init_values:

        print(f"\nTesting K={k}, n_init={n_init}")

        model = KMeans(
            n_clusters=k,
            n_init=n_init,
            random_state=42
        )

        labels = model.fit_predict(X_processed)

        silhouette = silhouette_score(
            X_processed,
            labels
        )

        davies_bouldin = davies_bouldin_score(
            X_processed,
            labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X_processed,
            labels
        )

        results.append({
            "n_clusters": k,
            "n_init": n_init,
            "inertia": model.inertia_,
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz
        })

        print("Silhouette:", round(silhouette, 4))


# 7. Compare results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="silhouette_score",
    ascending=False
)

print("\nTOP OPTIMIZATION RESULTS")
print(results_df.head(10).to_string(index=False))


# 8. Select best configuration

best_result = results_df.iloc[0]

print("\nBEST CONFIGURATION")
print("Clusters:", int(best_result["n_clusters"]))
print("n_init:", int(best_result["n_init"]))
print("Silhouette:", round(best_result["silhouette_score"], 4))


# 9. Save report

output_path = OUTPUT_DIR / "model_optimization_results.csv"

results_df.to_csv(output_path, index=False)

print("\nOptimization results saved:", output_path)
print("\nModel optimization completed successfully!")

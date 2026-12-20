
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.cluster import KMeans, Birch
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


# 1. Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
ARTIFACT_DIR = BASE_DIR / "artifacts"

OUTPUT_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR.mkdir(exist_ok=True)


# 2. Load dataset

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)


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

required_columns = numerical_features + categorical_features

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

X = df[required_columns].copy()

# Handle missing values
for col in numerical_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X[col] = X[col].fillna(X[col].median())

for col in categorical_features:
    X[col] = X[col].fillna("Unknown").astype(str)


# 4. Preprocessing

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

# Convert to dense array for evaluation and Gaussian Mixture
if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

print("\nFeature preprocessing completed")
print("Processed feature shape:", X_processed.shape)


# 5. Define multiple models

models = {
    "KMeans": KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ),

    "Gaussian Mixture": GaussianMixture(
        n_components=4,
        covariance_type="diag",
        random_state=42
    ),

    "Birch": Birch(
        n_clusters=4
    )
}


# 6. Train and evaluate models

results = []
trained_models = {}

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    if model_name == "Gaussian Mixture":
        model.fit(X_processed)
        labels = model.predict(X_processed)
    else:
        labels = model.fit_predict(X_processed)

    unique_clusters = np.unique(labels)

    if len(unique_clusters) < 2:
        print("Skipping metrics: only one cluster found.")
        continue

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
        "Model": model_name,
        "Clusters": len(unique_clusters),
        "Silhouette Score": silhouette,
        "Davies-Bouldin Score": davies_bouldin,
        "Calinski-Harabasz Score": calinski_harabasz
    })

    trained_models[model_name] = model

    print("Silhouette Score:", round(silhouette, 4))
    print("Davies-Bouldin Score:", round(davies_bouldin, 4))
    print("Calinski-Harabasz Score:", round(calinski_harabasz, 4))


# 7. Compare model results

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError("No model produced valid clustering results.")

results_df = results_df.sort_values(
    by="Silhouette Score",
    ascending=False
)

print("\nMODEL COMPARISON RESULTS")
print(results_df.to_string(index=False))


# 8. Save comparison report

results_path = OUTPUT_DIR / "model_comparison.csv"

results_df.to_csv(results_path, index=False)


# 9. Save best model with preprocessing

best_model_name = results_df.iloc[0]["Model"]

best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", trained_models[best_model_name])
])

model_path = ARTIFACT_DIR / "best_content_pattern_model.pkl"

joblib.dump(best_pipeline, model_path)


print("\nBest Model:", best_model_name)
print("Comparison report saved:", results_path)
print("Best model saved:", model_path)
print("\nModel comparison completed successfully!")

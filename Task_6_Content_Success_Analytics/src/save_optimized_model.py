
import pandas as pd
import json
import joblib

from pathlib import Path
from datetime import datetime

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


# Select features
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

features = numerical_features + categorical_features
X = df[features].copy()


# Preprocessing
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


# Optimized K-Means configuration
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)


# Complete ML pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", kmeans)
    ]
)


# Train model
print("\nTraining optimized model...")

model_pipeline.fit(X)

processed_data = model_pipeline.named_steps[
    "preprocessor"
].transform(X)

labels = model_pipeline.named_steps["model"].labels_

score = silhouette_score(processed_data, labels)


# Save model
model_path = ARTIFACT_DIR / "optimized_kmeans_pipeline.pkl"

joblib.dump(model_pipeline, model_path)


# Save model metadata
metadata = {
    "model_name": "Netflix Content Pattern Clustering",
    "algorithm": "KMeans",
    "n_clusters": 4,
    "n_init": 10,
    "random_state": 42,
    "silhouette_score": round(float(score), 4),
    "features": features,
    "training_records": len(df),
    "created_at": datetime.now().isoformat()
}

metadata_path = ARTIFACT_DIR / "model_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


print("\nModel training completed!")
print("Silhouette Score:", round(score, 4))
print("Model saved:", model_path)
print("Metadata saved:", metadata_path)

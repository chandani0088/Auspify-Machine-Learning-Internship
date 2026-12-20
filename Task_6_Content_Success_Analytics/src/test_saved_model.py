
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import silhouette_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"

MODEL_PATH = (
    BASE_DIR / "artifacts" / "optimized_kmeans_pipeline.pkl"
)


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


# Select the same features used during training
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


# Load saved model
model = joblib.load(MODEL_PATH)

print("\nSaved model loaded successfully!")


# Generate predictions
predictions = model.predict(X)

print("\nPredictions generated successfully!")

print("Total predictions:", len(predictions))

print("\nCluster distribution:")
print(pd.Series(predictions).value_counts().sort_index())


# Calculate silhouette score
processed_data = model.named_steps["preprocessor"].transform(X)

score = silhouette_score(processed_data, predictions)

print("\nSilhouette Score:", round(score, 4))


# Show sample predictions
result = df[["title", "type"]].copy()

result["predicted_cluster"] = predictions

print("\nSample predictions:")
print(result.head(10))


print("\nModel testing completed successfully!")

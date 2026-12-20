
import json
import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"

MODEL_PATH = BASE_DIR / "artifacts" / "optimized_kmeans_pipeline.pkl"

METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"

INSIGHTS_PATH = BASE_DIR / "outputs" / "automated_business_insights.txt"

CLUSTER_PATH = BASE_DIR / "outputs" / "cluster_business_summary.csv"


def test_processed_dataset_exists():
    assert DATA_PATH.exists()


def test_processed_dataset_structure():
    df = pd.read_csv(DATA_PATH)

    assert len(df) == 8790
    assert "title" in df.columns
    assert "type" in df.columns
    assert "genre_count" in df.columns


def test_model_artifact_exists():
    assert MODEL_PATH.exists()


def test_model_can_be_loaded():
    model = joblib.load(MODEL_PATH)

    assert model is not None
    assert "preprocessor" in model.named_steps
    assert "model" in model.named_steps


def test_model_predictions():
    df = pd.read_csv(DATA_PATH)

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

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(df[features])

    assert len(predictions) == len(df)
    assert set(predictions) == {0, 1, 2, 3}


def test_model_metadata():
    assert METADATA_PATH.exists()

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["algorithm"] == "KMeans"
    assert metadata["n_clusters"] == 4
    assert metadata["training_records"] == 8790


def test_automated_insights_exist():
    assert INSIGHTS_PATH.exists()


def test_cluster_summary_exists():
    assert CLUSTER_PATH.exists()

    cluster_df = pd.read_csv(CLUSTER_PATH)

    assert len(cluster_df) == 4

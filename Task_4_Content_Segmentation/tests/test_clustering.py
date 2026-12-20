
import pandas as pd
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "clustered_data.csv"
LABELED_PATH = ROOT / "data" / "processed" / "labeled_clusters.csv"
MODEL_PATH = ROOT / "artifacts" / "kmeans_segmentation.pkl"


def test_clustered_data_exists():
    assert DATA_PATH.exists()


def test_labeled_data_exists():
    assert LABELED_PATH.exists()


def test_model_exists():
    assert MODEL_PATH.exists()


def test_dataset_has_8790_records():
    df = pd.read_csv(DATA_PATH)
    assert len(df) == 8790


def test_four_clusters_generated():
    df = pd.read_csv(DATA_PATH)
    assert df["cluster"].nunique() == 4


def test_cluster_labels_are_valid():
    df = pd.read_csv(DATA_PATH)
    assert set(df["cluster"].unique()) == {0, 1, 2, 3}


def test_all_records_are_clustered():
    df = pd.read_csv(DATA_PATH)
    assert df["cluster"].notna().all()


def test_cluster_names_are_present():
    df = pd.read_csv(LABELED_PATH)

    assert "cluster_name" in df.columns
    assert df["cluster_name"].notna().all()
    assert df["cluster_name"].nunique() == 4


def test_cluster_counts_match_dataset():
    df = pd.read_csv(DATA_PATH)
    assert df["cluster"].value_counts().sum() == 8790


def test_model_has_four_clusters():
    saved = joblib.load(MODEL_PATH)
    model = saved["kmeans"]

    assert model.n_clusters == 4


def test_model_can_predict():
    df = pd.read_csv(DATA_PATH)
    saved = joblib.load(MODEL_PATH)

    preprocessor = saved["preprocessor"]
    model = saved["kmeans"]

    X = preprocessor.transform(df.head(10))
    predictions = model.predict(X)

    assert len(predictions) == 10
    assert set(predictions).issubset({0, 1, 2, 3})

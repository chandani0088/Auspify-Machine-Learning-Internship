
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "best_rating_classifier.pkl"


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "type": "Movie",
        "country": "United States",
        "release_year": 2020,
        "duration_value": 120,
        "duration_type": "min",
        "added_year": 2021,
        "added_month": 5,
        "listed_in": "Comedies, Dramas"
    }])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert isinstance(prediction[0], str)
    assert prediction[0] in model.classes_

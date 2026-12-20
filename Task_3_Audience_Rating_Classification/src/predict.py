
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "best_rating_classifier.pkl"

model = joblib.load(MODEL_PATH)


def predict_rating(
    content_type,
    country,
    release_year,
    duration,
    duration_type,
    added_year,
    added_month,
    genres
):
    sample = pd.DataFrame([{
        "type": content_type,
        "country": country,
        "release_year": release_year,
        "duration_value": duration,
        "duration_type": duration_type,
        "added_year": added_year,
        "added_month": added_month,
        "listed_in": genres
    }])

    return model.predict(sample)[0]


if __name__ == "__main__":
    result = predict_rating(
        "Movie",
        "United States",
        2020,
        120,
        "min",
        2021,
        5,
        "Comedies, Dramas"
    )

    print("Predicted Netflix Rating:", result)

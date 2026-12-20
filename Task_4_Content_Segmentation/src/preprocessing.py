
import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Dataset.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "segmentation_data.csv"


def load_and_preprocess_data():
    df = pd.read_csv(DATA_PATH)

    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Fill missing categorical values
    categorical_columns = ["type", "country", "listed_in"]
    for column in categorical_columns:
        df[column] = df[column].fillna("Unknown")

    # Extract duration value and duration type
    duration_parts = df["duration"].str.extract(
        r"(\d+)\s*(min|Season|Seasons)"
    )

    df["duration_value"] = pd.to_numeric(
        duration_parts[0], errors="coerce"
    ).fillna(0)

    df["duration_type"] = (
        duration_parts[1].fillna("Unknown")
    )

    # Extract date information
    date_added = pd.to_datetime(
        df["date_added"].str.strip(),
        errors="coerce"
    )

    df["added_year"] = date_added.dt.year.fillna(0)
    df["added_month"] = date_added.dt.month.fillna(0)

    # Count genres
    df["genre_count"] = (
        df["listed_in"].str.split(",").str.len()
    )

    # Select features for clustering
    features = df[
        [
            "type",
            "country",
            "release_year",
            "duration_value",
            "duration_type",
            "added_year",
            "added_month",
            "genre_count",
            "listed_in"
        ]
    ].copy()

    features["release_year"] = (
        pd.to_numeric(features["release_year"], errors="coerce")
        .fillna(0)
    )

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(PROCESSED_PATH, index=False)

    print("Preprocessing completed successfully!")
    print("Dataset shape:", features.shape)
    print("Saved to:", PROCESSED_PATH)

    return features


if __name__ == "__main__":
    load_and_preprocess_data()

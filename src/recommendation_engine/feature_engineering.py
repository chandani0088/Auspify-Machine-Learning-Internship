
import pandas as pd
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "netflix_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "netflix_features.csv"


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_features():

    df = pd.read_csv(INPUT_PATH)

    columns = ["type", "director", "country", "listed_in"]

    for col in columns:
        df[col] = df[col].apply(clean_text)

    df["content_features"] = (
        df["type"] + " " +
        df["director"] + " " +
        df["country"] + " " +
        df["listed_in"]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Feature Engineering Completed!")
    print("Total records:", len(df))
    print("Saved file:", OUTPUT_PATH)


def main():
    create_features()


if __name__ == "__main__":
    main()


import pandas as pd
import re
from pathlib import Path


# --------------------------------
# 1. Project Paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "raw" / "Dataset.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "netflix_features.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------
# 2. Load Dataset
# --------------------------------

df = pd.read_csv(INPUT_PATH)

print("Original Dataset Shape:", df.shape)


# --------------------------------
# 3. Remove Duplicate Records
# --------------------------------

df = df.drop_duplicates().copy()


# --------------------------------
# 4. Handle Missing Categorical Values
# --------------------------------

categorical_columns = [
    "type",
    "country",
    "rating",
    "listed_in",
    "director"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Not Given")


# --------------------------------
# 5. Extract Duration Value
# --------------------------------

def extract_duration(value):

    if pd.isna(value):
        return None

    match = re.search(r"\d+", str(value))

    if match:
        return int(match.group())

    return None


df["duration_value"] = df["duration"].apply(extract_duration)


# --------------------------------
# 6. Extract Duration Type
# --------------------------------

def extract_duration_type(value):

    if pd.isna(value):
        return "Unknown"

    value = str(value).strip().lower()

    if "season" in value:
        return "Seasons"

    elif "min" in value:
        return "Minutes"

    return "Unknown"


df["duration_type"] = df["duration"].apply(
    extract_duration_type
)


# --------------------------------
# 7. Count Genres
# --------------------------------

def count_genres(value):

    if pd.isna(value) or str(value).strip() in ["", "Not Given"]:
        return 0

    return len([
        genre for genre in str(value).split(",")
        if genre.strip()
    ])


df["genre_count"] = df["listed_in"].apply(count_genres)


# --------------------------------
# 8. Count Countries
# --------------------------------

def count_countries(value):

    if pd.isna(value) or str(value).strip() in ["", "Not Given"]:
        return 0

    return len([
        country for country in str(value).split(",")
        if country.strip()
    ])


df["country_count"] = df["country"].apply(count_countries)


# --------------------------------
# 9. Process Date Added
# --------------------------------

df["date_added"] = pd.to_datetime(
    df["date_added"].astype("string").str.strip(),
    format="%B %d, %Y",
    errors="coerce"
)

df["added_year"] = df["date_added"].dt.year
df["added_month"] = df["date_added"].dt.month


# --------------------------------
# 10. Calculate Content Age
# --------------------------------

df["release_year"] = pd.to_numeric(
    df["release_year"],
    errors="coerce"
)

valid_years = df["release_year"].dropna()

if valid_years.empty:
    raise ValueError("No valid release_year values found.")

snapshot_year = (
    df["added_year"].max()
    if df["added_year"].notna().any()
    else valid_years.max()
)

df["content_age"] = (
    snapshot_year - df["release_year"]
).clip(lower=0)


# --------------------------------
# 11. Validate Processed Dataset
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())


# --------------------------------
# 12. Save Processed Dataset
# --------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature Engineering Completed!")
print("Processed Dataset Shape:", df.shape)

print("\nNew Features Preview:")

print(
    df[
        [
            "duration_value",
            "duration_type",
            "genre_count",
            "country_count",
            "added_year",
            "added_month",
            "content_age"
        ]
    ].head()
)

print("\nSaved Successfully:", OUTPUT_PATH)

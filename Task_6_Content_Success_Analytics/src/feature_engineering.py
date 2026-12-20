
import pandas as pd

DATA_PATH = "data/raw/Dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== FEATURE ANALYSIS ==========")

# Content type distribution
print("\nContent Type:")
print(df["type"].value_counts(dropna=False))

# Release year distribution
print("\nRelease Year:")
print(df["release_year"].describe())

# Rating distribution
print("\nRating:")
print(df["rating"].value_counts(dropna=False).head(15))

# Country distribution
print("\nTop 10 Countries:")
print(df["country"].value_counts().head(10))

# Genre distribution
print("\nTop 15 Genres:")
genres = (
    df["listed_in"]
    .dropna()
    .str.split(", ")
    .explode()
)
print(genres.value_counts().head(15))

# Duration information
print("\nDuration Examples:")
print(df[["type", "duration"]].head(10))

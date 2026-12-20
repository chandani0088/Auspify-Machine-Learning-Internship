
import pandas as pd
from pathlib import Path

df = pd.read_csv("data/processed/netflix_features.csv")

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

print("\n========== NETFLIX BUSINESS ANALYTICS ==========")

# 1. Overall KPIs
kpis = pd.DataFrame({
    "Metric": [
        "Total Content",
        "Total Movies",
        "Total TV Shows",
        "Average Release Year",
        "Average Genres per Content"
    ],
    "Value": [
        len(df),
        (df["type"] == "Movie").sum(),
        (df["type"] == "TV Show").sum(),
        round(df["release_year"].mean(), 2),
        round(df["genre_count"].mean(), 2)
    ]
})

print("\nOVERALL KPIs:")
print(kpis)

# 2. Content type analysis
type_analysis = (
    df.groupby("type")
    .agg(
        total_content=("show_id", "count"),
        avg_release_year=("release_year", "mean"),
        avg_genres=("genre_count", "mean"),
        avg_duration=("duration_value", "mean")
    )
    .round(2)
)

print("\nCONTENT TYPE ANALYSIS:")
print(type_analysis)

# 3. Yearly content additions
yearly_analysis = (
    df.groupby("added_year")
    .size()
    .reset_index(name="content_added")
    .sort_values("added_year")
)

print("\nYEARLY CONTENT ADDITIONS:")
print(yearly_analysis)

# 4. Top countries
country_analysis = (
    df[df["country"] != "Not Given"]
    ["country"]
    .value_counts()
    .head(10)
    .reset_index()
)

country_analysis.columns = ["country", "content_count"]

print("\nTOP 10 COUNTRIES:")
print(country_analysis)

# 5. Top genres
genre_analysis = (
    df["listed_in"]
    .dropna()
    .str.split(", ")
    .explode()
    .value_counts()
    .head(15)
    .reset_index()
)

genre_analysis.columns = ["genre", "content_count"]

print("\nTOP 15 GENRES:")
print(genre_analysis)

# Save reports
kpis.to_csv(output_dir / "business_kpis.csv", index=False)
type_analysis.to_csv(output_dir / "content_type_analysis.csv")
yearly_analysis.to_csv(output_dir / "yearly_content_analysis.csv", index=False)
country_analysis.to_csv(output_dir / "top_countries.csv", index=False)
genre_analysis.to_csv(output_dir / "top_genres.csv", index=False)

print("\nBusiness analytics reports saved successfully!")

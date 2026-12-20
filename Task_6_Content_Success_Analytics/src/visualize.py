
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Output directory
OUTPUT_DIR = Path("outputs/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed dataset
df = pd.read_csv("data/processed/netflix_features.csv")

# 1. Content Type Distribution
type_counts = df["type"].value_counts()

plt.figure(figsize=(8, 5))
type_counts.plot(kind="bar")
plt.title("Netflix Content Type Distribution")
plt.xlabel("Content Type")
plt.ylabel("Number of Titles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "content_type_distribution.png")
plt.close()

# 2. Yearly Content Additions
yearly = df["added_year"].value_counts().sort_index()

plt.figure(figsize=(10, 5))
yearly.plot(kind="line", marker="o")
plt.title("Netflix Yearly Content Additions")
plt.xlabel("Year")
plt.ylabel("Number of Titles")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "yearly_content_additions.png")
plt.close()

# 3. Top 10 Countries
countries = (
    df[df["country"] != "Not Given"]["country"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10, 6))
countries.sort_values().plot(kind="barh")
plt.title("Top 10 Countries by Content Count")
plt.xlabel("Number of Titles")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_10_countries.png")
plt.close()

# 4. Top 10 Genres
genres = (
    df["listed_in"]
    .dropna()
    .str.split(", ")
    .explode()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10, 6))
genres.sort_values().plot(kind="barh")
plt.title("Top 10 Netflix Genres")
plt.xlabel("Number of Titles")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_10_genres.png")
plt.close()

print("All visualizations generated successfully!")

print("\nGenerated Files:")
for file in OUTPUT_DIR.glob("*.png"):
    print(file)

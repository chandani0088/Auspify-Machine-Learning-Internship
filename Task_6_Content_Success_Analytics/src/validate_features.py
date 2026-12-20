
import pandas as pd

df = pd.read_csv("data/processed/netflix_features.csv")

print("========== FEATURE VALIDATION ==========")

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nDuration Type Distribution:")
print(df["duration_type"].value_counts())

print("\nGenre Count Summary:")
print(df["genre_count"].describe())

print("\nCountry Count Summary:")
print(df["country_count"].describe())

print("\nContent Age Summary:")
print(df["content_age"].describe())

print("\nValidation Completed!")

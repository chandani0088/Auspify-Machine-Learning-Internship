
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "netflix_features.csv"


def load_feature_data():
    return pd.read_csv(DATA_PATH)


def build_similarity_matrix(df):

    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2
    )

    tfidf_matrix = tfidf.fit_transform(
        df["content_features"].fillna("")
    )

    similarity = cosine_similarity(tfidf_matrix)

    return similarity


def get_recommendations(title, df, similarity, top_n=10):

    matches = df[
        df["title"].str.lower() == title.lower()
    ]

    if matches.empty:
        print("Title not found!")
        return

    index = matches.index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = [
        item for item in scores
        if item[0] != index
    ][:top_n]

    indices = [item[0] for item in scores]

    return df.iloc[indices][
        ["title", "type", "release_year", "listed_in"]
    ]


def main():

    df = load_feature_data()

    similarity = build_similarity_matrix(df)

    print("\nNetflix Recommendation System")
    print("--------------------------------")

    title = input("Enter movie or TV Show name: ")

    recommendations = get_recommendations(
        title, df, similarity
    )

    if recommendations is not None:
        print("\nRecommended Content:\n")
        print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()

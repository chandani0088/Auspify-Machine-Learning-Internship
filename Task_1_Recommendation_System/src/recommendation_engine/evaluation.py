
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "netflix_features.csv"


def evaluate_model(title):

    df = pd.read_csv(DATA_PATH)

    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2
    )

    matrix = tfidf.fit_transform(
        df["content_features"].fillna("")
    )

    matches = df[
        df["title"].str.lower() == title.lower()
    ]

    if matches.empty:
        print("Title not found!")
        return

    index = matches.index[0]

    scores = cosine_similarity(
        matrix[index],
        matrix
    ).flatten()

    results = df.copy()
    results["similarity_score"] = scores

    results = results.drop(index=index)

    results = results.sort_values(
        by="similarity_score",
        ascending=False
    ).head(10)

    print("\nModel Evaluation")
    print("-------------------------")
    print("Input Title:", title)
    print("Total Dataset Records:", len(df))
    print("Recommendations Generated:", len(results))
    print("Self Recommendation Excluded:", 
          title.lower() not in results["title"].str.lower().values)

    print("\nTop 10 Recommendations:")
    print(
        results[
            ["title", "similarity_score"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    evaluate_model("Stranger Things")

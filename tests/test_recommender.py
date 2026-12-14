
import pandas as pd

from src.recommendation_engine.recommender import (
    build_similarity_matrix,
    get_recommendations
)


def sample_data():

    return pd.DataFrame({
        "title": [
            "Movie A",
            "Movie B",
            "Movie C",
            "Movie D"
        ],
        "type": [
            "movie",
            "movie",
            "tv show",
            "movie"
        ],
        "release_year": [
            2020, 2021, 2019, 2022
        ],
        "listed_in": [
            "science fiction",
            "science fiction",
            "science fiction",
            "drama"
        ],
        "content_features": [
            "science fiction space adventure",
            "science fiction space mystery",
            "science fiction space fantasy",
            "science fiction drama comedy"
        ]
    })


def test_similarity_matrix_shape():

    df = sample_data()
    similarity = build_similarity_matrix(df)

    assert similarity.shape == (4, 4)



def test_similarity_scores_are_valid():

    df = sample_data()
    similarity = build_similarity_matrix(df)

    assert similarity.min() >= 0
    assert similarity.max() <= 1 + 1e-9



def test_recommendations_generated():

    df = sample_data()
    similarity = build_similarity_matrix(df)

    results = get_recommendations(
        "Movie A", df, similarity, top_n=2
    )

    assert results is not None
    assert len(results) == 2


def test_selected_title_excluded():

    df = sample_data()
    similarity = build_similarity_matrix(df)

    results = get_recommendations(
        "Movie A", df, similarity, top_n=3
    )

    assert "Movie A" not in results["title"].values


def test_invalid_title():

    df = sample_data()
    similarity = build_similarity_matrix(df)

    results = get_recommendations(
        "Unknown Movie", df, similarity
    )

    assert results is None

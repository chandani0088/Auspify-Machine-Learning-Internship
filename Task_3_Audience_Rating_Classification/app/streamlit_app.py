
import streamlit as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import predict_rating

st.set_page_config(
    page_title="Netflix Rating Classifier",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Netflix Audience Rating Classifier")
st.write("Predict the maturity rating of Netflix content using Machine Learning.")

with st.form("rating_form"):
    content_type = st.selectbox(
        "Content Type", ["Movie", "TV Show"]
    )

    country = st.text_input(
        "Country", "United States"
    )

    release_year = st.number_input(
        "Release Year", 1925, 2026, 2020
    )

    duration = st.number_input(
        "Duration Value", min_value=1, value=120
    )

    duration_type = st.selectbox(
        "Duration Type", ["min", "Season", "Seasons"]
    )

    added_year = st.number_input(
        "Added Year", 2008, 2026, 2021
    )

    added_month = st.selectbox(
        "Added Month",
        list(range(1, 13)),
        format_func=lambda x: [
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ][x - 1]
    )

    genres = st.text_input(
        "Genres", "Comedies, Dramas"
    )

    submitted = st.form_submit_button("Predict Rating")

if submitted:
    if not country.strip() or not genres.strip():
        st.error("Please enter country and genres.")
    else:
        prediction = predict_rating(
            content_type,
            country,
            release_year,
            duration,
            duration_type,
            added_year,
            added_month,
            genres
        )

        st.success(f"Predicted Rating: {prediction}")

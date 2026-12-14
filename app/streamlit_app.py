
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.recommendation_engine.recommender import (
    load_feature_data,
    build_similarity_matrix,
    get_recommendations
)

# PAGE CONFIG
st.set_page_config(
    page_title="CineMatch | Discover Movies",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CUSTOM CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #090b10;
    color: #ffffff;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(115deg, #251015, #11131c 65%, #17111b);
    border: 1px solid #39232c;
    border-radius: 22px;
    padding: 48px 42px;
    margin-bottom: 28px;
}

.hero-label {
    color: #ff5964;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    margin: 15px 0 10px 0;
}

.hero p {
    color: #c0c0cb;
    font-size: 16px;
}

.metric-card {
    background: #151821;
    border: 1px solid #292d39;
    border-radius: 15px;
    padding: 23px;
    min-height: 115px;
}

.metric-label {
    color: #9da3b3;
    font-size: 13px;
}

.metric-value {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: white;
    margin: 25px 0 5px 0;
}

.section-subtitle {
    color: #9da3b3;
    font-size: 13px;
    margin-bottom: 20px;
}

.movie-card {
    background: linear-gradient(145deg, #1b1e29, #12141b);
    border: 1px solid #303443;
    border-radius: 16px;
    padding: 22px;
    min-height: 190px;
    margin-bottom: 18px;
    transition: 0.2s;
}

.movie-card:hover {
    border-color: #ed3948;
    background: #20232e;
}

.movie-number {
    color: #ff5964;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.movie-card h3 {
    color: white;
    font-size: 19px;
    margin: 13px 0;
}

.movie-meta {
    color: #aeb3c1;
    font-size: 13px;
    margin-bottom: 12px;
}

.genre {
    color: #ff8790;
    font-size: 12px;
    line-height: 1.7;
}

.footer {
    text-align: center;
    color: #777e8e;
    border-top: 1px solid #292d39;
    padding-top: 25px;
    margin-top: 50px;
    font-size: 12px;
}

.stButton > button {
    background: #e50914;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 46px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #ff2632;
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background: #191c26;
    border: 1px solid #343846;
    border-radius: 9px;
}

hr {
    border-color: #292d39;
}
</style>
""", unsafe_allow_html=True)


# LOAD DATA AND MODEL
@st.cache_data
def load_data():
    return load_feature_data()


@st.cache_resource
def load_model():
    return build_similarity_matrix(load_data())


df = load_data()
similarity = load_model()


# HERO SECTION
st.markdown("""
<div class="hero">
    <div class="hero-label">YOUR PERSONAL ENTERTAINMENT GUIDE</div>
    <h1>Discover Your Next Favourite. 🎬</h1>
    <p>Find movies and TV shows that match your taste.
       Explore something new today.</p>
</div>
""", unsafe_allow_html=True)


# STATISTICS
st.markdown('<div class="section-heading">Explore the Collection</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

stats = [
    ("TOTAL CONTENT", len(df)),
    ("MOVIES", (df["type"] == "movie").sum()),
    ("TV SHOWS", (df["type"] == "tv show").sum())
]

for col, (label, value) in zip([c1, c2, c3], stats):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value:,}</div>
        </div>
        """, unsafe_allow_html=True)


# SEARCH SECTION
st.markdown('<div class="section-heading">Find Something You Love</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">Choose a title and discover similar content.</div>',
    unsafe_allow_html=True
)

left, right = st.columns([3, 1])

titles = sorted(df["title"].dropna().unique())

with left:
    selected_title = st.selectbox(
        "Search for a movie or TV show",
        titles
    )

with right:
    top_n = st.select_slider(
        "Recommendations",
        options=[5, 10, 15, 20],
        value=10
    )

if st.button("✦  DISCOVER RECOMMENDATIONS"):

    recommendations = get_recommendations(
        selected_title,
        df,
        similarity,
        top_n
    )

    if recommendations is not None and not recommendations.empty:

        st.session_state["recommendations"] = recommendations
        st.session_state["selected_title"] = selected_title

    else:
        st.warning("No recommendations found.")


# RECOMMENDATION RESULTS
if "recommendations" in st.session_state:

    results = st.session_state["recommendations"]
    current_title = st.session_state["selected_title"]

    st.markdown("---")

    st.markdown(
        f'<div class="section-heading">Because You Liked {current_title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Recommended content based on content similarity.</div>',
        unsafe_allow_html=True
    )

    for start in range(0, len(results), 3):

        columns = st.columns(3)

        for col, (_, movie) in zip(
            columns,
            results.iloc[start:start + 3].iterrows()
        ):

            with col:

                title = str(movie["title"])
                content_type = str(movie["type"]).title()
                year = movie["release_year"]

                if year == year:
                    year = int(year)
                else:
                    year = "Unknown"

                genre = str(movie["listed_in"])
                if len(genre) > 95:
                    genre = genre[:95] + "..."

                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-number">✦ RECOMMENDED</div>
                    <h3>{title}</h3>
                    <div class="movie-meta">
                        {content_type} &nbsp; • &nbsp; {year}
                    </div>
                    <div class="genre">{genre}</div>
                </div>
                """, unsafe_allow_html=True)


# FOOTER
st.markdown("""
<div class="footer">
    CINEMATCH • Built with Python, Pandas, Scikit-learn and Streamlit
    <br><br>
    Content-Based Recommendation System
</div>
""", unsafe_allow_html=True)

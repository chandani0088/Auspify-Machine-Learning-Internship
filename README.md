# 🎬 Netflix Content Recommendation System

A content-based recommendation system that suggests similar Netflix movies and TV shows based on their content features.

## 📌 Project Overview

The Netflix Content Recommendation System helps users discover movies and TV shows similar to their selected title.

It uses Natural Language Processing (NLP) techniques, TF-IDF Vectorization, and Cosine Similarity to identify similarities between content features such as type, director, country, and genre.

The project also includes an interactive Streamlit web application.

## ✨ Features

- Content-based movie and TV show recommendations.
- Text preprocessing and feature engineering.
- TF-IDF Vectorization for feature extraction.
- Cosine Similarity to calculate content similarity.
- Interactive Streamlit user interface.
- Configurable number of recommendations.
- Automated unit testing using Pytest.

## ⚙️ How It Works

1. **Data Loading:** Loads the Netflix dataset.
2. **Data Preprocessing:** Cleans text, handles missing values, and prepares the data.
3. **Feature Engineering:** Combines type, director, country, and genre information into content features.
4. **TF-IDF Vectorization:** Converts text features into numerical vectors.
5. **Cosine Similarity:** Calculates similarity between Netflix titles.
6. **Recommendation:** Returns the most similar titles selected by the user.

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- Streamlit
- Matplotlib
- Seaborn
- Pytest

## 📂 Project Structure

```text
Task_1_Recommendation_System/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   └── recommendation_engine/
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── feature_engineering.py
│       ├── recommender.py
│       └── evaluation.py
│
├── app/
│   └── streamlit_app.py
│
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   └── test_recommender.py
│
├── artifacts/
├── outputs/
├── docs/
│
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

## 📊 Dataset Information

The project uses a Netflix Movies and TV Shows dataset.

- Total records: 8,790
- Movies: 6,126
- TV Shows: 2,664
- Total features: 10

The recommendation system uses available metadata. The dataset does not contain movie descriptions or user interaction history.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/chandani0088/Netflix-Content-Recommendation-System.git
```

### 2. Navigate to the project folder

```bash
cd Netflix-Content-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Place the provided dataset at:

```text
data/raw/Dataset.csv
```

### 7. Run the project pipeline

```bash
python -m src.recommendation_engine.data_loader
python -m src.recommendation_engine.preprocessing
python -m src.recommendation_engine.feature_engineering
```

### 8. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

## 🧪 Testing

The project uses Pytest for automated testing.

Run:

```bash
pytest -v
```

The test suite covers:

- Text cleaning.
- Missing and empty values.
- Similarity matrix generation.
- Similarity score validation.
- Recommendation generation.
- Exclusion of the selected title.
- Invalid title handling.

## 🔮 Future Improvements

- Integrate movie descriptions and plot summaries.
- Add user-based and collaborative filtering.
- Improve recommendation quality with additional metadata.
- Explore hybrid recommendation techniques.
- Add recommendation evaluation using a suitable relevance dataset.

## 👩‍💻 Author

**Chandani Kumari**

B.Tech Computer Science Student | Aspiring AI Engineer

GitHub: https://github.com/chandani0088

---

*Developed as part of the Auspify Machine Learning Internship.*



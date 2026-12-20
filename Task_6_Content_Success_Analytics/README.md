
# Netflix Content Success Analytics

A Machine Learning and Business Intelligence project that analyzes Netflix content metadata, discovers content patterns, and generates automated business insights.

## Project Overview

This project develops an end-to-end machine learning pipeline to analyze Netflix movies and TV shows.

It combines data preprocessing, feature engineering, exploratory data analysis, machine learning model comparison, hyperparameter optimization, automated insights, and an interactive Streamlit dashboard.

**Note:** The dataset does not contain actual views, watch time, revenue, or audience engagement. Therefore, this project focuses on metadata-based content pattern analysis rather than actual content success prediction.

## Objectives

- Analyze Netflix content distribution and trends.
- Perform data cleaning and feature engineering.
- Apply multiple unsupervised machine learning algorithms.
- Compare model performance using clustering metrics.
- Optimize K-Means hyperparameters.
- Generate automated business insights.
- Present findings through an interactive dashboard.

## Dataset

- Dataset: Netflix Movies and TV Shows
- Records: 8,790
- Original Features: 10
- Processed Features: 17

### Original Features

`show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`

## Feature Engineering

The following features were created:

| Feature | Description |
|---|---|
| duration_value | Numeric movie duration or TV show seasons |
| duration_type | Minutes or Seasons |
| genre_count | Number of genres |
| country_count | Number of countries |
| added_year | Year content was added |
| added_month | Month content was added |
| content_age | Difference between snapshot year and release year |

## Machine Learning Algorithms

Three unsupervised learning algorithms were evaluated:

1. K-Means Clustering
2. Gaussian Mixture Model
3. Birch Clustering

### Model Comparison

| Algorithm | Silhouette Score | Davies-Bouldin Score |
|---|---:|---:|
| K-Means | 0.2606 | 1.2806 |
| Birch | 0.2275 | 1.4902 |
| Gaussian Mixture | -0.1062 | 4.0622 |

K-Means performed best among the tested models based on the evaluated clustering metrics.

## Hyperparameter Optimization

K-Means was optimized using:

- Number of clusters: 2 to 8
- n_init: 10, 20, 30
- Random State: 42

Total configurations tested: 21

### Selected Configuration

| Parameter | Value |
|---|---:|
| Algorithm | K-Means |
| Number of Clusters | 4 |
| n_init | 10 |
| Silhouette Score | 0.2606 |

## Cluster Analysis

The selected model generated four content clusters.

| Cluster | Titles | Share |
|---|---:|---:|
| 0 | 5,308 | 60.39% |
| 1 | 2,598 | 29.56% |
| 2 | 285 | 3.24% |
| 3 | 599 | 6.81% |

These clusters represent groups with similar metadata patterns, not measured audience success levels.

## Automated Business Insights

The project generates insights such as:

- Total number of Netflix titles.
- Movie and TV Show distribution.
- Top contributing countries.
- Most frequently listed genres.
- Largest and smallest content clusters.

## Interactive Dashboard

Built using Streamlit.

Dashboard features:

- Content type filters.
- Business KPI cards.
- Content type distribution.
- Yearly content additions.
- Top 10 countries.
- Top 10 genres.
- Automated business insights.
- ML-based content cluster analysis.
- Model performance metrics.
- Dataset preview.

## Project Structure

```text
Task_6_Content_Success_Analytics/
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│   ├── optimized_kmeans_pipeline.pkl
│   ├── best_content_pattern_model.pkl
│   └── model_metadata.json
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── screenshots/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   ├── automated_business_insights.txt
│   ├── cluster_business_summary.csv
│   ├── model_comparison.csv
│   └── model_optimization_results.csv
│
├── src/
│   ├── data_exploration.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── business_insights.py
│   ├── visualize.py
│   ├── model_comparison.py
│   ├── automated_insights.py
│   ├── model_optimization.py
│   ├── save_optimized_model.py
│   └── test_saved_model.py
│
├── tests/
│   └── test_task6.py
│
├── README.md
└── requirements.txt

```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/chandani0088/Auspify-Machine-Learning-Internship.git
```

### 2. Navigate to project folder

```bash
cd Auspify-Machine-Learning-Internship/Task_6_Content_Success_Analytics
```

### 3. Create virtual environment

```bash
python -m venv .venv
```

### 4. Activate environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run dashboard

```bash
streamlit run app/streamlit_app.py
```

## Run Tests

```bash
python -m pytest tests/test_task6.py -v
```

Current test result: **8 passed**

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib
- Pytest
- Git and GitHub

## Key Learnings

- End-to-end machine learning pipeline development.
- Data cleaning and feature engineering.
- Unsupervised machine learning.
- Model comparison and optimization.
- Automated business insight generation.
- Model serialization and prediction.
- Interactive business intelligence dashboard.
- Basic ML pipeline testing and reproducibility.

## Author

**Chandani Kumari**

Aspiring AI Engineer | Machine Learning Enthusiast

GitHub: https://github.com/chandani0088

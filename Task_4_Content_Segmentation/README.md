
# Netflix Content Segmentation Using Machine Learning

## 1. Project Overview

This project uses unsupervised machine learning to segment Netflix movies and TV shows into meaningful content groups.

The K-Means clustering algorithm is used to identify patterns based on content type, country, release year, duration, and genres.

A Streamlit dashboard is also developed to explore the generated clusters and their characteristics.

## 2. Objectives

- Analyze Netflix content data.
- Perform data cleaning and preprocessing.
- Apply K-Means clustering.
- Identify meaningful content segments.
- Evaluate clustering performance.
- Visualize clusters and their characteristics.
- Build an interactive Streamlit dashboard.

## 3. Dataset

- Dataset: Netflix Movies and TV Shows
- Total Records: 8,790
- Original Features: 10

### Features Used

- type
- country
- release_year
- duration_value
- duration_type
- added_year
- added_month
- genre_count
- listed_in

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Pytest

## 5. Project Structure

```text
Task_4_Content_Segmentation/
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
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
│   └── figures/
│
├── src/
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── visualize.py
│   ├── cluster_analysis.py
│   ├── cluster_labels.py
│   └── evaluation.py
│
├── tests/
│   └── test_clustering.py
│
├── README.md
└── requirements.txt
```

## 6. Methodology

### Data Preprocessing
- Removed duplicate records.
- Handled missing categorical values.
- Extracted numerical duration values.
- Extracted year and month from date_added.
- Created genre_count feature.

### Feature Engineering
- One-Hot Encoding for categorical variables.
- Standard Scaling for numerical variables.
- TF-IDF Vectorization for genre information.

### Clustering
- Applied K-Means clustering.
- Compared cluster counts from K=2 to K=10.
- Selected K=4 for detailed content segmentation.

### Visualization
- Elbow Method.
- Cluster Distribution.
- 2D Cluster Visualization using TruncatedSVD.
- Cluster Profile Analysis.

## 7. Final Cluster Analysis

| Cluster | Cluster Name | Records |
|---|---|---:|
| 0 | International & Drama Movies | 3,305 |
| 1 | International TV Shows | 2,643 |
| 2 | Documentary & Family Movies | 2,357 |
| 3 | Classic & Mixed Genre Movies | 485 |

These cluster names are descriptive interpretations based on the dominant genres and content types in each cluster.

## 8. Model Evaluation

Final K-Means Model:

| Metric | Result |
|---|---:|
| Algorithm | K-Means |
| Number of Clusters | 4 |
| Inertia | 39,836.27 |
| Silhouette Score | 0.1931 |
| Total Records | 8,790 |

### Cluster Count Comparison

The K=2 configuration achieved the highest silhouette score (0.2543). K=4 was selected as a practical choice to obtain more detailed content segments.

The relatively low silhouette score indicates that some clusters overlap and the segmentation is not strongly separated.

## 9. Streamlit Dashboard

The project includes an interactive dashboard with:

- Dataset overview.
- Cluster distribution.
- Cluster filtering.
- Content type distribution.
- Top genres by cluster.
- Content data preview.
- Model evaluation metrics.
- Cluster profiles.

### Run Dashboard

```bash
streamlit run app/streamlit_app.py
```

## 10. Installation and Execution

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run Preprocessing

```bash
python src/preprocessing.py
```

### Step 3: Run Clustering

```bash
python src/clustering.py
```

### Step 4: Run Cluster Analysis

```bash
python src/cluster_analysis.py
```

### Step 5: Generate Cluster Labels

```bash
python src/cluster_labels.py
```

### Step 6: Generate Visualizations

```bash
python src/visualize.py
```

### Step 7: Evaluate Model

```bash
python src/evaluation.py
```

### Step 8: Run Dashboard

```bash
streamlit run app/streamlit_app.py
```

## 11. Testing

Automated tests are implemented using Pytest.

Run tests:

```bash
python -m pytest -v
```

Test Results:

**11 tests passed successfully.**

## 12. Limitations

- The silhouette score indicates moderate-to-weak cluster separation.
- Some content groups overlap.
- K-Means requires a predefined number of clusters.
- Cluster names are manually interpreted from cluster characteristics.
- The dataset represents a snapshot and may not reflect current Netflix content.

## 13. Future Improvements

- Experiment with DBSCAN and hierarchical clustering.
- Improve feature selection and clustering quality.
- Explore additional content metadata.
- Add search and recommendation features to the dashboard.
- Evaluate alternative clustering configurations.

## 14. Author

**Chandani Kumari**

Machine Learning Internship Project
Auspify

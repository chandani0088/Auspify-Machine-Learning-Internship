
# Netflix Audience Rating Classification

A Machine Learning project that predicts the maturity rating of Netflix movies and TV shows using content metadata.

## Project Overview

This project uses supervised Machine Learning classification to predict Netflix content ratings such as TV-MA, TV-14, PG-13, PG, R and others.

**Problem Type:** Multi-Class Classification

## Dataset

- Total records: 8,790
- Total features: 10
- Missing values: 0
- Target column: `rating`
- Number of rating categories: 14

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Pytest

## Machine Learning Workflow

1. Data loading and exploration
2. Feature engineering
3. Data preprocessing
4. Stratified train-test split
5. Model training
6. Model evaluation
7. Prediction
8. Streamlit web application

## Models Implemented

- Logistic Regression
- Random Forest Classifier

Class balancing is handled using `class_weight="balanced"`.

## Model Performance

Three machine learning models were evaluated on the test dataset.

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression | 44.14% | 46.71% |
| Tuned Decision Tree | 48.41% | 47.93% |
| Tuned Random Forest | **56.48%** | **54.23%** |

### Best Model

Tuned Random Forest achieved the highest test accuracy of **56.48%** and a weighted F1-score of **54.23%**.

### Evaluation

- Train-test split: 80:20
- Training records: 7,032
- Testing records: 1,758
- Hyperparameter tuning: RandomizedSearchCV
- Evaluation metrics: Accuracy, Precision, Recall and Weighted F1-score

### Limitations

The model performs better on frequently occurring rating categories. Performance is weaker on rare categories because of class imbalance and limited training examples.


Random Forest achieved the best baseline performance.

## Project Structure

```text
Task_3_Audience_Rating_Classification/
├── app/
│   └── streamlit_app.py
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── outputs/
│   └── figures/
├── src/
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and navigate to this project folder.

```bash
pip install -r requirements.txt
```

Place the dataset at:

`data/raw/Dataset.csv`

## Train the Model

```bash
python src/train.py
```

This generates the trained model and evaluation outputs.

## Run the Web Application

```bash
streamlit run app/streamlit_app.py
```

## Run Tests

```bash
python -m pytest tests -v
```

## Limitations

- The dataset has imbalanced rating categories.
- Some rare classes have very few samples.
- Predictions are based on available metadata.
- Performance can vary across different rating categories.

## Future Improvements

- Hyperparameter tuning
- Better handling of rare classes
- Advanced feature engineering
- Model optimization
- More detailed evaluation and deployment

## Author

Chandani Kumari

Aspiring AI Engineer | Machine Learning Enthusiast

# Netflix Audience Rating Classification

A Machine Learning project that predicts the maturity rating of Netflix movies and TV shows using content metadata.

## Project Overview

This project uses supervised Machine Learning classification to predict Netflix content ratings such as TV-MA, TV-14, PG-13, PG, R and others.

**Problem Type:** Multi-Class Classification

## Dataset

- Total records: 8,790
- Total features: 10
- Missing values: 0
- Target column: `rating`
- Number of rating categories: 14

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Pytest

## Machine Learning Workflow

1. Data loading and exploration
2. Feature engineering
3. Data preprocessing
4. Stratified train-test split
5. Model training
6. Model evaluation
7. Prediction
8. Streamlit web application

## Models Implemented

- Logistic Regression
- Random Forest Classifier

Class balancing is handled using `class_weight="balanced"`.

## Model Performance

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression | 44.14% | 46.71% |
| Random Forest | 54.38% | 52.71% |

Random Forest achieved the best baseline performance.

## Project Structure

```text
Task_3_Audience_Rating_Classification/
├── app/
│   └── streamlit_app.py
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── outputs/
│   └── figures/
├── src/
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and navigate to this project folder.

```bash
pip install -r requirements.txt
```

Place the dataset at:

`data/raw/Dataset.csv`

## Train the Model

```bash
python src/train.py
```

This generates the trained model and evaluation outputs.

## Run the Web Application

```bash
streamlit run app/streamlit_app.py
```

## Run Tests

```bash
python -m pytest tests -v
```

## Limitations

- The dataset has imbalanced rating categories.
- Some rare classes have very few samples.
- Predictions are based on available metadata.
- Performance can vary across different rating categories.

## Future Improvements

- Hyperparameter tuning
- Better handling of rare classes
- Advanced feature engineering
- Model optimization
- More detailed evaluation and deployment

## Author

Chandani Kumari

Aspiring AI Engineer | Machine Learning Enthusiast

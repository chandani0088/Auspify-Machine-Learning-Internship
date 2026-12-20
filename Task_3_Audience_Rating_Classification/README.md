# Audience Rating Classification

## Project Overview
This project uses Machine Learning to classify Netflix content based on audience rating categories. It applies data preprocessing, feature engineering, and classification algorithms to build and evaluate predictive models.

## Objectives
- Analyze Netflix content metadata.
- Prepare numerical, categorical, and text-based features.
- Train and compare multiple classification models.
- Identify the best-performing classifier.
- Predict audience rating categories for new content.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib

## Machine Learning Algorithms
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Project Structure

```text
Task_3_Audience_Rating_Classification/
├── app/
├── artifacts/
│   └── best_rating_classifier.pkl
├── data/
├── docs/
├── notebooks/
├── outputs/
│   └── figures/
├── src/
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_model.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python src/train.py
```

## Make Predictions

```bash
python src/predict.py
```

## Model Evaluation

The project compares classification algorithms using evaluation metrics and visualizations. The selected model is saved using Joblib for reuse during prediction.

## Note
The trained model artifact is included in the project. Dataset availability and required input features should be checked before running training or prediction scripts.

## Author
Chandani Kumari

Machine Learning Internship Project – Auspify
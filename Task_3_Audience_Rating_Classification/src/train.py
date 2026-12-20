
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Dataset.csv"
MODEL_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# 2. Feature engineering
df["duration_value"] = pd.to_numeric(
    df["duration"].str.extract(r"(\d+)")[0],
    errors="coerce"
)

df["duration_type"] = df["duration"].str.extract(
    r"([A-Za-z]+)"
)[0].fillna("Unknown")

df["date_added"] = pd.to_datetime(
    df["date_added"].str.strip(),
    errors="coerce"
)

df["added_year"] = df["date_added"].dt.year
df["added_month"] = df["date_added"].dt.month

features = [
    "type",
    "country",
    "release_year",
    "duration_value",
    "duration_type",
    "added_year",
    "added_month",
    "listed_in"
]

X = df[features].copy()
y = df["rating"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Preprocessing pipeline
def create_preprocessor():

    numeric_features = [
        "release_year",
        "duration_value",
        "added_year",
        "added_month"
    ]

    categorical_features = [
        "type",
        "country",
        "duration_type"
    ]

    return ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "genres",
            TfidfVectorizer(
                token_pattern=r"[^,]+",
                lowercase=True
            ),
            "listed_in"
        )
    ])


def create_pipeline(classifier):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])


# 5. Baseline Logistic Regression
models = {}

print("\nTraining Logistic Regression...")

logistic_model = create_pipeline(
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
)

logistic_model.fit(X_train, y_train)
models["Logistic Regression"] = logistic_model


# 6. Hyperparameter tuning - Decision Tree
print("\nTuning Decision Tree...")

decision_tree = create_pipeline(
    DecisionTreeClassifier(random_state=42)
)

dt_params = {
    "classifier__max_depth": [None, 10, 20, 30],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

dt_search = RandomizedSearchCV(
    decision_tree,
    param_distributions=dt_params,
    n_iter=8,
    scoring="f1_weighted",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

dt_search.fit(X_train, y_train)

models["Tuned Decision Tree"] = dt_search.best_estimator_

print("Best Decision Tree parameters:")
print(dt_search.best_params_)


# 7. Hyperparameter tuning - Random Forest
print("\nTuning Random Forest...")

random_forest = create_pipeline(
    RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )
)

rf_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 20, 30],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2],
    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

rf_search = RandomizedSearchCV(
    random_forest,
    param_distributions=rf_params,
    n_iter=8,
    scoring="f1_weighted",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

rf_search.fit(X_train, y_train)

models["Tuned Random Forest"] = rf_search.best_estimator_

print("Best Random Forest parameters:")
print(rf_search.best_params_)


# 8. Evaluate all models
results = []
best_model = None
best_name = None
best_score = -1
best_predictions = None

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )
    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Weighted F1": weighted_f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1:", round(weighted_f1, 4))

    if weighted_f1 > best_score:
        best_score = weighted_f1
        best_model = model
        best_name = name
        best_predictions = predictions


# 9. Save comparison report
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

# 10. Save best model
joblib.dump(
    best_model,
    MODEL_DIR / "best_rating_classifier.pkl"
)

print("\nBest Model:", best_name)
print("Best Accuracy:",
      round(accuracy_score(y_test, best_predictions), 4))
print("Best Weighted F1:", round(best_score, 4))


# 11. Detailed classification report
report = classification_report(
    y_test,
    best_predictions,
    zero_division=0
)

(OUTPUT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

print("\nBEST MODEL CLASSIFICATION REPORT")
print(report)


# 12. Confusion matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

plt.figure(figsize=(14, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Rating")
plt.ylabel("Actual Rating")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png"
)

plt.close()

print("\nAll models evaluated successfully.")
print("Best model and evaluation reports saved.")

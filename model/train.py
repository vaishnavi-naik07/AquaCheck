"""
AquaCheck Model Training & Evaluation Script
Trains and compares Logistic Regression, Decision Tree, and Random Forest
using Scikit-learn Pipelines to prevent data leakage, then saves the best
performing pipeline to model/water_model.joblib and evaluation metrics to
model/metrics.json.
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "water_model.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")


def build_pipelines() -> dict:
    """Create preprocessing + model pipelines for each algorithm."""
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
    }


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics and confusion matrix on the test set."""
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load dataset
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["Potability"])
    y = data["Potability"]

    # 2. Stratified 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train and evaluate all three models
    pipelines = build_pipelines()
    results = {}
    rf_feature_importance = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        results[name] = evaluate_model(pipe, X_test, y_test)

        if name == "Random Forest":
            importances = pipe.named_steps["classifier"].feature_importances_
            rf_feature_importance = {
                col: round(float(imp), 4)
                for col, imp in zip(X.columns, importances)
            }

    # 4. Select best model by F1-score (balances precision and recall on imbalanced data)
    best_model_name = max(results, key=lambda m: results[m]["f1_score"])
    best_pipeline = pipelines[best_model_name]

    # 5. Save best pipeline and metrics
    joblib.dump(best_pipeline, MODEL_PATH)

    summary = {
        "selected_model": best_model_name,
        "selection_metric": "f1_score",
        "dataset_total_samples": int(len(data)),
        "potable_samples": int((y == 1).sum()),
        "non_potable_samples": int((y == 0).sum()),
        "features": list(X.columns),
        "models": results,
        "rf_feature_importance": rf_feature_importance,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 6. Print comparison table
    print("\n=== AquaCheck Model Comparison (Test Set) ===")
    df_results = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1_score"]]
    print(df_results.to_string())
    print(f"\nSelected Best Model (by F1-score): {best_model_name}")
    print(f"Saved pipeline to: {MODEL_PATH}")
    print(f"Saved metrics to:  {METRICS_PATH}")


if __name__ == "__main__":
    main()

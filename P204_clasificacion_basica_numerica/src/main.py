"""P204 - Clasificación básica numérica (Wisconsin Breast Cancer).

Compara un estimador base (regresión logística) con uno flexible (KNN con
búsqueda de hiperparámetros). Genera en submission/:
    - base_estimator.pkl
    - flexible_estimator.pkl
    - metrics.json
    - model_comparison.csv
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "wisc_bc_data.csv"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

RANDOM_STATE = 123


def load_data():
    df = pd.read_csv(DATA_FILE)
    x = df.drop(columns=["id", "diagnosis"])
    y = (df["diagnosis"] == "M").astype(int)  # 1 = maligno
    return x, y


def evaluate(model, x, y):
    y_pred = model.predict(x)
    y_proba = model.predict_proba(x)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


def main():
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    x, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Estimador base
    base = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000)),
        ]
    )
    base.fit(x_train, y_train)

    # Estimador flexible
    flexible = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
        param_grid={
            "clf__n_neighbors": list(range(1, 31, 2)),
            "clf__weights": ["uniform", "distance"],
        },
        scoring="balanced_accuracy",
        cv=cv,
    )
    flexible.fit(x_train, y_train)

    with open(SUBMISSION_DIR / "base_estimator.pkl", "wb") as file:
        pickle.dump(base, file)
    with open(SUBMISSION_DIR / "flexible_estimator.pkl", "wb") as file:
        pickle.dump(flexible, file)

    metrics = {
        "positive_class": "M (maligno)",
        "test_size": 0.25,
        "random_state": RANDOM_STATE,
        "base_estimator": {
            "model": "StandardScaler + LogisticRegression",
            "train": evaluate(base, x_train, y_train),
            "test": evaluate(base, x_test, y_test),
        },
        "flexible_estimator": {
            "model": "StandardScaler + KNeighborsClassifier (GridSearchCV)",
            "best_params": flexible.best_params_,
            "cv_balanced_accuracy": flexible.best_score_,
            "train": evaluate(flexible, x_train, y_train),
            "test": evaluate(flexible, x_test, y_test),
        },
    }
    with open(SUBMISSION_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    rows = []
    for name in ["base_estimator", "flexible_estimator"]:
        for split in ["train", "test"]:
            rows.append({"model": name, "split": split, **metrics[name][split]})
    comparison = pd.DataFrame(rows).round(4)
    comparison.to_csv(SUBMISSION_DIR / "model_comparison.csv", index=False)

    print(comparison)


if __name__ == "__main__":
    main()

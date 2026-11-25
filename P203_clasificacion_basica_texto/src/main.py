"""Clasificación básica de texto: sentimiento de frases financieras.

Ejecutar desde la raíz de la actividad:
    python src/main.py
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "sentences.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"


def main():
    df = pd.read_csv(DATA_FILE)

    x_train, x_test, y_train, y_test = train_test_split(
        df["phrase"],
        df["target"],
        test_size=0.25,
        random_state=123456,
        stratify=df["target"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    clf = LogisticRegression(C=10, max_iter=1000, class_weight="balanced")
    clf.fit(x_train_vec, y_train)

    metrics = {}
    for name, x, y in [("train", x_train_vec, y_train), ("test", x_test_vec, y_test)]:
        y_pred = clf.predict(x)
        metrics[name] = {
            "accuracy": accuracy_score(y, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y, y_pred),
            "report": classification_report(y, y_pred, output_dict=True),
        }

    SUBMISSION_DIR.mkdir(exist_ok=True)
    with open(SUBMISSION_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(SUBMISSION_DIR / "clf.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(SUBMISSION_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"train accuracy: {metrics['train']['accuracy']:.4f}")
    print(f"test  accuracy: {metrics['test']['accuracy']:.4f}")
    print(f"test  balanced accuracy: {metrics['test']['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()

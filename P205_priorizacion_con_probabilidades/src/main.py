"""P205 - Priorización con probabilidades de default.

Genera en submission/:
    - calibration_summary.csv  (calibración por deciles de probabilidad)
    - threshold_tradeoff.csv   (métricas para distintos umbrales)
    - group_review.csv         (revisión por grupo `sex` al umbral elegido)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "risk_predictions.csv"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

REVIEW_THRESHOLD = 0.5


def classification_stats(y_true, y_score, threshold):
    flagged = y_score >= threshold
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    tn = int((~flagged & (y_true == 0)).sum())
    return {
        "flagged": int(flagged.sum()),
        "flagged_rate": flagged.mean(),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else np.nan,
    }


def calibration_summary(df, n_bins=10):
    df = df.copy()
    df["probability_bin"] = pd.qcut(
        df["default_probability"], q=n_bins, labels=False, duplicates="drop"
    ) + 1
    summary = (
        df.groupby("probability_bin")
        .agg(
            n=("observed_default", "size"),
            min_probability=("default_probability", "min"),
            max_probability=("default_probability", "max"),
            mean_predicted=("default_probability", "mean"),
            observed_rate=("observed_default", "mean"),
        )
        .reset_index()
    )
    summary["calibration_gap"] = summary["mean_predicted"] - summary["observed_rate"]
    return summary


def threshold_tradeoff(df):
    y = df["observed_default"].to_numpy()
    p = df["default_probability"].to_numpy()
    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.05), 2):
        rows.append({"threshold": threshold, **classification_stats(y, p, threshold)})
    return pd.DataFrame(rows)


def group_review(df, threshold):
    rows = []
    for group, sub in df.groupby("sex"):
        y = sub["observed_default"].to_numpy()
        p = sub["default_probability"].to_numpy()
        rows.append(
            {
                "sex": group,
                "n": len(sub),
                "threshold": threshold,
                "mean_predicted": p.mean(),
                "observed_rate": y.mean(),
                "calibration_gap": p.mean() - y.mean(),
                **classification_stats(y, p, threshold),
            }
        )
    return pd.DataFrame(rows)


def main():
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_FILE)

    calibration = calibration_summary(df).round(4)
    tradeoff = threshold_tradeoff(df).round(4)
    groups = group_review(df, REVIEW_THRESHOLD).round(4)

    calibration.to_csv(SUBMISSION_DIR / "calibration_summary.csv", index=False)
    tradeoff.to_csv(SUBMISSION_DIR / "threshold_tradeoff.csv", index=False)
    groups.to_csv(SUBMISSION_DIR / "group_review.csv", index=False)

    print(calibration, tradeoff, groups, sep="\n\n")


if __name__ == "__main__":
    main()

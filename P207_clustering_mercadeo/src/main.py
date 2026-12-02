"""P207 - Segmentación de adolescentes en redes sociales (k-means).

Genera en submission/:
    - segmented.csv
    - cluster_sizes.csv
    - cluster_profiles.csv
    - top_interests.csv
    - gender_profiles.csv
    - gradyear_profiles.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "snsdata.csv"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

N_CLUSTERS = 5
RANDOM_STATE = 2345
TOP_N = 5


def load_and_clean():
    df = pd.read_csv(DATA_FILE, na_values=["NA"])

    # Edades fuera de un rango plausible para estudiantes -> faltantes
    df.loc[(df["age"] < 13) | (df["age"] >= 20), "age"] = np.nan
    # Imputación de la edad con el promedio de su año de graduación
    df["age"] = df["age"].fillna(df.groupby("gradyear")["age"].transform("mean"))

    df["gender"] = df["gender"].fillna("unknown")
    df["female"] = (df["gender"] == "F").astype(int)
    df["no_gender"] = (df["gender"] == "unknown").astype(int)
    return df


def interest_columns(df):
    start = df.columns.get_loc("basketball")
    end = df.columns.get_loc("drugs")
    return list(df.columns[start : end + 1])


def main():
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean()
    interests = interest_columns(df)

    # log1p reduce el peso de conteos extremos (evita clusters de 1 persona)
    x = StandardScaler().fit_transform(np.log1p(df[interests]))
    kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
    df["cluster"] = kmeans.fit_predict(x) + 1

    df.to_csv(SUBMISSION_DIR / "segmented.csv", index=False)

    sizes = df["cluster"].value_counts().sort_index().rename_axis("cluster")
    sizes = sizes.reset_index(name="n")
    sizes["share"] = (sizes["n"] / sizes["n"].sum()).round(4)
    sizes.to_csv(SUBMISSION_DIR / "cluster_sizes.csv", index=False)

    profiles = df.groupby("cluster")[["age", "friends"] + interests].mean().round(4)
    profiles.reset_index().to_csv(SUBMISSION_DIR / "cluster_profiles.csv", index=False)

    # Intereses más distintivos de cada cluster (centroides estandarizados)
    centers = pd.DataFrame(kmeans.cluster_centers_, columns=interests)
    centers.index = centers.index + 1
    rows = []
    for cluster, center in centers.iterrows():
        for rank, (interest, score) in enumerate(
            center.sort_values(ascending=False).head(TOP_N).items(), start=1
        ):
            rows.append(
                {
                    "cluster": cluster,
                    "rank": rank,
                    "interest": interest,
                    "standardized_center": round(score, 4),
                    "mean_mentions": round(profiles.loc[cluster, interest], 4),
                }
            )
    pd.DataFrame(rows).to_csv(SUBMISSION_DIR / "top_interests.csv", index=False)

    gender = (
        df.groupby("cluster")
        .agg(
            n=("female", "size"),
            female_share=("female", "mean"),
            no_gender_share=("no_gender", "mean"),
            mean_age=("age", "mean"),
            mean_friends=("friends", "mean"),
        )
        .round(4)
        .reset_index()
    )
    gender.to_csv(SUBMISSION_DIR / "gender_profiles.csv", index=False)

    gradyear = pd.crosstab(df["cluster"], df["gradyear"], normalize="index").round(4)
    gradyear.columns = [f"gradyear_{c}" for c in gradyear.columns]
    gradyear.reset_index().to_csv(SUBMISSION_DIR / "gradyear_profiles.csv", index=False)

    print(sizes)
    print(gender)


if __name__ == "__main__":
    main()

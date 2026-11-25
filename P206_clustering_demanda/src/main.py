"""Clustering de perfiles diarios de demanda comercial de energía.

Cada día es un vector de 24 demandas horarias. Se normaliza cada día por su
demanda total (forma del perfil) y se agrupa con K-Means.

Ejecutar desde la raíz de la actividad:
    python src/main.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "demanda_comercial.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

HOURS = [f"H{h:02d}" for h in range(1, 25)]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
RANDOM_STATE = 12345


def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.dropna(subset=HOURS).sort_values("Fecha").reset_index(drop=True)
    return df


def normalize(df):
    values = df[HOURS].to_numpy()
    return values / values.sum(axis=1, keepdims=True)


def plot_demand(df):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Fecha"], df[HOURS].sum(axis=1) / 1e6, linewidth=0.7)
    ax.set_title("Demanda comercial diaria")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Demanda total diaria (millones)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SUBMISSION_DIR / "demanda-comercial.png", dpi=120)
    plt.close(fig)


def build_days_table(df):
    dias = df[["Fecha"]].copy()
    dias["dia_semana"] = df["Fecha"].dt.dayofweek.map(dict(enumerate(DIAS)))
    dias["demanda_total"] = df[HOURS].sum(axis=1)
    dias = pd.concat([dias, df[HOURS]], axis=1)
    dias.to_csv(SUBMISSION_DIR / "demanda-comercial-dias.csv", index=False)


def select_clusters(x):
    rows = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(x)
        rows.append(
            {
                "n_clusters": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(x, model.labels_),
            }
        )
    selection = pd.DataFrame(rows)
    selection.to_csv(SUBMISSION_DIR / "cluster-selection.csv", index=False)
    return int(selection.loc[selection["silhouette"].idxmax(), "n_clusters"])


def plot_profiles(model):
    fig, ax = plt.subplots(figsize=(10, 5))
    hours = np.arange(1, 25)
    for i, center in enumerate(model.cluster_centers_):
        ax.plot(hours, center, marker="o", label=f"Cluster {i}")
    ax.set_title("Perfiles típicos (centroides) de demanda horaria normalizada")
    ax.set_xlabel("Hora")
    ax.set_ylabel("Fracción de la demanda diaria")
    ax.set_xticks(hours)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SUBMISSION_DIR / "demanda-comercial-perfiles.png", dpi=120)
    plt.close(fig)


def plot_examples(x, labels, n_clusters, n_examples=20):
    rng = np.random.default_rng(RANDOM_STATE)
    hours = np.arange(1, 25)
    fig, axes = plt.subplots(1, n_clusters, figsize=(4 * n_clusters, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for cluster, ax in enumerate(axes):
        idx = np.flatnonzero(labels == cluster)
        sample = rng.choice(idx, size=min(n_examples, len(idx)), replace=False)
        for i in sample:
            ax.plot(hours, x[i], color=f"C{cluster}", alpha=0.4, linewidth=0.8)
        ax.set_title(f"Cluster {cluster} (n={len(idx)})")
        ax.set_xlabel("Hora")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Fracción de la demanda diaria")
    fig.suptitle("Ejemplos de patrones diarios por cluster")
    fig.tight_layout()
    fig.savefig(SUBMISSION_DIR / "demanda-comercial-patrones-ejemplo.png", dpi=120)
    plt.close(fig)


def main():
    SUBMISSION_DIR.mkdir(exist_ok=True)
    df = load_data()
    x = normalize(df)

    plot_demand(df)
    build_days_table(df)

    n_clusters = select_clusters(x)
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE).fit(x)
    labels = model.labels_

    clusters = df[["Fecha"]].copy()
    clusters["dia_semana"] = df["Fecha"].dt.dayofweek.map(dict(enumerate(DIAS)))
    clusters["cluster"] = labels
    clusters.to_csv(SUBMISSION_DIR / "demanda-comercial-clusters.csv", index=False)

    plot_profiles(model)
    plot_examples(x, labels, n_clusters)

    # Perfil recibido: se clasifica el último día disponible como si fuera un
    # perfil nuevo recibido y se reporta su distancia a cada centroide.
    received = x[-1:]
    distances = np.linalg.norm(model.cluster_centers_ - received, axis=1)
    perfil = pd.DataFrame(received, columns=HOURS)
    perfil.insert(0, "Fecha", df["Fecha"].iloc[-1].date())
    perfil["cluster_asignado"] = int(model.predict(received)[0])
    for i, d in enumerate(distances):
        perfil[f"distancia_cluster_{i}"] = d
    perfil.to_csv(SUBMISSION_DIR / "perfil-recibido.csv", index=False)

    print(f"Número de clusters seleccionado: {n_clusters}")
    print(pd.crosstab(clusters["dia_semana"], clusters["cluster"]).reindex(DIAS))


if __name__ == "__main__":
    main()

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def leer(nombre):
    """Lee una tabla separada por tabuladores de la carpeta data/."""
    return pd.read_csv(DATA_DIR / nombre, sep="\t")


def pregunta_07():
    """
    Usando `data/tbl0.tsv`, sume los valores de la columna `c2` para cada
    categoría de la columna `c1`. Retorne una Serie de Pandas cuyo índice son
    las categorías, en orden alfabético, y cuyos valores son las sumas.

    Ejemplo del formato de la respuesta:

        c1
        A    37
        B    36
        C    27
        ...
    """

    return leer("tbl0.tsv").groupby("c1")["c2"].sum()

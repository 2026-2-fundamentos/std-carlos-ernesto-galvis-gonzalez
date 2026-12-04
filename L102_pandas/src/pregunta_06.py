from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def leer(nombre):
    """Lee una tabla separada por tabuladores de la carpeta data/."""
    return pd.read_csv(DATA_DIR / nombre, sep="\t")


def pregunta_06():
    """
    Usando `data/tbl1.tsv`, obtenga los valores distintos de la columna `c4`,
    conviértalos a mayúsculas y retórnelos como una lista ordenada
    alfabéticamente.

    Ejemplo del formato de la respuesta:

        ["A", "B", "C", "D", "E", "F", "G"]
    """

    return sorted(leer("tbl1.tsv")["c4"].str.upper().unique().tolist())

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def leer(nombre):
    """Lee una tabla separada por tabuladores de la carpeta data/."""
    return pd.read_csv(DATA_DIR / nombre, sep="\t")


def pregunta_01():
    """
    ¿Cuántos registros tiene la tabla `data/tbl0.tsv`? Retorne la cantidad
    como un número entero.

    Ejemplo del formato de la respuesta:

        40
    """

    return len(leer("tbl0.tsv"))

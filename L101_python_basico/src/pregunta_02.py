import csv
import gzip
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "data.csv.gz"


def leer_datos():
    """Lee el archivo y retorna una lista de registros (listas de texto)."""
    with gzip.open(DATA_FILE, "rt", encoding="utf-8") as file:
        return [row for row in csv.reader(file, delimiter="\t") if row]


def parsear_metricas(texto):
    """'aaa:1,bbb:2' -> [('aaa', 1), ('bbb', 2)]"""
    pares = []
    for item in texto.split(","):
        clave, valor = item.split(":")
        pares.append((clave, int(valor)))
    return pares


def pregunta_02():
    """
    Cuente cuántos registros hay para cada letra de la primera columna
    (`letter`). Retorne una lista de tuplas `(letra, cantidad)` ordenada
    alfabéticamente por la letra.

    Ejemplo del formato de la respuesta:

        [("A", 8), ("B", 7), ("C", 5), ...]
    """

    conteo = {}
    for row in leer_datos():
        conteo[row[0]] = conteo.get(row[0], 0) + 1
    return sorted(conteo.items())

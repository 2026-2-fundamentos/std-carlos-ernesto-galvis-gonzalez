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


def pregunta_10():
    """
    Para cada registro del archivo, en el mismo orden en que aparecen,
    retorne una tupla con la letra de la primera columna (`letter`), la
    cantidad de elementos de la cuarta columna (`codes`) y la cantidad de
    pares de la quinta columna (`metrics`). El resultado es una lista con una
    tupla por registro.

    Ejemplo del formato de la respuesta:

        [("E", 3, 5), ("A", 3, 4), ("B", 4, 4), ...]
    """

    return [
        (row[0], len(row[3].split(",")), len(row[4].split(",")))
        for row in leer_datos()
    ]

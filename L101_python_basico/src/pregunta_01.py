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


def pregunta_01():
    """
    Calcule la suma de los valores de la segunda columna (`value`) del
    archivo `data/data.csv.gz` y retorne el resultado como un número entero.

    Ejemplo del formato de la respuesta:

        214
    """

    return sum(int(row[1]) for row in leer_datos())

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


def pregunta_12():
    """
    Para cada letra de la primera columna (`letter`), sume todos los valores
    numéricos de los pares `clave:valor` de la quinta columna (`metrics`).
    Retorne un diccionario `{letra: suma}` con las letras en orden alfabético.

    Ejemplo del formato de la respuesta:

        {"A": 177, "B": 187, "C": 114, ...}
    """

    sumas = {}
    for row in leer_datos():
        total = sum(valor for _, valor in parsear_metricas(row[4]))
        sumas[row[0]] = sumas.get(row[0], 0) + total
    return dict(sorted(sumas.items()))

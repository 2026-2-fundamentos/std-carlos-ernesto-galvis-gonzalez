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


def pregunta_09():
    """
    Cuente cuántas veces aparece cada clave en la quinta columna (`metrics`)
    de todo el archivo. Retorne un diccionario `{clave: cantidad}` con las
    claves en orden alfabético.

    Ejemplo del formato de la respuesta:

        {"aaa": 13, "bbb": 16, "ccc": 23, ...}
    """

    conteo = {}
    for row in leer_datos():
        for clave, _ in parsear_metricas(row[4]):
            conteo[clave] = conteo.get(clave, 0) + 1
    return dict(sorted(conteo.items()))

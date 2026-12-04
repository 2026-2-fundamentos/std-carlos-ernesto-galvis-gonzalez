import json
import re
from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "ventas.csv.gz"
REPORT_FILE = ACTIVITY_DIR / "submission" / "data_quality_report.json"

REQUIRED_COLUMNS = [
    "supplier_id",
    "supplier",
    "country",
    "city",
    "purchase_date",
    "amount",
    "discount",
    "weight",
    "units",
    "unit_price",
    "contact_email",
]
EMAIL_PATTERN = r"[^@\s]+@[^@\s]+\.[^@\s]+"


def normalizar_encabezado(nombre):
    return nombre.replace("\ufeff", "").strip().lower().replace(" ", "_")


def es_faltante(serie):
    """Celdas vacías o con el texto N/A."""
    return serie.isna() | serie.str.strip().isin(["", "N/A"])


def main():
    """
    Antes de limpiar o analizar un conjunto de datos, un analista debe
    documentar qué problemas tiene. En este laboratorio usted no va a limpiar
    `data/ventas.csv.gz`: va a construir un reporte de calidad que deje evidencia
    de sus problemas, tal como están en el archivo.

    Lea `data/ventas.csv.gz` sin modificar sus valores. Para trabajar con los
    encabezados, normalícelos: páselos a minúsculas, elimine los espacios al
    inicio y al final (y cualquier marca BOM) y reemplace los espacios
    internos por `_`. Las columnas requeridas son `supplier_id`, `supplier`,
    `country`, `city`, `purchase_date`, `amount`, `discount`, `weight`,
    `units`, `unit_price` y `contact_email`.

    Escriba el reporte en `submission/data_quality_report.json` con estas
    claves:

    - `row_count`: cantidad de filas de datos.
    - `column_count`: cantidad de columnas.
    - `missing_required_columns`: lista ordenada de columnas requeridas que no
      están en el archivo.
    - `unexpected_columns`: lista ordenada de columnas del archivo que no son
      requeridas.
    - `duplicate_row_count`: cantidad de filas idénticas a una fila anterior.
    - `duplicate_supplier_id_row_count`: cantidad de filas cuyo `supplier_id`
      aparece más de una vez (cuente todas esas filas, no solo las
      repetidas).
    - `missing_value_count_by_column`: diccionario con la cantidad de valores
      faltantes de cada columna. Considere faltantes las celdas vacías y las
      que contienen `N/A`.
    - `invalid_email_count`: cantidad de valores de `contact_email` que no
      tienen la forma `usuario@dominio.extension`.
    - `invalid_unit_count`: cantidad de valores numéricos de `units` que no son
      enteros positivos. Los valores faltantes no se cuentan aquí.
    - `country_values`: lista ordenada de los valores distintos de `country`,
      escritos exactamente como aparecen en el archivo.

    La función también debe retornar el reporte como un diccionario.

    Ejemplo del formato del reporte:

        {
          "row_count": 103,
          "column_count": 11,
          "missing_required_columns": [],
          ...
          "country_values": [" Colombia ", "CO", ...]
        }
    """

    # dtype=str y keep_default_na=False: se lee el archivo tal como está
    df = pd.read_csv(DATA_FILE, dtype=str, keep_default_na=False)
    df.columns = [normalizar_encabezado(c) for c in df.columns]

    faltantes = {col: int(es_faltante(df[col]).sum()) for col in df.columns}

    emails = df["contact_email"]
    emails_presentes = emails[~es_faltante(emails)]
    invalid_emails = int((~emails_presentes.str.fullmatch(EMAIL_PATTERN)).sum())

    units = pd.to_numeric(df["units"].where(~es_faltante(df["units"])), errors="coerce")
    units = units.dropna()
    invalid_units = int(((units <= 0) | (units % 1 != 0)).sum())

    report = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_required_columns": sorted(set(REQUIRED_COLUMNS) - set(df.columns)),
        "unexpected_columns": sorted(set(df.columns) - set(REQUIRED_COLUMNS)),
        "duplicate_row_count": int(df.duplicated().sum()),
        "duplicate_supplier_id_row_count": int(
            df["supplier_id"].duplicated(keep=False).sum()
        ),
        "missing_value_count_by_column": faltantes,
        "invalid_email_count": invalid_emails,
        "invalid_unit_count": invalid_units,
        "country_values": sorted(df["country"].unique().tolist()),
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))

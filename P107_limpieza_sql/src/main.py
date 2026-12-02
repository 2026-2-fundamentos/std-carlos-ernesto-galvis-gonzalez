"""P107 - Limpieza de datos de ventas con SQL (SQLite).

Carga data/ventas.csv en una base SQLite, limpia cada columna con SQL y
guarda el resultado en submission/ventas.csv.
"""

import re
import sqlite3
from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ACTIVITY_DIR / "data" / "ventas.csv"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "ventas.csv"

MISSING = ("", "N/A", "NA", "SIN CORREO")


# ---------------------------------------------------------------------------
# Funciones auxiliares registradas en SQLite (para reglas difíciles en SQL)
# ---------------------------------------------------------------------------


def parse_date(value):
    """Convierte los distintos formatos de fecha a YYYY-MM-DD."""
    if value is None:
        return None
    value = value.strip()
    patterns = [
        (r"(\d{4})-(\d{2})-(\d{2})", lambda y, m, d: (y, m, d)),  # 2026-07-07
        (r"(\d{4})/(\d{2})/(\d{2})", lambda y, m, d: (y, m, d)),  # 2026/04/04
        (r"(\d{2})\.(\d{2})\.(\d{4})", lambda d, m, y: (y, m, d)),  # 06.06.2026
        (r"(\d{2})-(\d{2})-(\d{2})", lambda d, m, y: ("20" + y, m, d)),  # 05-05-26
    ]
    for pattern, order in patterns:
        match = re.fullmatch(pattern, value)
        if match:
            year, month, day = order(*match.groups())
            return f"{year}-{month}-{day}"

    match = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", value)
    if match:  # DD/MM/YYYY, salvo que el segundo número sea > 12 (MM/DD/YYYY)
        first, second, year = match.groups()
        if int(second) > 12:
            return f"{year}-{first}-{second}"
        return f"{year}-{second}-{first}"
    return None


def parse_amount(value):
    """'$480,000', 'COP 980,000', '480.000', '250.00K' -> número."""
    if value is None:
        return None
    value = value.strip().upper()
    if value in MISSING:
        return None
    if value.endswith("K"):
        return float(value[:-1]) * 1000
    value = value.replace("COP", "").replace("$", "").replace(",", "").strip()
    return float(value.replace(".", ""))


def parse_weight(value):
    """'50000 g', '0.0050 ton', '5 kg', '12' -> kilogramos."""
    if value is None:
        return None
    value = value.strip().replace(",", ".")
    if value.upper() in MISSING:
        return None
    factors = {"g": 0.001, "kg": 1, "ton": 1000}
    parts = value.split()
    unit = parts[1].lower() if len(parts) > 1 else "kg"
    return round(float(parts[0]) * factors[unit], 4)


def parse_unit_price(value):
    """'$1,050,000.00', '1.750.000.00', '96000.00' -> número."""
    if value is None:
        return None
    value = value.strip().replace("$", "").replace(",", "")
    if value.count(".") > 1:
        integer_part, decimal_part = value.rsplit(".", 1)
        value = integer_part.replace(".", "") + "." + decimal_part
    return float(value)


def py_lower(value):
    """LOWER de SQLite no convierte letras con tilde (Í, Á); esta sí."""
    return None if value is None else value.lower()


def to_int(value):
    """Entero o NULL si el valor no es numérico."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def collapse_spaces(value):
    return None if value is None else re.sub(r"\s+", " ", value.strip())


# ---------------------------------------------------------------------------
# Limpieza en SQL
# ---------------------------------------------------------------------------

CLEANING_QUERY = """
WITH base AS (
    SELECT
        TRIM(supplier_id)                    AS supplier_id,
        collapse_spaces(supplier)            AS supplier,
        UPPER(TRIM(country))                 AS country,
        py_lower(TRIM(city))                    AS city,
        TRIM(purchase_date)                  AS purchase_date,
        amount,
        UPPER(TRIM(REPLACE(discount, '%', ''))) AS discount,
        weight,
        units,
        unit_price,
        py_lower(TRIM(contact_email))           AS contact_email
    FROM raw_sales
)
SELECT
    supplier_id,
    CASE py_lower(supplier)
        WHEN 'amazon web services colombia'  THEN 'Amazon Web Services Colombia'
        WHEN 'bancolombia s.a.'              THEN 'Bancolombia S.A.'
        WHEN 'cementos argos sa'             THEN 'Cementos Argos S.A.'
        WHEN 'cementos argos s.a.'           THEN 'Cementos Argos S.A.'
        WHEN 'corona sas'                    THEN 'Corona S.A.S.'
        WHEN 'corona s.a.s.'                 THEN 'Corona S.A.S.'
        WHEN 'ecopetrol s.a.'                THEN 'Ecopetrol S.A.'
        WHEN 'google colombia ltda.'         THEN 'Google Colombia Ltda.'
        WHEN 'grupo éxito s.a.'              THEN 'Grupo Éxito S.A.'
        WHEN 'ibm colombia sas.'             THEN 'IBM Colombia S.A.S.'
        WHEN 'ibm colombia s.a.s.'           THEN 'IBM Colombia S.A.S.'
        WHEN 'microsoft colombia inc.'       THEN 'Microsoft Colombia Inc.'
        WHEN 'nutresa sa'                    THEN 'Nutresa S.A.'
        WHEN 'nutresa s.a.'                  THEN 'Nutresa S.A.'
        WHEN 'oracle colombia ltda.'         THEN 'Oracle Colombia Ltda.'
        WHEN 'postobón s.a.'                 THEN 'Postobón S.A.'
        WHEN 'postobon s.a.'                 THEN 'Postobón S.A.'
        WHEN 'sap colombia sas'              THEN 'SAP Colombia S.A.S.'
        WHEN 'sap colombia s.a.s.'           THEN 'SAP Colombia S.A.S.'
        WHEN 'schneider electric'            THEN 'Schneider Electric'
        WHEN 'siemens s.a.s.'                THEN 'Siemens S.A.S.'
        WHEN 'sura s.a.'                     THEN 'Sura S.A.'
        WHEN 'telefónica colombia'           THEN 'Telefónica Colombia'
        ELSE supplier
    END AS supplier,
    CASE WHEN country IN ('CO', 'COL', 'COLOMBIA') THEN 'COL' ELSE country END AS country,
    CASE
        WHEN city IN ('bogotá', 'bogota')     THEN 'Bogotá'
        WHEN city IN ('medellín', 'medellin') THEN 'Medellín'
        WHEN city IN ('sopó', 'sopo')         THEN 'Sopó'
        WHEN city = 'tenjo'                   THEN 'Tenjo'
        ELSE city
    END AS city,
    parse_date(purchase_date) AS purchase_date,
    parse_amount(amount)      AS amount,
    CASE
        WHEN discount IS NULL OR discount IN ('', 'N/A') THEN NULL
        WHEN CAST(discount AS REAL) > 1 THEN CAST(discount AS REAL) / 100
        ELSE CAST(discount AS REAL)
    END AS discount,
    parse_weight(weight)         AS weight,
    to_int(units)                AS units,
    parse_unit_price(unit_price) AS unit_price,
    CASE WHEN contact_email IN ('', 'sin correo') THEN NULL ELSE contact_email END
        AS contact_email
FROM base
"""


def main():
    raw = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip().str.lower().str.replace(" ", "_")
    raw = raw.replace({"": None})

    connection = sqlite3.connect(":memory:")
    for name, function in [
        ("parse_date", parse_date),
        ("parse_amount", parse_amount),
        ("parse_weight", parse_weight),
        ("parse_unit_price", parse_unit_price),
        ("collapse_spaces", collapse_spaces),
        ("py_lower", py_lower),
        ("to_int", to_int),
    ]:
        connection.create_function(name, 1, function)

    raw.to_sql("raw_sales", connection, index=False)
    clean = pd.read_sql_query(CLEANING_QUERY, connection)
    connection.close()

    clean["units"] = clean["units"].astype("Int64")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUTPUT_FILE, index=False)
    print(clean.head())


if __name__ == "__main__":
    main()

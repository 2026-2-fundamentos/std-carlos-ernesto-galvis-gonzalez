"""P109 - Anonimización de clientes con SQL (SQLite).

Suprime identificadores directos, enmascara la tarjeta, seudonimiza el
documento y generaliza edad, ciudad y ocupación. Guarda el resultado en
submission/anonymized.csv.
"""

import hashlib
import hmac
import sqlite3
from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ACTIVITY_DIR / "data"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "anonymized.csv"
SECRET = b"clave-secreta-del-programa"

AGE_GROUP = """
    CASE
        WHEN age BETWEEN 20 AND 29 THEN '20-29'
        WHEN age BETWEEN 30 AND 39 THEN '30-39'
        WHEN age BETWEEN 40 AND 49 THEN '40-49'
        WHEN age BETWEEN 50 AND 59 THEN '50-59'
        WHEN age BETWEEN 60 AND 69 THEN '60-69'
    END"""

REGION = """
    CASE
        WHEN city IN ('Medellín', 'Bello', 'Envigado', 'Itagüí', 'Rionegro',
                      'Bogotá', 'Manizales', 'Pereira', 'Bucaramanga') THEN 'Andina'
        WHEN city IN ('Barranquilla', 'Cartagena') THEN 'Caribe'
        WHEN city = 'Cali' THEN 'Pacífica'
    END"""

OCCUPATION_GROUP = """
    CASE
        WHEN occupation IN ('Administradora', 'Abogada', 'Analista financiera',
                            'Contadora') THEN 'Servicios profesionales'
        WHEN occupation IN ('Arquitecta', 'Diseñadora gráfica',
                            'Ingeniero de sistemas') THEN 'Tecnología y diseño'
        WHEN occupation IN ('Médico', 'Enfermera', 'Docente') THEN 'Salud y educación'
        WHEN occupation IN ('Comerciante', 'Técnico electricista') THEN 'Comercio y oficios'
    END"""


def pseudonymize(document_id):
    """Seudónimo estable: HMAC-SHA256 del documento con una clave secreta."""
    digest = hmac.new(SECRET, str(document_id).encode(), hashlib.sha256).hexdigest()
    return f"CUST-{digest[:12].upper()}"


def main():
    raw = pd.read_csv(DATA_DIR / "raw.csv")
    auxiliary = pd.read_csv(DATA_DIR / "auxiliary.csv")

    connection = sqlite3.connect(":memory:")
    connection.create_function("pseudonymize", 1, pseudonymize)
    raw.reset_index(names="row_id").to_sql("raw_customers", connection, index=False)
    auxiliary.to_sql("auxiliary_customers", connection, index=False)

    connection.execute(
        f"""
        CREATE TABLE anonymized_customers AS
        SELECT
            printf('********%04d', CAST(loyalty_card_number AS INTEGER) % 10000)
                AS loyalty_card_number,
            annual_spend,
            pseudonymize(document_id) AS customer_id,
            {AGE_GROUP} AS age_group,
            {REGION} AS region,
            {OCCUPATION_GROUP} AS occupation_group,
            row_id
        FROM raw_customers
        """
    )

    # Riesgo residual: cuántos registros anonimizados coinciden con cada
    # persona de la tabla auxiliar (ataque por enlace)
    attack = pd.read_sql_query(
        f"""
        WITH auxiliary_groups AS (
            SELECT name,
                   {AGE_GROUP} AS age_group,
                   {REGION} AS region,
                   {OCCUPATION_GROUP} AS occupation_group
            FROM auxiliary_customers
        )
        SELECT a.name, COUNT(*) AS candidate_records
        FROM auxiliary_groups a
        JOIN anonymized_customers n USING (age_group, region, occupation_group)
        GROUP BY a.name
        ORDER BY candidate_records, a.name
        """,
        connection,
    )

    anonymized = pd.read_sql_query(
        """
        SELECT loyalty_card_number, annual_spend, customer_id,
               age_group, region, occupation_group
        FROM anonymized_customers
        ORDER BY row_id
        """,
        connection,
    )
    connection.close()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(OUTPUT_FILE, index=False)
    print(attack.head())


if __name__ == "__main__":
    main()

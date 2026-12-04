from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "solicitudes_de_credito.csv.gz"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "solicitudes_de_credito.csv"

TEXT_COLUMNS = [
    "sexo",
    "tipo_de_emprendimiento",
    "idea_negocio",
    "barrio",
    "línea_credito",
]
COLUMNS = [
    "sexo",
    "tipo_de_emprendimiento",
    "idea_negocio",
    "barrio",
    "estrato",
    "comuna_ciudadano",
    "fecha_de_beneficio",
    "monto_del_credito",
    "línea_credito",
]


def limpiar_texto(serie):
    """Minúsculas, '_' y '-' como espacios, espacios repetidos colapsados."""
    return (
        serie.str.lower()
        .str.replace(r"[_\-]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def limpiar_fecha(serie):
    """Fechas D/MM/AAAA, DD/MM/AAAA o AAAA/MM/DD -> AAAA-MM-DD."""
    dia_primero = pd.to_datetime(serie, format="%d/%m/%Y", errors="coerce")
    anio_primero = pd.to_datetime(serie, format="%Y/%m/%d", errors="coerce")
    return dia_primero.fillna(anio_primero).dt.strftime("%Y-%m-%d")


def limpiar_monto(serie):
    """'$ 1,234,567.00' -> 1234567"""
    texto = serie.str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(texto).round().astype(int)


def pregunta_01():
    """
    El archivo `data/solicitudes_de_credito.csv.gz` contiene las solicitudes de
    un programa de crédito, pero llegó sucio: tiene una columna de índice que
    no pertenece a los datos, registros duplicados, registros incompletos y
    valores que representan lo mismo escritos de formas distintas en los
    campos de texto, las fechas, el estrato y el monto.

    Su tarea es limpiarlo y guardar el resultado en
    `submission/solicitudes_de_credito.csv`, usando punto y coma (`;`) como
    separador y sin el índice de Pandas.

    El archivo limpio debe cumplir lo siguiente:

    - Contiene solamente las nueve columnas `sexo`, `tipo_de_emprendimiento`,
      `idea_negocio`, `barrio`, `estrato`, `comuna_ciudadano`,
      `fecha_de_beneficio`, `monto_del_credito` y `línea_credito`, en ese
      orden.
    - Los campos de texto están en minúsculas y sus palabras separadas por
      espacios.
    - `estrato` y `monto_del_credito` son números enteros, sin símbolos ni
      separadores de miles.
    - Todas las fechas de `fecha_de_beneficio` usan un mismo formato, por
      ejemplo `AAAA-MM-DD`.
    - No hay registros incompletos. La única excepción es
      `comuna_ciudadano`: sus valores faltantes son parte de los datos
      originales y deben conservarse.
    - No hay registros duplicados.

    Ejemplo del formato del archivo:

        sexo;tipo_de_emprendimiento;idea_negocio;barrio;estrato;...
        femenino;comercio;almacen de ropa en;los cerros el vergel;2;...
        ...
    """

    df = pd.read_csv(DATA_FILE, sep=";", index_col=0, dtype=str)

    for columna in TEXT_COLUMNS:
        df[columna] = limpiar_texto(df[columna])

    df["estrato"] = pd.to_numeric(df["estrato"]).astype(int)
    df["comuna_ciudadano"] = pd.to_numeric(df["comuna_ciudadano"]).astype("Int64")
    df["fecha_de_beneficio"] = limpiar_fecha(df["fecha_de_beneficio"].str.strip())
    df["monto_del_credito"] = limpiar_monto(df["monto_del_credito"])

    # Registros incompletos (salvo comuna_ciudadano) y duplicados
    df = df.dropna(subset=[c for c in COLUMNS if c != "comuna_ciudadano"])
    df = df.drop_duplicates()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(OUTPUT_FILE, sep=";", index=False)


if __name__ == "__main__":
    pregunta_01()

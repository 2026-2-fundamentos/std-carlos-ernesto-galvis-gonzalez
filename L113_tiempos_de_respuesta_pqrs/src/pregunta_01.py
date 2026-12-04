from pathlib import Path

import numpy as np
import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ACTIVITY_DIR / "data"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

CHANNEL_FILES = {
    "letter": "historical_requests_letter.csv.gz",
    "web": "historical_requests_web.csv.gz",
}
DEADLINE_BUSINESS_DAYS = 15
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def leer_solicitudes():
    """Une los dos canales, quitando filas idénticas dentro de cada canal."""
    canales = []
    for channel, archivo in CHANNEL_FILES.items():
        df = pd.read_csv(DATA_DIR / archivo).drop_duplicates()
        df["channel"] = channel
        canales.append(df)
    return pd.concat(canales, ignore_index=True)


def calcular_tiempos(df):
    df = df.copy()
    df["in_date"] = pd.to_datetime(df["in_date"])
    df["out_date"] = pd.to_datetime(df["out_date"])
    df["answered"] = df["out_date"].notna()
    df["year"] = df["in_date"].dt.year

    df["calendar_days"] = (df["out_date"] - df["in_date"]).dt.days

    # Días de lunes a viernes en el intervalo (in_date, out_date]
    df["business_days"] = np.nan
    respondidas = df["answered"]
    inicio = (df.loc[respondidas, "in_date"] + pd.Timedelta(days=1)).values.astype(
        "datetime64[D]"
    )
    fin = (df.loc[respondidas, "out_date"] + pd.Timedelta(days=1)).values.astype(
        "datetime64[D]"
    )
    df.loc[respondidas, "business_days"] = np.busday_count(inicio, fin)

    # Las pendientes no cumplen (NaN <= 15 es False)
    df["on_time"] = df["business_days"] <= DEADLINE_BUSINESS_DAYS
    return df


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una entidad pública recibe peticiones, quejas, reclamos y sugerencias
    (PQRS) por dos canales, la página web y las cartas, y la ley le da 15 días
    hábiles para responder cada una. Su tarea es medir si la entidad cumple
    ese plazo.

    Los archivos `data/historical_requests_web.csv.gz` y
    `data/historical_requests_letter.csv.gz` tienen una fila por solicitud
    recibida entre 2016 y 2021 por cada canal, con su identificador
    (`record_id`), la fecha de entrada (`in_date`), el día de la semana de
    entrada (`day_name`) y la fecha de respuesta (`out_date`). Si `out_date`
    está vacía, la solicitud todavía no ha sido respondida.

    Tenga en cuenta lo siguiente:

    - Algunas solicitudes aparecen repetidas: elimine las filas idénticas
      dentro de cada canal, para contar cada solicitud una sola vez. Las
      filas sin `record_id` son solicitudes válidas.
    - Llame `letter` al canal de las cartas y `web` al de la página web.
    - Los días hábiles de respuesta son los días de lunes a viernes
      posteriores a la fecha de entrada, hasta la fecha de respuesta
      incluida. Por ejemplo, una solicitud que entra un viernes y se responde
      el lunes siguiente tardó 1 día hábil. No considere los festivos.
    - Los días calendario de respuesta son la diferencia entre la fecha de
      respuesta y la de entrada.
    - Una solicitud cumple el plazo si fue respondida en 15 días hábiles o
      menos. Una solicitud pendiente no ha cumplido el plazo.
    - `on_time_rate` es la proporción de solicitudes que cumplen el plazo,
      sobre el total de solicitudes, incluidas las pendientes.
    - Las medianas de días se calculan solamente con las solicitudes
      respondidas.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `channel_summary.csv`, con una fila por canal, en orden alfabético:
       `channel`, `requests`, `answered`, `pending`,
       `median_business_days` y `on_time_rate`.

    2. `yearly_summary.csv`, con una fila por año de entrada y canal,
       ordenada por año y luego por canal: `year`, `channel`, `requests`,
       `pending` y `on_time_rate`.

    3. `entry_day_summary.csv`, con una fila por día de entrada, de lunes a
       domingo, con los dos canales juntos: `day_name`, `requests`,
       `median_calendar_days` y `median_business_days`.

    Observe en el tercer archivo cómo cambia la lectura del tiempo de
    respuesta según se cuenten días calendario o días hábiles.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `channel_summary.csv`:

        channel,requests,answered,pending,median_business_days,on_time_rate
        letter,28138,...
        ...
    """

    df = calcular_tiempos(leer_solicitudes())

    channels = (
        df.groupby("channel")
        .agg(
            requests=("channel", "size"),
            answered=("answered", "sum"),
            median_business_days=("business_days", "median"),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
    )
    channels["pending"] = channels["requests"] - channels["answered"]
    channels = channels[
        ["channel", "requests", "answered", "pending", "median_business_days", "on_time_rate"]
    ]

    yearly = (
        df.groupby(["year", "channel"])
        .agg(
            requests=("channel", "size"),
            answered=("answered", "sum"),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
    )
    yearly["pending"] = yearly["requests"] - yearly["answered"]
    yearly = yearly[["year", "channel", "requests", "pending", "on_time_rate"]]

    days = (
        df.groupby("day_name")
        .agg(
            requests=("day_name", "size"),
            median_calendar_days=("calendar_days", "median"),
            median_business_days=("business_days", "median"),
        )
        .reindex(DAY_ORDER)
        .reset_index()
    )

    channels = channels.round({"on_time_rate": 4})
    yearly = yearly.round({"on_time_rate": 4})

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    channels.to_csv(SUBMISSION_DIR / "channel_summary.csv", index=False)
    yearly.to_csv(SUBMISSION_DIR / "yearly_summary.csv", index=False)
    days.to_csv(SUBMISSION_DIR / "entry_day_summary.csv", index=False)

    return channels, yearly, days


if __name__ == "__main__":
    for tabla in pregunta_01():
        print(tabla, end="\n\n")

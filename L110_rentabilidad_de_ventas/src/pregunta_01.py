from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "superstore_orders.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

DISCOUNT_BANDS = ["0%", "1%-5%", "6%-10%", "más de 10%"]
SEGMENT_KEYS = ["Customer Segment", "Product Category"]
MIN_SEGMENT_LINES = 100
TOP_SEGMENTS = 5


def leer_pedidos():
    # Archivo con separador ';' y coma decimal (formato latino)
    df = pd.read_csv(DATA_FILE, sep=";", decimal=",", encoding="utf-8-sig")
    df["loss"] = (-df["Profit"]).clip(lower=0)  # pérdida como número positivo
    df["is_loss"] = df["Profit"] < 0
    return df


def rango_descuento(discount):
    if discount == 0:
        return "0%"
    if discount <= 0.05:
        return "1%-5%"
    if discount <= 0.10:
        return "6%-10%"
    return "más de 10%"


def resumir(grupo):
    """Métricas comunes para un grupo de líneas de pedido."""
    sales = grupo["Sales"].sum()
    profit = grupo["Profit"].sum()
    return pd.Series(
        {
            "lines": len(grupo),
            "orders": grupo["Order ID"].nunique(),
            "sales": sales,
            "profit": profit,
            "profit_margin": profit / sales,
            "loss_lines": int(grupo["is_loss"].sum()),
            "loss_line_rate": grupo["is_loss"].mean(),
            "lost_profit": grupo["loss"].sum(),
        }
    )


def redondear(df):
    df = df.copy()
    for col in ["sales", "profit", "profit_margin", "loss_line_rate", "lost_profit"]:
        if col in df.columns:
            df[col] = df[col].astype(float).round(4)
    for col in ["lines", "orders", "loss_lines"]:
        if col in df.columns:
            df[col] = df[col].astype(int)
    return df


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una cadena de suministros de oficina vende mucho, pero la gerencia
    sospecha que parte de esas ventas no deja utilidad. El archivo
    `data/superstore_orders.csv.gz` tiene una fila por línea de pedido, con
    el número de pedido (`Order ID`), las ventas (`Sales`), la utilidad
    (`Profit`), el descuento aplicado (`Discount`, como proporción), el
    segmento del cliente (`Customer Segment`) y la categoría del producto
    (`Product Category`). Una utilidad negativa significa que la línea se
    vendió con pérdida.

    Use estas definiciones:

    - Margen (`profit_margin`): utilidad sobre ventas.
    - Línea con pérdida: una línea cuya utilidad es negativa.
    - `loss_line_rate`: la proporción de líneas con pérdida.
    - `lost_profit`: la suma de las pérdidas de las líneas con pérdida,
      escrita como número positivo.
    - Rango de descuento (`discount_band`): `0%` si no hubo descuento,
      `1%-5%` si fue mayor que 0 y hasta 5 %, `6%-10%` si fue mayor que 5 % y
      hasta 10 %, y `más de 10%` en otro caso.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `profitability_summary.csv`, con una sola fila: `lines` (cantidad de
       líneas), `orders` (pedidos distintos), `sales`, `profit`,
       `profit_margin`, `loss_lines` (cantidad de líneas con pérdida),
       `loss_line_rate` y `lost_profit`.

    2. `discount_summary.csv`, con una fila por rango de descuento, en el
       orden en que se definieron arriba: `discount_band`, `lines`, `sales`,
       `profit`, `profit_margin`, `loss_line_rate` y `lost_profit`.

    3. `priority_segments.csv`, con los cinco segmentos segmento–categoría
       que más utilidad pierden: `Customer Segment`, `Product Category`,
       `lines`, `sales`, `profit`, `profit_margin` y `lost_profit`. Considere
       solamente segmentos con al menos 100 líneas y ordénelos por
       `lost_profit` de mayor a menor.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `discount_summary.csv`:

        discount_band,lines,sales,profit,profit_margin,loss_line_rate,...
        0%,166,170539.05,29472.3789,0.1728,0.488,...
        ...
    """

    df = leer_pedidos()

    # 1. Resumen general
    summary = redondear(resumir(df).to_frame().T)

    # 2. Resumen por rango de descuento
    df["discount_band"] = df["Discount"].apply(rango_descuento)
    discounts = (
        df.groupby("discount_band")
        .apply(resumir, include_groups=False)
        .reindex(DISCOUNT_BANDS)
        .reset_index()
    )
    discounts = redondear(
        discounts[
            [
                "discount_band",
                "lines",
                "sales",
                "profit",
                "profit_margin",
                "loss_line_rate",
                "lost_profit",
            ]
        ]
    )

    # 3. Segmentos que más utilidad pierden
    segments = df.groupby(SEGMENT_KEYS).apply(resumir, include_groups=False).reset_index()
    segments = segments[segments["lines"] >= MIN_SEGMENT_LINES]
    segments = segments.sort_values("lost_profit", ascending=False).head(TOP_SEGMENTS)
    segments = redondear(
        segments[
            SEGMENT_KEYS
            + ["lines", "sales", "profit", "profit_margin", "lost_profit"]
        ].reset_index(drop=True)
    )

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUBMISSION_DIR / "profitability_summary.csv", index=False)
    discounts.to_csv(SUBMISSION_DIR / "discount_summary.csv", index=False)
    segments.to_csv(SUBMISSION_DIR / "priority_segments.csv", index=False)

    return summary, discounts, segments


if __name__ == "__main__":
    for tabla in pregunta_01():
        print(tabla, end="\n\n")

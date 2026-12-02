"""P300 - Encuadre analítico de decisiones.

Evalúa las políticas de contacto contra sus restricciones (capacidad y
exposición a contactos intensivos), recomienda la de mayor valor neto factible
y documenta el contrato de la política. Genera en submission/:
    - decision_brief.csv
    - policy_contract.csv
"""

from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "policy_options.csv"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"


def evaluate_policies(options):
    df = options.copy()
    df["expected_conversions"] = df["contacts"] * df["expected_conversion"]
    df["gross_value"] = df["expected_conversions"] * df["net_value_per_conversion"]
    df["total_contact_cost"] = df["contacts"] * df["contact_cost"]
    df["expected_net_value"] = df["gross_value"] - df["total_contact_cost"]
    df["within_capacity"] = df["contacts"] <= df["capacity_limit"]
    df["within_exposure_limit"] = df["high_contact_share"] <= df["max_high_contact_share"]
    df["feasible"] = df["within_capacity"] & df["within_exposure_limit"]

    feasible = df[df["feasible"]]
    best_id = feasible.loc[feasible["expected_net_value"].idxmax(), "policy_id"]
    df["recommended"] = df["policy_id"] == best_id

    def rationale(row):
        if not row["within_capacity"]:
            return "Descartada: supera la capacidad de contacto."
        if not row["within_exposure_limit"]:
            return "Descartada: supera la proporción máxima de contactos intensivos."
        if row["recommended"]:
            return "Recomendada: mayor valor neto esperado entre las políticas factibles."
        return "Factible, pero con menor valor neto esperado que la recomendada."

    df["rationale"] = df.apply(rationale, axis=1)
    return df


def build_contract(recommended):
    return pd.DataFrame(
        [
            {
                "policy_id": recommended["policy_id"],
                "policy": recommended["policy"],
                "decision_owner": "Gerencia comercial (líder de campañas de retención)",
                "decision_cadence": "Semanal, al recibir el nuevo puntaje de probabilidad",
                "execution_mode": "Lista priorizada por probabilidad entregada al equipo de contacto",
                "objective": "Maximizar el valor neto esperado de las conversiones",
                "capacity_constraint": f"contacts <= {int(recommended['capacity_limit'])}",
                "exposure_safeguard": (
                    "high_contact_share <= "
                    f"{recommended['max_high_contact_share']:.2f}"
                ),
                "exception_rule": (
                    "Si la lista supera la capacidad o el límite de exposición, se recorta "
                    "por menor probabilidad; clientes con solicitud de no contacto se excluyen"
                ),
                "review_trigger": (
                    "Conversión observada < 80% de la esperada durante 2 semanas, "
                    "o cambio en capacidad o costo de contacto"
                ),
                "outcome_metric": "Valor neto realizado = conversiones * valor - costo de contacto",
                "expected_contacts": int(recommended["contacts"]),
                "expected_conversions": round(recommended["expected_conversions"], 2),
                "expected_net_value": round(recommended["expected_net_value"], 2),
            }
        ]
    )


def main():
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    options = pd.read_csv(DATA_FILE)
    brief = evaluate_policies(options)
    brief.to_csv(SUBMISSION_DIR / "decision_brief.csv", index=False)

    recommended = brief[brief["recommended"]].iloc[0]
    contract = build_contract(recommended)
    contract.to_csv(SUBMISSION_DIR / "policy_contract.csv", index=False)

    print(brief[["policy_id", "expected_net_value", "feasible", "recommended"]])


if __name__ == "__main__":
    main()

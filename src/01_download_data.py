"""Descarga y prepara UCI Default of Credit Card Clients.

Genera:
- data/credit_default_raw.csv: columnas originales entregadas por UCI + objetivo.
- data/credit_default_clean.csv: nombres normalizados y client_id consistente.

No imputa ni recodifica variables: esas decisiones se documentan y se realizan
en el pipeline de modelado cuando corresponde.
"""
from pathlib import Path
import json

import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RENAME = {
    "ID": "client_id",
    "X1": "credit_limit_ntd", "X2": "sex", "X3": "education",
    "X4": "marriage", "X5": "age",
    "X6": "pay_status_sep", "X7": "pay_status_aug",
    "X8": "pay_status_jul", "X9": "pay_status_jun",
    "X10": "pay_status_may", "X11": "pay_status_apr",
    "X12": "bill_sep_ntd", "X13": "bill_aug_ntd",
    "X14": "bill_jul_ntd", "X15": "bill_jun_ntd",
    "X16": "bill_may_ntd", "X17": "bill_apr_ntd",
    "X18": "payment_sep_ntd", "X19": "payment_aug_ntd",
    "X20": "payment_jul_ntd", "X21": "payment_jun_ntd",
    "X22": "payment_may_ntd", "X23": "payment_apr_ntd",
    "LIMIT_BAL": "credit_limit_ntd", "SEX": "sex",
    "EDUCATION": "education", "MARRIAGE": "marriage", "AGE": "age",
    "PAY_0": "pay_status_sep", "PAY_2": "pay_status_aug",
    "PAY_3": "pay_status_jul", "PAY_4": "pay_status_jun",
    "PAY_5": "pay_status_may", "PAY_6": "pay_status_apr",
    "BILL_AMT1": "bill_sep_ntd", "BILL_AMT2": "bill_aug_ntd",
    "BILL_AMT3": "bill_jul_ntd", "BILL_AMT4": "bill_jun_ntd",
    "BILL_AMT5": "bill_may_ntd", "BILL_AMT6": "bill_apr_ntd",
    "PAY_AMT1": "payment_sep_ntd", "PAY_AMT2": "payment_aug_ntd",
    "PAY_AMT3": "payment_jul_ntd", "PAY_AMT4": "payment_jun_ntd",
    "PAY_AMT5": "payment_may_ntd", "PAY_AMT6": "payment_apr_ntd",
}

TARGET_CANDIDATES = (
    "default.payment.next.month",
    "default_payment_next_month",
    "Y",
    "y",
)

EXPECTED_FEATURES = {
    "credit_limit_ntd", "sex", "education", "marriage", "age",
    "pay_status_sep", "pay_status_aug", "pay_status_jul",
    "pay_status_jun", "pay_status_may", "pay_status_apr",
    "bill_sep_ntd", "bill_aug_ntd", "bill_jul_ntd",
    "bill_jun_ntd", "bill_may_ntd", "bill_apr_ntd",
    "payment_sep_ntd", "payment_aug_ntd", "payment_jul_ntd",
    "payment_jun_ntd", "payment_may_ntd", "payment_apr_ntd",
}


def main():
    print("Descargando UCI Default of Credit Card Clients (ID=350)...")
    dataset = fetch_ucirepo(id=350)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"Se esperaba un objetivo; se recibieron {y.shape[1]}.")
        y = y.iloc[:, 0]

    if len(X) != len(y):
        raise ValueError("Features y target tienen distinto número de registros.")

    raw = X.copy()
    raw["default_next_month"] = y.to_numpy()

    clean = X.copy()
    clean.columns = [str(c).strip() for c in clean.columns]
    clean = clean.rename(columns=RENAME)
    clean.columns = [str(c).strip().lower() for c in clean.columns]

    # Si UCI no entrega un identificador, se crea uno técnico y secuencial.
    if "client_id" not in clean.columns:
        clean.insert(0, "client_id", range(1, len(clean) + 1))

    clean["default_next_month"] = pd.to_numeric(
        y.reset_index(drop=True), errors="coerce"
    ).to_numpy()

    duplicated_columns = clean.columns[clean.columns.duplicated()].tolist()
    if duplicated_columns:
        raise ValueError(
            "Hay columnas duplicadas después de normalizar nombres: "
            f"{duplicated_columns}"
        )

    missing_columns = EXPECTED_FEATURES.difference(clean.columns)
    if missing_columns:
        raise ValueError(
            "Faltan variables esperadas en el conjunto UCI: "
            f"{sorted(missing_columns)}"
        )

    if clean["default_next_month"].isna().any():
        raise ValueError("La variable objetivo contiene valores faltantes o no numéricos.")

    target_values = set(clean["default_next_month"].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"El objetivo debe ser binario 0/1; valores: {target_values}")

    clean["client_id"] = pd.to_numeric(clean["client_id"], errors="coerce")
    if clean["client_id"].isna().any():
        raise ValueError("client_id contiene valores faltantes o no numéricos.")
    if clean["client_id"].duplicated().any():
        raise ValueError("Se detectaron identificadores client_id duplicados.")

    # Mantener ID primero y objetivo al final para facilitar inspección.
    ordered = ["client_id"] + sorted(EXPECTED_FEATURES) + ["default_next_month"]
    clean = clean[ordered]

    raw_path = DATA_DIR / "credit_default_raw.csv"
    clean_path = DATA_DIR / "credit_default_clean.csv"
    manifest_path = DATA_DIR / "data_manifest.json"

    raw.to_csv(raw_path, index=False)
    clean.to_csv(clean_path, index=False)

    manifest = {
        "source": "UCI Machine Learning Repository",
        "dataset_id": 350,
        "dataset_name": "Default of Credit Card Clients",
        "n_rows": int(len(clean)),
        "n_columns_clean": int(len(clean.columns)),
        "default_rate": float(clean["default_next_month"].mean()),
        "duplicate_client_ids": int(clean["client_id"].duplicated().sum()),
        "missing_values_by_column": {
            str(k): int(v) for k, v in clean.isna().sum().items()
        },
        "raw_file": str(raw_path.relative_to(ROOT)),
        "clean_file": str(clean_path.relative_to(ROOT)),
        "note": (
            "No se imputan valores ni se recodifican categorías en esta etapa. "
            "El identificador sintético se genera solo si UCI no proporciona ID."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Registros: {len(clean):,}")
    print(f"Variables limpias (incluye ID y objetivo): {len(clean.columns)}")
    print(f"Tasa observada de incumplimiento: {clean['default_next_month'].mean():.2%}")
    print(f"CSV original: {raw_path}")
    print(f"CSV preparado: {clean_path}")
    print(f"Manifiesto: {manifest_path}")


if __name__ == "__main__":
    main()

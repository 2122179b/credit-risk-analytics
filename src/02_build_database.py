"""Construye SQLite con esquema explícito y controles de integridad."""
from pathlib import Path
from datetime import datetime
import shutil
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "credit_default_clean.csv"
OUT = ROOT / "outputs"
DB = OUT / "credit_risk.db"

TABLE_SQL = """
CREATE TABLE credit_clients (
    client_id INTEGER PRIMARY KEY,
    credit_limit_ntd REAL,
    sex INTEGER,
    education INTEGER,
    marriage INTEGER,
    age INTEGER,
    pay_status_sep INTEGER,
    pay_status_aug INTEGER,
    pay_status_jul INTEGER,
    pay_status_jun INTEGER,
    pay_status_may INTEGER,
    pay_status_apr INTEGER,
    bill_sep_ntd REAL,
    bill_aug_ntd REAL,
    bill_jul_ntd REAL,
    bill_jun_ntd REAL,
    bill_may_ntd REAL,
    bill_apr_ntd REAL,
    payment_sep_ntd REAL,
    payment_aug_ntd REAL,
    payment_jul_ntd REAL,
    payment_jun_ntd REAL,
    payment_may_ntd REAL,
    payment_apr_ntd REAL,
    default_next_month INTEGER NOT NULL
        CHECK (default_next_month IN (0, 1))
);
"""

EXPECTED_COLUMNS = [
    "client_id", "credit_limit_ntd", "sex", "education", "marriage", "age",
    "pay_status_sep", "pay_status_aug", "pay_status_jul",
    "pay_status_jun", "pay_status_may", "pay_status_apr",
    "bill_sep_ntd", "bill_aug_ntd", "bill_jul_ntd",
    "bill_jun_ntd", "bill_may_ntd", "bill_apr_ntd",
    "payment_sep_ntd", "payment_aug_ntd", "payment_jul_ntd",
    "payment_jun_ntd", "payment_may_ntd", "payment_apr_ntd",
    "default_next_month",
]


def main():
    if not CSV.exists():
        raise FileNotFoundError(
            "No existe credit_default_clean.csv. Ejecute primero "
            "python src/01_download_data.py"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)

    missing = set(EXPECTED_COLUMNS).difference(df.columns)
    extra = set(df.columns).difference(EXPECTED_COLUMNS)
    if missing or extra:
        raise ValueError(
            f"Columnas incompatibles. Faltantes: {sorted(missing)}; "
            f"adicionales: {sorted(extra)}"
        )

    df = df[EXPECTED_COLUMNS].copy()
    if df["client_id"].isna().any() or df["client_id"].duplicated().any():
        raise ValueError("client_id debe estar completo y ser único.")
    if df["default_next_month"].isna().any():
        raise ValueError("La variable objetivo contiene valores faltantes.")
    if not set(df["default_next_month"].unique()).issubset({0, 1}):
        raise ValueError("default_next_month debe contener únicamente 0 y 1.")

    integer_columns = [
        "client_id", "sex", "education", "marriage", "age",
        "pay_status_sep", "pay_status_aug", "pay_status_jul",
        "pay_status_jun", "pay_status_may", "pay_status_apr",
        "default_next_month",
    ]
    for col in integer_columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"La columna {col} contiene valores no numéricos.")
        if not (numeric.dropna() % 1 == 0).all():
            raise ValueError(f"La columna {col} debe contener enteros.")
        df[col] = numeric.astype("int64")

    # Crear respaldo antes de reemplazar una base existente.
    if DB.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = OUT / f"credit_risk_backup_{stamp}.db"
        shutil.copy2(DB, backup)
        print(f"Respaldo de base anterior: {backup}")

    with sqlite3.connect(DB) as con:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("DROP TABLE IF EXISTS credit_clients")
        con.execute(TABLE_SQL)
        df.to_sql("credit_clients", con, if_exists="append", index=False)
        con.execute(
            "CREATE INDEX idx_default ON credit_clients(default_next_month)"
        )
        con.execute(
            "CREATE INDEX idx_client ON credit_clients(client_id)"
        )

        n = con.execute("SELECT COUNT(*) FROM credit_clients").fetchone()[0]
        rate = con.execute(
            "SELECT AVG(default_next_month) FROM credit_clients"
        ).fetchone()[0]
        unique_ids = con.execute(
            "SELECT COUNT(DISTINCT client_id) FROM credit_clients"
        ).fetchone()[0]
        invalid_targets = con.execute(
            "SELECT COUNT(*) FROM credit_clients "
            "WHERE default_next_month NOT IN (0, 1)"
        ).fetchone()[0]
        schema = con.execute("PRAGMA table_info(credit_clients)").fetchall()

        if n != len(df) or unique_ids != n or invalid_targets != 0:
            raise RuntimeError("Falló un control de integridad de SQLite.")

    print(f"Base creada: {DB}")
    print(f"Filas cargadas: {n:,}")
    print(f"Identificadores únicos: {unique_ids:,}")
    print(f"Tasa observada de incumplimiento: {rate:.2%}")
    print(f"Columnas en tabla: {len(schema)}")


if __name__ == "__main__":
    main()

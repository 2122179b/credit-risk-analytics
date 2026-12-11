-- La tabla se crea desde pandas.DataFrame.to_sql en 02_build_database.py.
-- Este archivo documenta el esquema lógico esperado.
CREATE TABLE IF NOT EXISTS credit_clients (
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
    default_next_month INTEGER CHECK (default_next_month IN (0,1))
);

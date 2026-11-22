from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, create_engine, event, text

from etl.config import DB_PATH, TABLE_COLUMNS, TRAINING_FEATURES

_SERVICE_COLS = set(TABLE_COLUMNS["services"])

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        gender TEXT NOT NULL,
        age INTEGER NOT NULL,
        under_30 TEXT NOT NULL,
        senior_citizen TEXT NOT NULL,
        married TEXT NOT NULL,
        dependents TEXT NOT NULL,
        number_of_dependents INTEGER NOT NULL,
        country TEXT,
        state TEXT,
        city TEXT,
        zip_code INTEGER,
        latitude REAL,
        longitude REAL,
        population INTEGER,
        quarter TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS services (
        customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
        referred_a_friend TEXT NOT NULL,
        number_of_referrals INTEGER NOT NULL,
        tenure_in_months INTEGER NOT NULL CHECK (tenure_in_months >= 0),
        offer TEXT NOT NULL,
        phone_service TEXT NOT NULL,
        avg_monthly_long_distance_charges REAL NOT NULL,
        multiple_lines TEXT NOT NULL,
        internet_service TEXT NOT NULL,
        internet_type TEXT NOT NULL,
        avg_monthly_gb_download INTEGER NOT NULL,
        online_security TEXT NOT NULL,
        online_backup TEXT NOT NULL,
        device_protection_plan TEXT NOT NULL,
        premium_tech_support TEXT NOT NULL,
        streaming_tv TEXT NOT NULL,
        streaming_movies TEXT NOT NULL,
        streaming_music TEXT NOT NULL,
        unlimited_data TEXT NOT NULL,
        contract TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS billing (
        customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
        paperless_billing TEXT NOT NULL,
        payment_method TEXT NOT NULL,
        monthly_charge REAL NOT NULL CHECK (monthly_charge >= 0),
        total_charges REAL NOT NULL CHECK (total_charges >= 0),
        total_refunds REAL NOT NULL,
        total_extra_data_charges INTEGER NOT NULL,
        total_long_distance_charges REAL NOT NULL,
        total_revenue REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS churn_labels (
        customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
        churn_label INTEGER NOT NULL CHECK (churn_label IN (0, 1)),
        customer_status TEXT,
        churn_score INTEGER,
        cltv INTEGER,
        satisfaction_score INTEGER,
        churn_category TEXT,
        churn_reason TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id TEXT,
        input_json TEXT NOT NULL,
        churn_probability REAL NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
        risk_label TEXT NOT NULL,
        top_factors TEXT,
        model_version TEXT NOT NULL,
        created_at TEXT NOT NULL,
        created_by TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('admin', 'petugas'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS etl_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        source_file TEXT,
        source_sha256 TEXT,
        rows_in INTEGER,
        rows_loaded INTEGER,
        rows_rejected INTEGER,
        status TEXT NOT NULL,
        message TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS etl_rejects (
        run_id INTEGER NOT NULL REFERENCES etl_runs(run_id),
        row_number INTEGER NOT NULL,
        customer_id TEXT,
        reason TEXT NOT NULL
    )
    """,
]

DATA_TABLES_CHILD_FIRST = ["churn_labels", "billing", "services", "customers"]


def get_engine(db_path: Path = DB_PATH) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys = ON")

    return engine


def create_schema(engine: Engine) -> None:
    feature_sql = ",\n        ".join(
        f"{'s' if f in _SERVICE_COLS else 'b'}.{f}" for f in TRAINING_FEATURES
    )
    view_sql = f"""
    CREATE VIEW v_training AS
    SELECT
        c.customer_id,
        {feature_sql},
        l.churn_label
    FROM customers c
    JOIN services s ON s.customer_id = c.customer_id
    JOIN billing b ON b.customer_id = c.customer_id
    JOIN churn_labels l ON l.customer_id = c.customer_id
    """
    with engine.begin() as conn:
        for statement in SCHEMA:
            conn.execute(text(statement))
        conn.execute(text("DROP VIEW IF EXISTS v_training"))
        conn.execute(text(view_sql))


def load_tables(engine: Engine, tables: dict[str, pd.DataFrame]) -> None:
    """Full refresh of the customer tables in one transaction. Predictions, users and logs are kept."""
    with engine.begin() as conn:
        for table in DATA_TABLES_CHILD_FIRST:
            conn.execute(text(f"DELETE FROM {table}"))
        for table in reversed(DATA_TABLES_CHILD_FIRST):
            tables[table].to_sql(table, conn, if_exists="append", index=False, chunksize=1000)

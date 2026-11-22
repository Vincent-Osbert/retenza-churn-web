import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

# Server Streamlit Cloud memakai UTC. Waktu prediksi disimpan dalam WIB (UTC+7, tanpa musim panas).
WIB = timezone(timedelta(hours=7))

import pandas as pd

from config import DB_PATH, FIELDS, admin_credentials

# Skema tabel predictions mengikuti kontrak data di etl/load.py (README backend).
# Input form disimpan utuh di input_json, lalu dipecah lagi jadi kolom saat dibaca.
CREATE_TABLE_SQL = """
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
"""

# Sama dengan etl/load.py. Password disimpan sebagai hash PBKDF2, bukan teks asli.
CREATE_USERS_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'petugas'))
)
"""

HISTORY_COLUMNS = [
    "id",
    "prediction_time",
    "churn_probability",
    "risk_label",
    "top_factors",
    "model_version",
    "created_by",
    *FIELDS,
]


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Buat tabel kalau belum ada. TIDAK menghapus data lama."""
    with get_connection() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(CREATE_USERS_SQL)
        admin_user, admin_pass, from_secrets = admin_credentials()
        existing = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?", (admin_user,)
        ).fetchone()
        has_admin = conn.execute("SELECT 1 FROM users WHERE role = 'admin' LIMIT 1").fetchone()
        if not has_admin and not existing:
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
                (admin_user, hash_password(admin_pass)),
            )
        elif from_secrets:
            # Secrets menang atas akun bawaan di database (database ikut ter-upload ke GitHub).
            if existing is None:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
                    (admin_user, hash_password(admin_pass)),
                )
            elif not _check_password(admin_pass, existing[0]):
                conn.execute(
                    "UPDATE users SET password_hash = ?, role = 'admin' WHERE username = ?",
                    (hash_password(admin_pass), admin_user),
                )
        conn.commit()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${digest.hex()}"


def _check_password(password: str, stored: str) -> bool:
    try:
        _, rounds, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds))
    return hmac.compare_digest(digest.hex(), digest_hex)


def authenticate(username: str, password: str) -> dict | None:
    """Kembalikan {username, role} bila cocok, None bila salah. Web ini hanya untuk admin."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ? AND role = 'admin'",
            (username.strip(),),
        ).fetchone()
    if row and _check_password(password, row[1]):
        return {"username": row[0], "role": row[2]}
    return None


def fetch_users() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql(
            "SELECT user_id AS ID, username AS [Nama pengguna] FROM users WHERE role = 'admin' ORDER BY user_id", conn
        )


def add_user(username: str, password: str) -> None:
    """Tambah akun admin. Gagal dengan sqlite3.IntegrityError bila username sudah dipakai."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
            (username.strip(), hash_password(password)),
        )
        conn.commit()


def delete_prediction(prediction_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (int(prediction_id),))
        conn.commit()


def count_customers() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0])


def fetch_customers() -> pd.DataFrame:
    """Pelanggan hasil ETL (view v_training), termasuk label churn yang sudah diketahui."""
    with get_connection() as conn:
        return pd.read_sql("SELECT * FROM v_training ORDER BY customer_id", conn)


def fetch_last_etl_run() -> pd.Series | None:
    with get_connection() as conn:
        runs = pd.read_sql("SELECT * FROM etl_runs ORDER BY run_id DESC LIMIT 1", conn)
    return None if runs.empty else runs.iloc[0]


def insert_prediction(
    record: dict,
    probability: float,
    risk_label: str,
    top_factors,
    model_version: str,
    customer_id: str | None = None,
    created_by: str | None = None,
) -> int:
    sql = """
    INSERT INTO predictions
        (customer_id, input_json, churn_probability, risk_label, top_factors, model_version, created_at, created_by)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    values = (
        customer_id,
        json.dumps(record, default=str),
        float(probability),
        risk_label,
        json.dumps(top_factors, default=str),
        model_version,
        datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S"),
        created_by,
    )
    with get_connection() as conn:
        cur = conn.execute(sql, values)
        conn.commit()
        return cur.lastrowid


def fetch_history(limit: int | None = None) -> pd.DataFrame:
    sql = """
    SELECT prediction_id AS id, created_at AS prediction_time, churn_probability, risk_label,
           top_factors, model_version, COALESCE(created_by, '-') AS created_by, input_json
    FROM predictions ORDER BY prediction_id DESC
    """
    if limit is not None:
        sql += f" LIMIT {int(limit)}"

    with get_connection() as conn:
        raw = pd.read_sql(sql, conn)

    if raw.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    inputs = pd.DataFrame([json.loads(s) for s in raw.pop("input_json")]).reindex(columns=FIELDS)
    return pd.concat([raw, inputs], axis=1)[HISTORY_COLUMNS]


def fetch_summary() -> pd.DataFrame:
    sql = """
    SELECT
        COUNT(*)                    AS total_predictions,
        AVG(churn_probability)      AS avg_probability,
        SUM(CASE WHEN risk_label = 'tinggi' THEN 1 ELSE 0 END) AS high_risk,
        SUM(CASE WHEN risk_label = 'sedang' THEN 1 ELSE 0 END) AS medium_risk,
        SUM(CASE WHEN risk_label = 'rendah' THEN 1 ELSE 0 END) AS low_risk
    FROM predictions
    """
    with get_connection() as conn:
        return pd.read_sql(sql, conn)


def clear_history():
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()

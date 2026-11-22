from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from etl.config import DB_PATH, TRAINING_FEATURES

TARGET = "churn_label"
ID_COLUMN = "customer_id"
FEATURES = list(TRAINING_FEATURES)
# Kolom yang nilainya ditentukan kolom lain: referred_a_friend = number_of_referrals > 0,
# internet_service = internet_type != "No Internet". Tetap dipakai model (membuang
# referred_a_friend menurunkan PR AUC CV Logistic Regression, lihat reports/ablation_redundant_features.csv), tetapi
# saat menjelaskan faktor, satu grup diubah bersamaan agar tidak muncul kombinasi mustahil.
FACTOR_GROUPS = {
    "number_of_referrals": ["number_of_referrals", "referred_a_friend"],
    "internet_type": ["internet_type", "internet_service"],
}
VIEW_COLUMNS = [ID_COLUMN, *TRAINING_FEATURES, TARGET]
_GROUPED = {c for cols in FACTOR_GROUPS.values() for c in cols}
FEATURE_GROUPS = {**FACTOR_GROUPS, **{c: [c] for c in FEATURES if c not in _GROUPED}}


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Isi kolom turunan dari kolom induknya, supaya form web cukup meminta kolom induk."""
    frame = frame.copy()
    if "number_of_referrals" in frame and "referred_a_friend" not in frame:
        frame["referred_a_friend"] = (pd.to_numeric(frame["number_of_referrals"]) > 0).map({True: "Yes", False: "No"})
    if "internet_type" in frame and "internet_service" not in frame:
        frame["internet_service"] = (frame["internet_type"] != "No Internet").map({True: "Yes", False: "No"})
    return frame


def load_training_frame(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Baca data latih dari view v_training, bukan dari CSV mentah."""
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} belum ada. Jalankan dulu: py -m etl.run_etl")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        frame = pd.read_sql("SELECT * FROM v_training ORDER BY customer_id", engine)
    finally:
        engine.dispose()
    if list(frame.columns) != VIEW_COLUMNS:
        raise ValueError(f"Kolom v_training tidak sesuai kontrak data: {list(frame.columns)}")
    return frame


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    return frame[FEATURES].copy(), frame[TARGET].astype("int8"), frame[ID_COLUMN].copy()

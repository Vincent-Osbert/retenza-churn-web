import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import Engine, text

from etl.config import ROOT
from ml.data import FACTOR_GROUPS, add_derived

WEB_MODEL_PATH = ROOT / "models" / "churn_model_web.joblib"

MODEL_PATH = ROOT / "models" / "churn_model.joblib"


@lru_cache(maxsize=4)
def load_model(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan dulu: py -m ml.train")
    return joblib.load(path)


def _to_frame(records, features: list[str]) -> pd.DataFrame:
    if isinstance(records, dict):
        records = [records]
    frame = add_derived(pd.DataFrame(records))
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise ValueError(f"Kolom input kurang: {missing}")
    return frame[features].copy()


def _top_factors(pipeline, row: pd.DataFrame, base_proba: float, reference: dict, k: int) -> list[dict]:
    """Faktor = fitur yang paling menurunkan peluang churn bila diganti nilai pelanggan tipikal."""
    grouped = {c for cols in FACTOR_GROUPS.values() for c in cols}
    groups = {k: v for k, v in FACTOR_GROUPS.items() if all(m in reference for m in v)}
    units = {**groups, **{c: [c] for c in reference if c not in grouped}}
    variants, changed = [], []
    for col, members in units.items():
        if all(row.iloc[0][m] == reference[m] for m in members):
            continue
        variant = row.copy()
        for m in members:
            variant[m] = reference[m]
        variants.append(variant)
        changed.append(col)
    if not variants:
        return []
    probas = pipeline.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
    effects = sorted(zip(changed, base_proba - probas), key=lambda x: x[1], reverse=True)
    return [
        {"feature": col, "value": _plain(row.iloc[0][col]), "typical": reference[col], "effect": round(float(effect), 4)}
        for col, effect in effects[:k]
        if effect > 0
    ]


def risk_label(probability: float, threshold: float, high: float) -> str:
    """tinggi: hubungi lebih dulu; sedang: masuk daftar kontak; rendah: cukup dipantau."""
    if probability >= high:
        return "tinggi"
    if probability >= threshold:
        return "sedang"
    return "rendah"


def _plain(value):
    return value.item() if hasattr(value, "item") else value


def predict(records, k_factors: int = 3, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    """Terima dict, list of dict, atau DataFrame. Kembalikan peluang churn, label risiko, dan faktor teratas."""
    bundle = load_model(model_path)
    pipeline, meta = bundle["pipeline"], bundle["metadata"]
    X = _to_frame(records, meta["features"])
    proba = pipeline.predict_proba(X)[:, 1]
    labels = [risk_label(p, meta["risk_threshold"], meta["high_risk_probability"]) for p in proba]
    factors = [
        _top_factors(pipeline, X.iloc[[i]], proba[i], meta["reference_values"], k_factors) for i in range(len(X))
    ]
    out = pd.DataFrame({"churn_probability": proba, "risk_label": labels, "top_factors": factors})
    out["model_version"] = meta["model_version"]
    if isinstance(records, pd.DataFrame) and "customer_id" in records.columns:
        out.insert(0, "customer_id", records["customer_id"].to_numpy())
    return out


def save_predictions(engine: Engine, inputs, results: pd.DataFrame, created_by: str | None = None) -> int:
    """Tulis hasil predict() ke tabel predictions. Dipakai halaman web nanti."""
    if isinstance(inputs, dict):
        inputs = [inputs]
    input_rows = inputs.to_dict("records") if isinstance(inputs, pd.DataFrame) else list(inputs)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        {
            "customer_id": inp.get("customer_id"),
            "input_json": json.dumps(inp, default=str),
            "churn_probability": float(res.churn_probability),
            "risk_label": res.risk_label,
            "top_factors": json.dumps(res.top_factors, default=str),
            "model_version": res.model_version,
            "created_at": now,
            "created_by": created_by,
        }
        for inp, res in zip(input_rows, results.itertuples(index=False))
    ]
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO predictions (customer_id, input_json, churn_probability, risk_label, top_factors, "
                "model_version, created_at, created_by) VALUES (:customer_id, :input_json, :churn_probability, "
                ":risk_label, :top_factors, :model_version, :created_at, :created_by)"
            ),
            rows,
        )
    return len(rows)

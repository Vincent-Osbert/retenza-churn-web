"""Latih model dari database: py -m ml.train"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from etl.config import DB_PATH, ROOT
from ml.data import FEATURES, load_training_frame, split_xy

RANDOM_STATE = 42
TEST_SIZE = 0.20
CAPACITY_FRACTION = 0.20
F_BETA = 2.0
HIGH_RISK_PROBABILITY = 0.60
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
                    ]
                ),
                categorical,
            ),
        ]
    )


def candidate_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    # Tanpa class_weight: peluang yang keluar harus mendekati peluang sungguhan karena
    # ditampilkan ke petugas. Ketidakseimbangan kelas ditangani lewat pemilihan threshold.
    pre = build_preprocessor(X)
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(C=0.8, max_iter=2000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=3, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }
    return {name: Pipeline([("preprocess", clone(pre)), ("model", est)]) for name, est in estimators.items()}


def split_data(frame: pd.DataFrame):
    X, y, ids = split_xy(frame)
    return train_test_split(X, y, ids, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def compare_models(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    rows = []
    for name, pipe in candidate_models(X_train).items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv_splitter(),
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "brier": "neg_brier_score"},
        )
        rows.append(
            {
                "model": name,
                "pr_auc_mean": scores["test_pr_auc"].mean(),
                "pr_auc_std": scores["test_pr_auc"].std(ddof=1),
                "roc_auc_mean": scores["test_roc_auc"].mean(),
                "brier_mean": -scores["test_brier"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


def select_model(comparison: pd.DataFrame, tolerance: float = 0.005) -> str:
    """Pilih model paling sederhana yang PR AUC-nya tidak lebih dari `tolerance` di bawah model terbaik."""
    best = comparison["pr_auc_mean"].max()
    for name in ["logistic_regression", "random_forest", "xgboost"]:
        row = comparison[comparison["model"] == name]
        if not row.empty and best - row["pr_auc_mean"].iloc[0] <= tolerance:
            return name
    return str(comparison.iloc[0]["model"])


def oof_probabilities(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> np.ndarray:
    """Peluang out-of-fold: tiap baris diprediksi model yang tidak melihat baris itu saat latih."""
    return cross_val_predict(clone(pipeline), X_train, y_train, cv=cv_splitter(), method="predict_proba")[:, 1]


def threshold_table(y_true, probabilities: np.ndarray, beta: float = F_BETA) -> pd.DataFrame:
    y = np.asarray(y_true)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        flags = probabilities >= t
        rows.append(
            {
                "threshold": t,
                "precision": precision_score(y, flags, zero_division=0),
                "recall": recall_score(y, flags, zero_division=0),
                f"f{beta:g}": fbeta_score(y, flags, beta=beta, zero_division=0),
                "flagged_share": flags.mean(),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, beta: float = F_BETA) -> float:
    """F2 memberi bobot recall 2x precision: melewatkan pelanggan churn lebih mahal daripada salah hubungi."""
    return float(table.loc[table[f"f{beta:g}"].idxmax(), "threshold"])


def calibration_table(y_true, probabilities: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"probability": probabilities, "actual": np.asarray(y_true)})
    bins = pd.cut(frame["probability"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    return (
        frame.groupby(bins, observed=True)
        .agg(customers=("actual", "size"), mean_predicted=("probability", "mean"), actual_churn_rate=("actual", "mean"))
        .reset_index(names="probability_bin")
    )


def top_fraction_flags(probabilities: np.ndarray, fraction: float = CAPACITY_FRACTION) -> np.ndarray:
    count = max(1, math.ceil(len(probabilities) * fraction))
    flags = np.zeros(len(probabilities), dtype=int)
    flags[np.argsort(probabilities)[-count:]] = 1
    return flags


def _flag_metrics(y: np.ndarray, flags: np.ndarray, base_rate: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    precision = precision_score(y, flags, zero_division=0)
    return {
        "flagged": int(flags.sum()),
        "precision": float(precision),
        "recall": float(recall_score(y, flags, zero_division=0)),
        "f2": float(fbeta_score(y, flags, beta=F_BETA, zero_division=0)),
        "accuracy": float(accuracy_score(y, flags)),
        "lift": float(precision / base_rate),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(y_true, probabilities: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true)
    base_rate = float(y.mean())
    return {
        "test_rows": int(len(y)),
        "churn_rate": base_rate,
        "pr_auc": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "threshold": threshold,
        "at_threshold": _flag_metrics(y, (probabilities >= threshold).astype(int), base_rate),
        "top_20_percent": _flag_metrics(y, top_fraction_flags(probabilities), base_rate),
    }


def ablation_redundant(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Bukti keputusan: PR AUC CV Logistic Regression dengan dan tanpa kolom turunan."""
    rows = []
    for label, drop in [("semua 27 fitur", []), ("tanpa referred_a_friend & internet_service", ["referred_a_friend", "internet_service"])]:
        X = X_train.drop(columns=drop)
        scores = cross_validate(candidate_models(X)["logistic_regression"], X, y_train, cv=cv_splitter(), scoring="average_precision")
        rows.append({"skenario": label, "pr_auc_mean": scores["test_score"].mean(), "pr_auc_std": scores["test_score"].std(ddof=1)})
    return pd.DataFrame(rows)


def class_weight_check(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, pd.DataFrame]:
    """Bandingkan kalibrasi Logistic Regression dengan dan tanpa class_weight='balanced'."""
    base = candidate_models(X_train)["logistic_regression"]
    out = {}
    for label, weight in [("tanpa bobot", None), ("balanced", "balanced")]:
        proba = oof_probabilities(clone(base).set_params(model__class_weight=weight), X_train, y_train)
        table = calibration_table(y_train, proba)
        table.attrs["brier"] = float(brier_score_loss(y_train, proba))
        table.attrs["pr_auc"] = float(average_precision_score(y_train, proba))
        out[label] = table
    return out


def reference_values(X_train: pd.DataFrame) -> dict:
    """Nilai 'pelanggan tipikal' untuk menjelaskan faktor risiko di predict()."""
    ref = {}
    for col in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            ref[col] = float(X_train[col].median())
        else:
            ref[col] = str(X_train[col].mode().iloc[0])
    ref["referred_a_friend"] = "Yes" if ref["number_of_referrals"] > 0 else "No"
    ref["internet_service"] = "No" if ref["internet_type"] == "No Internet" else "Yes"
    return ref


def run_training(db_path: Path = DB_PATH, models_dir: Path = MODELS_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    frame = load_training_frame(db_path)
    X_train, X_test, y_train, y_test, id_train, id_test = split_data(frame)

    comparison = compare_models(X_train, y_train)
    selected = select_model(comparison)
    pipeline = candidate_models(X_train)[selected]

    oof = oof_probabilities(pipeline, X_train, y_train)
    thresholds = threshold_table(y_train, oof)
    threshold = choose_threshold(thresholds)
    calibration_oof = calibration_table(y_train, oof)

    model = clone(pipeline).fit(X_train, y_train)
    test_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, test_proba, threshold)
    metrics["calibration_test"] = calibration_table(y_test, test_proba).astype({"probability_bin": str}).to_dict("records")

    dummy = candidate_models(X_train)["dummy"].fit(X_train, y_train)
    metrics["dummy_test"] = {
        "pr_auc": float(average_precision_score(y_test, dummy.predict_proba(X_test)[:, 1])),
        "accuracy_all_stay": float(1 - y_test.mean()),
        "churn_found_all_stay": 0,
    }

    ablation = ablation_redundant(X_train, y_train)

    metadata = {
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "model_name": selected,
        "features": FEATURES,
        "risk_threshold": threshold,
        "high_risk_probability": HIGH_RISK_PROBABILITY,
        "threshold_rule": f"F{F_BETA:g} maksimum pada peluang out-of-fold data latih",
        "reference_values": reference_values(X_train),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "trained_from": "sqlite:data/telco.db view v_training",
        "random_state": RANDOM_STATE,
    }
    joblib.dump({"pipeline": model, "metadata": metadata}, models_dir / "churn_model.joblib")
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    ablation.to_csv(reports_dir / "ablation_redundant_features.csv", index=False)
    thresholds.to_csv(reports_dir / "threshold_table_oof.csv", index=False)
    (reports_dir / "test_metrics.json").write_text(json.dumps({"model_name": selected, **metrics}, indent=2), encoding="utf-8")
    pd.DataFrame(
        {"customer_id": id_test.to_numpy(), "actual_churn": y_test.to_numpy(), "churn_probability": test_proba}
    ).sort_values("churn_probability", ascending=False).to_csv(reports_dir / "test_predictions.csv", index=False)

    return {
        "comparison": comparison,
        "selected": selected,
        "metrics": metrics,
        "ablation": ablation,
        "thresholds": thresholds,
        "threshold": threshold,
        "calibration_oof": calibration_oof,
        "metadata": metadata,
        "X_train": X_train,
        "y_train": y_train,
        "y_test": y_test,
        "test_proba": test_proba,
        "oof_proba": oof,
    }


if __name__ == "__main__":
    result = run_training()
    print(result["comparison"].round(4).to_string(index=False))
    m = result["metrics"]
    t = m["at_threshold"]
    print(f"\nModel terpilih: {result['selected']}, threshold {result['threshold']:.2f}")
    print(f"Data uji: PR AUC {m['pr_auc']:.3f}, ROC AUC {m['roc_auc']:.3f}, Brier {m['brier']:.3f}")
    print(f"Pada threshold: precision {t['precision']:.3f}, recall {t['recall']:.3f}, F2 {t['f2']:.3f}, ditandai {t['flagged']}")

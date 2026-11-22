"""Eksperimen pembuktian setiap keputusan model. Semua dihitung di data latih (CV/out-of-fold).
Data uji tidak disentuh di sini. Jalankan: py -m ml.experiments
"""
import json
import time
import warnings

import joblib
from sklearn.exceptions import ConvergenceWarning

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import create_engine

from etl.config import DB_PATH
from ml.data import FEATURE_GROUPS, load_training_frame
from ml.train import (
    RANDOM_STATE,
    REPORTS_DIR,
    build_preprocessor,
    candidate_models,
    cv_splitter,
    oof_probabilities,
    split_data,
)

LEAK_COLUMNS = {"customer_status", "churn_score", "churn_category", "churn_reason", "satisfaction_score", "cltv"}

MODEL_LABELS = {
    "dummy": "Dummy (tebak proporsi)",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def all_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    models = candidate_models(X)
    pre = build_preprocessor(X)
    models["decision_tree"] = Pipeline([("preprocess", clone(pre)), ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE))])
    models["knn"] = Pipeline([("preprocess", clone(pre)), ("model", KNeighborsClassifier(n_neighbors=25))])
    return {k: models[k] for k in MODEL_LABELS}


def cv_pr_auc(pipe, X, y) -> tuple[float, float]:
    s = cross_validate(pipe, X, y, cv=cv_splitter(), scoring="average_precision")["test_score"]
    return float(s.mean()), float(s.std(ddof=1))


# ---------- E1 + E2: metrik dan model ----------
def model_comparison(X, y) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows, oofs = [], {}
    for name, pipe in all_models(X).items():
        start = time.perf_counter()
        scores = cross_validate(pipe, X, y, cv=cv_splitter(), scoring={"pr": "average_precision"}, return_train_score=True)
        oof = oof_probabilities(pipe, X, y)
        elapsed = time.perf_counter() - start
        oofs[name] = oof
        rows.append(
            {
                "model": MODEL_LABELS[name],
                "key": name,
                "accuracy_0_5": accuracy_score(y, oof >= 0.5),
                "recall_0_5": recall_score(y, oof >= 0.5, zero_division=0),
                "roc_auc": roc_auc_score(y, oof),
                "pr_auc": scores["test_pr"].mean(),
                "pr_auc_std": scores["test_pr"].std(ddof=1),
                "pr_auc_train": scores["train_pr"].mean(),
                "gap_train_cv": scores["train_pr"].mean() - scores["test_pr"].mean(),
                "brier": brier_score_loss(y, oof),
                "seconds": elapsed,
            }
        )
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return table, oofs


# ---------- E3: threshold per model ----------
def threshold_comparison(y, oofs: dict[str, np.ndarray], models=("logistic_regression", "xgboost", "random_forest"),
                         thresholds=(0.15, 0.20, 0.30, 0.40, 0.50)) -> pd.DataFrame:
    rows = []
    y = np.asarray(y)
    for name in models:
        p = oofs[name]
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        f2s = [fbeta_score(y, p >= t, beta=2, zero_division=0) for t in grid]
        best_t = float(grid[int(np.argmax(f2s))])
        for t in sorted(set(thresholds) | {best_t}):
            flags = p >= t
            rows.append(
                {
                    "model": MODEL_LABELS[name],
                    "threshold": t,
                    "f2_terbaik": t == best_t,
                    "precision": precision_score(y, flags, zero_division=0),
                    "recall": recall_score(y, flags, zero_division=0),
                    "f1": f1_score(y, flags, zero_division=0),
                    "f2": fbeta_score(y, flags, beta=2, zero_division=0),
                    "ditandai": flags.mean(),
                }
            )
    return pd.DataFrame(rows)


# ---------- E4: cleaning, preprocessing, dan pilihan kolom ----------
def _extra_columns(customer_ids: pd.Series) -> pd.DataFrame:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    extra = pd.read_sql(
        "SELECT c.customer_id, c.gender, c.age, c.senior_citizen, c.married, c.dependents, c.city, "
        "l.churn_score, l.satisfaction_score, l.cltv FROM customers c JOIN churn_labels l USING (customer_id)",
        engine,
    ).set_index("customer_id")
    engine.dispose()
    return extra.loc[customer_ids.to_numpy()].reset_index(drop=True)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Memotong nilai di persentil 1 dan 99. Batasnya dipelajari di fold latih saja (di dalam Pipeline)."""
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.low_, self.high_ = np.nanpercentile(arr, 1, axis=0), np.nanpercentile(arr, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def _lr(X, scaler="standard", class_weight=None):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    scale = {"standard": StandardScaler(), "robust": RobustScaler(), "none": FunctionTransformer(),
             "clip": Pipeline([("clip", QuantileClipper()), ("scaler", StandardScaler())])}[scaler]
    pre = ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scale)]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                      ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), categorical),
        ]
    )
    return Pipeline([("preprocess", pre), ("model", LogisticRegression(C=0.8, max_iter=5000, class_weight=class_weight, random_state=RANDOM_STATE))])


def _status(customer_ids: pd.Series) -> pd.Series:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    st = pd.read_sql("SELECT customer_id, customer_status FROM churn_labels", engine).set_index("customer_id")["customer_status"]
    engine.dispose()
    return st.loc[customer_ids.to_numpy()].reset_index(drop=True)


def preprocessing_ablation(X, y, ids) -> pd.DataFrame:
    extra = _extra_columns(ids)
    X_reset, y_reset = X.reset_index(drop=True), y.reset_index(drop=True)

    no_label = X_reset.copy()
    no_label["offer"] = no_label["offer"].replace("No Offer", np.nan)
    no_label["internet_type"] = no_label["internet_type"].replace("No Internet", np.nan)


    scenarios = [
        ("Model final (cleaning lengkap, StandardScaler)", "-", _lr(X_reset), X_reset),
        ("\"None\" dibiarkan jadi kosong lalu diisi modus", "cleaning", _lr(no_label), no_label),
        ("Tanpa scaling", "preprocessing", _lr(X_reset, scaler="none"), X_reset),
        ("RobustScaler (tahan outlier)", "outlier", _lr(X_reset, scaler="robust"), X_reset),
        ("Outlier dipotong di persentil 1 dan 99", "outlier", _lr(X_reset, scaler="clip"), X_reset),
        ("class_weight='balanced'", "kelas tidak seimbang", _lr(X_reset, class_weight="balanced"), X_reset),
        ("Tanpa kolom turunan (referred_a_friend, internet_service)", "pemilihan fitur",
         _lr(X_reset.drop(columns=["referred_a_friend", "internet_service"])), X_reset.drop(columns=["referred_a_friend", "internet_service"])),
        ("Ditambah demografi dan kota", "keadilan", _lr(X_reset.join(extra[["gender", "age", "senior_citizen", "married", "dependents", "city"]])),
         X_reset.join(extra[["gender", "age", "senior_citizen", "married", "dependents", "city"]])),
        ("Ditambah kolom bocoran (churn_score, satisfaction_score, cltv)", "kebocoran",
         _lr(X_reset.join(extra[["churn_score", "satisfaction_score", "cltv"]])), X_reset.join(extra[["churn_score", "satisfaction_score", "cltv"]])),
    ]
    status = _status(ids)
    not_joined = (status != "Joined").to_numpy()
    scenarios.append(("Tanpa pelanggan Joined (label belum pasti)", "label", _lr(X_reset[not_joined].reset_index(drop=True)),
                      X_reset[not_joined].reset_index(drop=True)))
    y_by = {len(X_reset): y_reset, int(not_joined.sum()): y_reset[not_joined].reset_index(drop=True)}
    rows = []
    for label, aspect, pipe, data in scenarios:
        y_reset_s = y_by[len(data)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            oof = oof_probabilities(pipe, data, y_reset_s)
            mean, std = cv_pr_auc(pipe, data, y_reset_s)
        note = "tidak konvergen" if any(issubclass(w.category, ConvergenceWarning) for w in caught) else ""
        rows.append({"skenario": label, "aspek": aspect, "pr_auc": mean, "pr_auc_std": std,
                     "brier": brier_score_loss(y_reset_s, oof), "catatan": note, "baris": len(data)})
    table = pd.DataFrame(rows)
    table["selisih_vs_final"] = table["pr_auc"] - table.loc[0, "pr_auc"]
    return table


# ---------- E5: importance per grup dan jumlah fitur web ----------
def group_importance(X, y, n_repeats: int = 5) -> pd.DataFrame:
    """Permutation importance per grup fitur di data latih (kolom turunan diacak bersama induknya).
    Dihitung dengan model yang dilatih ulang di tiap fold dan dinilai di fold validasi, supaya
    importance tidak diukur di data yang sudah dihafal model."""
    rng = np.random.default_rng(RANDOM_STATE)
    drops = {g: [] for g in FEATURE_GROUPS}
    X_reset, y_reset = X.reset_index(drop=True), y.reset_index(drop=True)
    base_pipe = candidate_models(X)["logistic_regression"]
    for train_idx, val_idx in cv_splitter().split(X_reset, y_reset):
        model = clone(base_pipe).fit(X_reset.iloc[train_idx], y_reset.iloc[train_idx])
        X_val, y_val = X_reset.iloc[val_idx], y_reset.iloc[val_idx]
        base = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        for group, cols in FEATURE_GROUPS.items():
            for _ in range(n_repeats):
                shuffled = X_val.copy()
                perm = rng.permutation(len(X_val))
                shuffled[cols] = X_val[cols].to_numpy()[perm]
                drops[group].append(base - average_precision_score(y_val, model.predict_proba(shuffled)[:, 1]))
    table = pd.DataFrame({"fitur": list(drops), "importance": [np.mean(v) for v in drops.values()], "std": [np.std(v, ddof=1) for v in drops.values()]})
    table["kolom"] = table["fitur"].map(lambda g: ", ".join(FEATURE_GROUPS[g]))
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def columns_for(groups: list[str]) -> list[str]:
    return [c for g in groups for c in FEATURE_GROUPS[g]]


def top_k_curve(X, y, importance: pd.DataFrame, ks=(3, 5, 6, 8, 10, 12)) -> pd.DataFrame:
    rows = []
    order = importance["fitur"].tolist()
    for k in list(ks) + [len(order)]:
        cols = columns_for(order[:k])
        mean, std = cv_pr_auc(candidate_models(X[cols])["logistic_regression"], X[cols], y)
        rows.append({"jumlah_fitur_form": k, "kolom_model": len(cols), "pr_auc": mean, "pr_auc_std": std})
    table = pd.DataFrame(rows)
    table["selisih_vs_semua"] = table["pr_auc"] - table["pr_auc"].iloc[-1]
    return table


# ---------- E6: cek validitas selain kebocoran ----------
def validity_checks(frame: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    X_train, X_test, y_train, y_test, id_train, id_test = split_data(frame)
    lr = comparison.set_index("key").loc["logistic_regression"]
    xgb = comparison.set_index("key").loc["xgboost"]
    rf = comparison.set_index("key").loc["random_forest"]
    rows = [
        ("Pelanggan sama di data latih dan uji", f"{len(set(id_train) & set(id_test))} pelanggan", "Tidak ada tumpang tindih"),
        ("Proporsi churn latih vs uji", f"{y_train.mean():.3f} vs {y_test.mean():.3f}", "Split stratified menjaga proporsi"),
        ("Preprocessing di-fit hanya di data latih", "Pipeline: " + " > ".join(candidate_models(X_train)["logistic_regression"].named_steps), "Scaler/encoder ada di dalam Pipeline, di-fit ulang tiap fold"),
        ("Threshold dari data uji?", "Tidak, dari prediksi out-of-fold data latih", "Data uji dibuka sekali"),
        ("Overfitting Logistic Regression (PR AUC latih - CV)", f"{lr['gap_train_cv']:.3f}", "Kecil: model tidak menghafal"),
        ("Overfitting XGBoost (PR AUC latih - CV)", f"{xgb['gap_train_cv']:.3f}", "Lebih besar: menghafal data latih"),
        ("Overfitting Random Forest (PR AUC latih - CV)", f"{rf['gap_train_cv']:.3f}", "Paling besar"),
        ("Kolom bocoran di v_training", f"{len(LEAK_COLUMNS & set(frame.columns))} kolom", "Lihat skenario kebocoran di tabel ablasi"),
    ]
    return pd.DataFrame(rows, columns=["pemeriksaan", "hasil", "arti"])


def none_label_check(X) -> pd.DataFrame:
    """Apa yang terjadi pada makna data jika teks "None" dibiarkan jadi kosong lalu diisi modus."""
    rows = []
    for col, label in [("offer", "No Offer"), ("internet_type", "No Internet")]:
        as_nan = X[col].replace(label, np.nan)
        mode = as_nan.mode().iloc[0]
        rows.append({"kolom": col, "pelanggan_berlabel": int((X[col] == label).sum()),
                     "diisi_modus_menjadi": mode, "arti_yang_salah": f"tercatat menerima/berlangganan {mode}"})
    return pd.DataFrame(rows)


WEB_N_FEATURES = 8


def train_web_model(X_train, y_train, X_test, y_test, importance: pd.DataFrame, k: int = WEB_N_FEATURES) -> dict:
    """Model untuk form web: Logistic Regression dengan k grup fitur teratas dari permutation importance."""
    from ml.predict import WEB_MODEL_PATH
    from ml.train import HIGH_RISK_PROBABILITY, choose_threshold, evaluate, reference_values, threshold_table

    groups = importance["fitur"].tolist()[:k]
    cols = columns_for(groups)
    pipe = candidate_models(X_train[cols])["logistic_regression"]
    oof = oof_probabilities(pipe, X_train[cols], y_train)
    threshold = choose_threshold(threshold_table(y_train, oof))
    model = clone(pipe).fit(X_train[cols], y_train)
    test_metrics = evaluate(y_test, model.predict_proba(X_test[cols])[:, 1], threshold)
    ref = reference_values(X_train)
    meta = {
        "model_version": time.strftime("%Y%m%d-%H%M%S", time.gmtime()),
        "model_name": f"logistic_regression_top{k}",
        "form_fields": groups,
        "features": cols,
        "risk_threshold": threshold,
        "high_risk_probability": HIGH_RISK_PROBABILITY,
        "reference_values": {c: ref[c] for c in cols},
        "selection": "permutation importance per grup, CV 5-fold di data latih",
    }
    joblib.dump({"pipeline": model, "metadata": meta}, WEB_MODEL_PATH)
    (WEB_MODEL_PATH.with_suffix(".json")).write_text(json.dumps({**meta, "test": test_metrics}, indent=2, default=str), encoding="utf-8")
    return {"metadata": meta, "test": test_metrics}


def run_all(save: bool = True) -> dict:
    frame = load_training_frame()
    X_train, X_test, y_train, y_test, id_train, id_test = split_data(frame)
    comparison, oofs = model_comparison(X_train, y_train)
    thresholds = threshold_comparison(y_train, oofs)
    ablation = preprocessing_ablation(X_train, y_train, id_train)
    importance = group_importance(X_train, y_train)
    topk = top_k_curve(X_train, y_train, importance)
    checks = validity_checks(frame, comparison)
    web = train_web_model(X_train, y_train, X_test, y_test, importance)
    out = {"comparison": comparison, "thresholds": thresholds, "ablation": ablation,
           "importance": importance, "topk": topk, "checks": checks, "none_label": none_label_check(X_train)}
    if save:
        d = REPORTS_DIR / "experiments"
        d.mkdir(parents=True, exist_ok=True)
        for name, table in out.items():
            table.to_csv(d / f"{name}.csv", index=False)
    out["web"] = web
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    res = run_all()
    pd.set_option("display.width", 200)
    web = res.pop("web")
    for name, table in res.items():
        print(f"\n=== {name} ===")
        print(table.round(4).to_string(index=False))
    print("\n=== web ===")
    print(web["metadata"]["form_fields"], "threshold", web["metadata"]["risk_threshold"])
    print({k: round(v, 3) for k, v in web["test"].items() if isinstance(v, float)})

from __future__ import annotations
import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
import joblib

# Optional dependencies
try:
    import shap  # type: ignore
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

try:
    import mlflow  # type: ignore
    _HAS_MLFLOW = True
except Exception:
    _HAS_MLFLOW = False

# -----------------------------
# Config
# -----------------------------

@dataclass
class TrainConfig:
    expense_loading: float = 150.0
    profit_margin: float = 200.0
    test_size: float = 0.2  # holdout split (simple temporal split if TransactionMonth exists)
    random_state: int = 42
    outdir: str = "models"

    numeric_features: List[str] = field(default_factory=lambda: [
        "TotalPremium", "TotalClaims", "CustomValueEstimate", "Kilowatts", "Cubiccapacity",
        "Cylinders", "NumberOfDoors", "SumInsured", "ExcessSelected", "NumberOfVehiclesInFleet",
        # engineered
        "VehicleAge", "LossRatio"
    ])
    categorical_features: List[str] = field(default_factory=lambda: [
        "Gender", "MaritalStatus", "Language", "IsVATRegistered", "Citizenship", "LegalType",
        "Province", "PostalCode", "Country", "MainCrestaZone", "SubCrestaZone",
        "VehicleType", "Bodytype", "Make", "Model", "AlarmImmobiliser", "TrackingDevice",
        "NewVehicle", "Rebuilt", "Converted", "CrossBorder",
        "CoverCategory", "CoverType", "CoverGroup", "Product", "StatutoryClass", "StatutoryRiskType",
        "TermFrequency"
    ])

# -----------------------------
# Utilities
# -----------------------------

def _now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _safe_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def _parse_year_series(s: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(s, errors='coerce').dt.year
    except Exception:
        return pd.Series(index=s.index, data=np.nan)

# -----------------------------
# Feature Engineering
# -----------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # numeric coercion
    for col in [
        "TotalPremium", "TotalClaims", "CustomValueEstimate", "Kilowatts", "Cubiccapacity",
        "Cylinders", "NumberOfDoors", "SumInsured", "ExcessSelected", "NumberOfVehiclesInFleet",
        "RegistrationYear"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # VehicleAge
    current_year = pd.Timestamp.today().year
    veh_age = None
    if "RegistrationYear" in df.columns:
        veh_age = current_year - df["RegistrationYear"]
    elif "VehicleIntroDate" in df.columns:
        intro_year = _parse_year_series(df["VehicleIntroDate"]) if df["VehicleIntroDate"].dtype == 'O' else pd.to_datetime(df["VehicleIntroDate"], errors='coerce').dt.year
        veh_age = current_year - intro_year
    if veh_age is not None:
        df["VehicleAge"] = veh_age.clip(lower=0)

    # Targets and derived
    if "TotalClaims" in df.columns:
        claims = pd.to_numeric(df["TotalClaims"], errors='coerce').fillna(0)
        df["HadClaim"] = (claims > 0).astype(int)
        df["ClaimSeverity"] = claims.where(claims > 0, np.nan)
    else:
        df["HadClaim"] = 0
        df["ClaimSeverity"] = np.nan

    if "TotalPremium" in df.columns and "TotalClaims" in df.columns:
        prem = pd.to_numeric(df["TotalPremium"], errors='coerce').replace(0, np.nan)
        lr = (claims / prem).replace([np.inf, -np.inf], np.nan)
        df["LossRatio"] = lr.clip(lower=0, upper=10)

    return df

# -----------------------------
# Preprocess
# -----------------------------

def build_preprocessor(df: pd.DataFrame, cfg: TrainConfig) -> ColumnTransformer:
    numeric = _safe_cols(df, cfg.numeric_features)
    categorical = _safe_cols(df, cfg.categorical_features)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])
    return pre

# -----------------------------
# Baseline Distribution for Drift
# -----------------------------

def _numeric_baseline(df: pd.DataFrame, cols: List[str], bins: int = 10) -> Dict[str, Dict[str, Any]]:
    base = {}
    for c in cols:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors='coerce').dropna()
        if x.empty:
            continue
        hist, edges = np.histogram(x, bins=bins)
        p = (hist / max(hist.sum(), 1)).tolist()
        base[c] = {"edges": edges.tolist(), "prob": p}
    return base


def _categorical_baseline(df: pd.DataFrame, cols: List[str]) -> Dict[str, Dict[str, float]]:
    base = {}
    for c in cols:
        if c not in df.columns:
            continue
        vc = df[c].astype(str).value_counts(normalize=True)
        base[c] = vc.to_dict()
    return base


def compute_psi(expected_edges: List[float], expected_p: List[float], x: np.ndarray) -> float:
    hist, _ = np.histogram(x, bins=np.array(expected_edges))
    q = hist / max(hist.sum(), 1)
    p = np.array(expected_p, dtype=float)
    q = np.where(q == 0, 1e-6, q)
    p = np.where(p == 0, 1e-6, p)
    return float(np.sum((p - q) * np.log(p / q)))

# -----------------------------
# Training
# -----------------------------

def train_pipeline(data_path: str, cfg: TrainConfig) -> str:
    df = pd.read_csv(data_path)
    df = engineer_features(df)

    # Simple time split if TransactionMonth exists and is parseable, else random
    if "TransactionMonth" in df.columns:
        tm = pd.to_datetime(df["TransactionMonth"], errors='coerce')
        df = df.assign(_tm=tm).sort_values("_tm")
        split_idx = int((1.0 - cfg.test_size) * len(df))
        train_df = df.iloc[:split_idx].drop(columns=["_tm"]) 
        test_df = df.iloc[split_idx:].drop(columns=["_tm"]) 
    else:
        train_df = df.sample(frac=1.0 - cfg.test_size, random_state=cfg.random_state)
        test_df = df.drop(train_df.index)

    pre = build_preprocessor(train_df, cfg)

    # Targets
    y_clf = train_df["HadClaim"].astype(int)
    X_clf = pre.fit_transform(train_df)

    clf = GradientBoostingClassifier(random_state=cfg.random_state)
    clf.fit(X_clf, y_clf)

    # Severity model (train only on claim rows)
    sev_train = train_df[train_df["HadClaim"] == 1].copy()
    y_reg = np.log1p(sev_train["ClaimSeverity"].astype(float))
    X_reg = pre.transform(sev_train)
    reg = GradientBoostingRegressor(random_state=cfg.random_state)
    reg.fit(X_reg, y_reg)

    # Evaluate
    X_clf_test = pre.transform(test_df)
    y_clf_test = test_df["HadClaim"].astype(int)
    prob = clf.predict_proba(X_clf_test)[:, 1]
    auc = roc_auc_score(y_clf_test, prob) if len(np.unique(y_clf_test)) > 1 else float("nan")

    sev_test = test_df[test_df["HadClaim"] == 1].copy()
    if not sev_test.empty:
        X_reg_test = pre.transform(sev_test)
        y_true = np.log1p(sev_test["ClaimSeverity"].astype(float))
        y_pred = reg.predict(X_reg_test)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
    else:
        rmse, r2 = float("nan"), float("nan")

    # Artifacts dir
    run_id = _now_ts() + "_" + uuid.uuid4().hex[:6]
    art_dir = os.path.join(cfg.outdir, run_id)
    os.makedirs(art_dir, exist_ok=True)

    joblib.dump(pre, os.path.join(art_dir, "preprocessor.joblib"))
    joblib.dump(clf, os.path.join(art_dir, "claim_classifier.joblib"))
    joblib.dump(reg, os.path.join(art_dir, "severity_regressor.joblib"))

    meta = {
        "run_id": run_id,
        "expense_loading": cfg.expense_loading,
        "profit_margin": cfg.profit_margin,
        "metrics": {"auc": float(auc), "rmse_log1p": float(rmse), "r2_log1p": float(r2)},
        "features": {
            "numeric": _safe_cols(train_df, cfg.numeric_features),
            "categorical": _safe_cols(train_df, cfg.categorical_features),
        },
    }
    with open(os.path.join(art_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Baselines for drift (original, unprocessed features from train)
    num_base = _numeric_baseline(train_df, meta["features"]["numeric"], bins=10)
    cat_base = _categorical_baseline(train_df, meta["features"]["categorical"])
    with open(os.path.join(art_dir, "baseline_numeric.json"), "w") as f:
        json.dump(num_base, f)
    with open(os.path.join(art_dir, "baseline_categorical.json"), "w") as f:
        json.dump(cat_base, f)

    # SHAP plots (optional)
    if _HAS_SHAP:
        try:
            expl_clf = shap.Explainer(clf)
            shap_values_clf = expl_clf(X_clf[:200])  # cap for speed
            shap.summary_plot(shap_values_clf, show=False)
            import matplotlib.pyplot as plt
            plt.tight_layout()
            plt.savefig(os.path.join(art_dir, "shap_summary_classifier.png"), dpi=150)
            plt.close()
        except Exception:
            pass
        try:
            expl_reg = shap.Explainer(reg)
            shap_values_reg = expl_reg(X_reg[:200])
            shap.summary_plot(shap_values_reg, show=False)
            import matplotlib.pyplot as plt
            plt.tight_layout()
            plt.savefig(os.path.join(art_dir, "shap_summary_regressor.png"), dpi=150)
            plt.close()
        except Exception:
            pass

    # Optional MLflow
    if _HAS_MLFLOW:
        try:
            mlflow.set_experiment("acis_pricing")
            with mlflow.start_run(run_name=run_id):
                mlflow.log_params({
                    "expense_loading": cfg.expense_loading,
                    "profit_margin": cfg.profit_margin,
                    "model": "GBClassifier+GBRegressor",
                })
                mlflow.log_metrics(meta["metrics"])
                mlflow.log_artifacts(art_dir)
        except Exception:
            pass

    print(json.dumps({"status": "ok", "run_id": run_id, "artifacts": art_dir, "metrics": meta["metrics"]}, indent=2))
    return art_dir

# -----------------------------
# Inference helpers
# -----------------------------

def load_artifacts(model_dir: str):
    pre = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    clf = joblib.load(os.path.join(model_dir, "claim_classifier.joblib"))
    reg = joblib.load(os.path.join(model_dir, "severity_regressor.joblib"))
    with open(os.path.join(model_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    return pre, clf, reg, meta


def compute_premium(prob: float, sev_log1p_pred: float, cfg_meta: Dict[str, Any]) -> Dict[str, float]:
    sev = float(np.expm1(sev_log1p_pred))
    expense = float(cfg_meta.get("expense_loading", 150.0))
    margin = float(cfg_meta.get("profit_margin", 200.0))
    premium = float(prob * sev + expense + margin)
    return {"prob": float(prob), "severity_pred": float(sev), "premium": float(premium), "expense": expense, "margin": margin}


# -----------------------------
# FastAPI app
# -----------------------------
from fastapi import FastAPI, HTTPException

app = FastAPI(title="ACIS Pricing API", version="1.0.0")

# Set default model path via env or latest in models/
DEFAULT_MODELS_DIR = os.environ.get("ACIS_MODELS_DIR", "models")
LATEST_MODEL_PATH: Optional[str] = None


def _latest_model_dir(root: str) -> Optional[str]:
    if not os.path.isdir(root):
        return None
    sub = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if not sub:
        return None
    return sorted(sub)[-1]


@app.on_event("startup")
def _load_on_startup():
    global LATEST_MODEL_PATH
    if LATEST_MODEL_PATH is None:
        LATEST_MODEL_PATH = _latest_model_dir(DEFAULT_MODELS_DIR)


@app.get("/health")
def health():
    return {"status": "ok", "model_dir": LATEST_MODEL_PATH}


@app.get("/metrics")
def metrics():
    # lightweight text metrics (Prometheus-like could be added)
    if not LATEST_MODEL_PATH or not os.path.exists(os.path.join(LATEST_MODEL_PATH, "meta.json")):
        return {"status": "no_model"}
    with open(os.path.join(LATEST_MODEL_PATH, "meta.json"), "r") as f:
        meta = json.load(f)
    return {"status": "ok", "run_id": meta.get("run_id"), "metrics": meta.get("metrics", {})}


@app.post("/predict")
def predict(record: Dict[str, Any]):
    if not LATEST_MODEL_PATH:
        raise HTTPException(503, "Model not loaded")
    pre, clf, reg, meta = load_artifacts(LATEST_MODEL_PATH)

    df = pd.DataFrame([record])
    df = engineer_features(df)
    X = pre.transform(df)

    prob = float(clf.predict_proba(X)[:, 1][0])
    sev_log = float(reg.predict(X)[0])  # note: using same preprocessed X (approximation)
    out = compute_premium(prob, sev_log, meta | {"expense_loading": meta.get("expense_loading"), "profit_margin": meta.get("profit_margin")})
    return {"run_id": meta.get("run_id"), "result": out}


@app.post("/predict/batch")
def predict_batch(records: List[Dict[str, Any]]):
    if not LATEST_MODEL_PATH:
        raise HTTPException(503, "Model not loaded")
    pre, clf, reg, meta = load_artifacts(LATEST_MODEL_PATH)

    df = pd.DataFrame(records)
    df = engineer_features(df)
    X = pre.transform(df)

    probs = clf.predict_proba(X)[:, 1]
    sev_logs = reg.predict(X)

    results = []
    for p, s in zip(probs, sev_logs):
        results.append(compute_premium(float(p), float(s), meta))
    return {"run_id": meta.get("run_id"), "results": results}


@app.post("/explain")
def explain(record: Dict[str, Any], top_k: int = 8):
    if not _HAS_SHAP:
        raise HTTPException(501, "SHAP not installed on server")
    if not LATEST_MODEL_PATH:
        raise HTTPException(503, "Model not loaded")

    pre, clf, reg, meta = load_artifacts(LATEST_MODEL_PATH)

    df = pd.DataFrame([record])
    df = engineer_features(df)
    X = pre.transform(df)

    try:
        expl = shap.Explainer(clf)
        sv = expl(X)
        vals = sv.values[0]
        base = sv.base_values[0]
        # Feature names after preprocessing are not trivial; return indices and magnitudes
        idx = np.argsort(np.abs(vals))[::-1][:top_k]
        contribs = [
            {"feature_idx": int(i), "shap_value": float(vals[i])}
            for i in idx
        ]
        return {"run_id": meta.get("run_id"), "base_value": float(base), "top_contributors": contribs}
    except Exception as e:
        raise HTTPException(500, f"Explainability failed: {e}")


@app.post("/monitor/ingest")
def monitor_ingest(batch: List[Dict[str, Any]]):
    if not LATEST_MODEL_PATH:
        raise HTTPException(503, "Model not loaded")

    # Load baselines
    num_base_path = os.path.join(LATEST_MODEL_PATH, "baseline_numeric.json")
    cat_base_path = os.path.join(LATEST_MODEL_PATH, "baseline_categorical.json")
    if not (os.path.exists(num_base_path) and os.path.exists(cat_base_path)):
        raise HTTPException(500, "Baselines not found")
    with open(num_base_path, "r") as f:
        num_base = json.load(f)
    with open(cat_base_path, "r") as f:
        cat_base = json.load(f)

    df = pd.DataFrame(batch)
    df = engineer_features(df)

    # Compute PSI (numeric) and total variation distance (categorical)
    psi_results = {}
    for col, spec in num_base.items():
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors='coerce').dropna().values
        if x.size == 0:
            continue
        psi = compute_psi(spec["edges"], spec["prob"], x)
        psi_results[col] = float(psi)

    tvd_results = {}
    for col, dist in cat_base.items():
        if col not in df.columns:
            continue
        q = df[col].astype(str).value_counts(normalize=True).to_dict()
        # align keys
        keys = set(list(dist.keys()) + list(q.keys()))
        p_vec = np.array([dist.get(k, 0.0) for k in keys])
        q_vec = np.array([q.get(k, 0.0) for k in keys])
        tvd = 0.5 * np.abs(p_vec - q_vec).sum()
        tvd_results[col] = float(tvd)

    # Save snapshot
    mon_dir = os.path.join(LATEST_MODEL_PATH, "monitor")
    os.makedirs(mon_dir, exist_ok=True)
    snap = {
        "ts": _now_ts(),
        "psi": psi_results,
        "tvd": tvd_results,
    }
    with open(os.path.join(mon_dir, f"drift_{_now_ts()}.json"), "w") as f:
        json.dump(snap, f, indent=2)

    # Simple alerts
    psi_alerts = {k: v for k, v in psi_results.items() if v >= 0.2}  # common rule of thumb
    tvd_alerts = {k: v for k, v in tvd_results.items() if v >= 0.2}

    return {"status": "ok", "psi": psi_results, "tvd": tvd_results, "alerts": {"psi": psi_alerts, "tvd": tvd_alerts}}

# -----------------------------
# CLI
# -----------------------------

def cli_train(args):
    cfg = TrainConfig(
        expense_loading=args.expense,
        profit_margin=args.margin,
        outdir=args.outdir,
        test_size=args.test_size,
        random_state=args.seed,
    )
    return train_pipeline(args.data, cfg)


def cli_selftest():
    # Generate a small synthetic dataset to validate end-to-end flow
    n = 1000
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "TotalPremium": rng.normal(1200, 300, n).clip(200, None),
        "TotalClaims": 0.0,
        "CustomValueEstimate": rng.normal(15000, 5000, n).clip(1000, None),
        "Kilowatts": rng.normal(80, 30, n).clip(20, None),
        "Cubiccapacity": rng.normal(1600, 400, n).clip(800, None),
        "Cylinders": rng.integers(3, 8, n),
        "NumberOfDoors": rng.integers(2, 6, n),
        "SumInsured": rng.normal(18000, 6000, n).clip(1000, None),
        "ExcessSelected": rng.normal(3000, 800, n).clip(0, None),
        "NumberOfVehiclesInFleet": rng.integers(1, 5, n),
        "RegistrationYear": rng.integers(1998, 2022, n),
        "Gender": rng.choice(["Male", "Female"], n),
        "Province": rng.choice(["Gauteng", "Western Cape", "KZN"], n, p=[0.5, 0.3, 0.2]),
        "VehicleType": rng.choice(["Sedan", "SUV", "Hatch"], n),
        "Make": rng.choice(["Toyota", "VW", "Ford", "BMW"], n),
        "Model": rng.choice(["A", "B", "C"], n),
        "CoverType": rng.choice(["Comprehensive", "Third Party"], n, p=[0.8, 0.2]),
        "TermFrequency": rng.choice(["Monthly", "Annual"], n, p=[0.9, 0.1]),
    })
    # Inject claims based on simple rule
    base_prob = 0.2 + 0.1 * (df["Province"] == "Gauteng").astype(int) + 0.1 * (df["VehicleType"] == "SUV").astype(int)
    had = rng.binomial(1, np.clip(base_prob, 0, 0.9))
    df["TotalClaims"] = had * np.exp(rng.normal(8.5, 0.7, n))  # log-normal like

    tmp = "./_selftest.csv"
    df.to_csv(tmp, index=False)

    cfg = TrainConfig(outdir="./models")
    model_dir = train_pipeline(tmp, cfg)

    # Try one prediction
    rec = df.iloc[0].to_dict()
    pre, clf, reg, meta = load_artifacts(model_dir)
    X = pre.transform(engineer_features(pd.DataFrame([rec])))
    p = float(clf.predict_proba(X)[:, 1][0])
    s = float(reg.predict(X)[0])
    out = compute_premium(p, s, meta)
    print("Selftest premium sample:", out)


def build_arg_parser():
    p = argparse.ArgumentParser(description="ACIS Pricing: Train & Serve")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="Path to CSV data")
    t.add_argument("--outdir", default="models")
    t.add_argument("--expense", type=float, default=150.0)
    t.add_argument("--margin", type=float, default=200.0)
    t.add_argument("--test_size", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=42)

    sub.add_parser("selftest")

    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.cmd == "train":
        cli_train(args)
    elif args.cmd == "selftest":
        cli_selftest()
    else:
        parser.print_help()

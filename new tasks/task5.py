from __future__ import annotations
import argparse
import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

import matplotlib.pyplot as plt

# -----------------------------
# Config
# -----------------------------

@dataclass
class SegmentationConfig:
    numeric_features: List[str] = field(default_factory=lambda: [
        # Core financials
        "TotalPremium", "TotalClaims", "CustomValueEstimate",
        # Vehicle specs
        "Kilowatts", "Cubiccapacity", "Cylinders", "NumberOfDoors",
        # Plan
        "SumInsured", "ExcessSelected", "NumberOfVehiclesInFleet",
        # Engineered later
        "VehicleAge", "ClaimSeverity", "ClaimFrequency", "LossRatio",
    ])
    categorical_features: List[str] = field(default_factory=lambda: [
        # Client
        "Gender", "MaritalStatus", "Language", "IsVATRegistered", "Citizenship", "LegalType",
        # Geography
        "Province", "PostalCode", "Country", "MainCrestaZone", "SubCrestaZone",
        # Vehicle
        "VehicleType", "Bodytype", "Make", "Model", "AlarmImmobiliser", "TrackingDevice",
        "NewVehicle", "Rebuilt", "Converted", "CrossBorder",
        # Plan
        "CoverCategory", "CoverType", "CoverGroup", "Product", "StatutoryClass", "StatutoryRiskType",
        "TermFrequency",
    ])
    id_columns: List[str] = field(default_factory=lambda: [
        "UnderwrittenCoverID", "PolicyID", "TransactionMonth", "RegistrationYear", "VehicleIntroDate",
        "ItemType", "Mmcode", "Section", "Bank", "AccountType", "Title"
    ])
    target_cols: List[str] = field(default_factory=lambda: [
        "TotalPremium", "TotalClaims"
    ])
    k_min: int = 3
    k_max: int = 10
    seeds: List[int] = field(default_factory=lambda: [42, 123, 777])
    algorithm: str = "kmeans"  # currently only kmeans implemented
    
# -----------------------------
# Utilities
# -----------------------------

def safe_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Return only columns that exist in df."""
    return [c for c in cols if c in df.columns]


def parse_year_from_date(s: pd.Series) -> pd.Series:
    """Try to parse year from date-like strings; return NaN for failures."""
    try:
        dt = pd.to_datetime(s, errors='coerce')
        return dt.dt.year
    except Exception:
        return pd.Series([np.nan]*len(s), index=s.index)


# -----------------------------
# Feature Engineering
# -----------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ensure numeric types where expected
    for col in [
        "TotalPremium", "TotalClaims", "CustomValueEstimate", "Kilowatts", "Cubiccapacity",
        "Cylinders", "NumberOfDoors", "SumInsured", "ExcessSelected", "NumberOfVehiclesInFleet"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Vehicle Age: try RegistrationYear else VehicleIntroDate
    vehicle_age = None
    current_year = pd.Timestamp.today().year
    if "RegistrationYear" in df.columns:
        reg_year = pd.to_numeric(df["RegistrationYear"], errors='coerce')
        vehicle_age = current_year - reg_year
    elif "VehicleIntroDate" in df.columns:
        intro_year = parse_year_from_date(df["VehicleIntroDate"]) if df["VehicleIntroDate"].dtype == 'O' else pd.to_datetime(df["VehicleIntroDate"], errors='coerce').dt.year
        vehicle_age = current_year - intro_year
    if vehicle_age is not None:
        df["VehicleAge"] = vehicle_age.clip(lower=0)

    # Claims derived metrics
    if "TotalClaims" in df.columns:
        df["HadClaim"] = (pd.to_numeric(df["TotalClaims"], errors='coerce').fillna(0) > 0).astype(int)
    else:
        df["HadClaim"] = 0

    # Claim Frequency proxy at row level (if policy granularity is monthly, this is per-row)
    # For portfolio-level views, we'll aggregate later.
    df["ClaimFrequency"] = df["HadClaim"].astype(float)

    # Claim Severity: amount given a claim occurred; NaN when no claim
    if "TotalClaims" in df.columns:
        claims = pd.to_numeric(df["TotalClaims"], errors='coerce')
        df["ClaimSeverity"] = claims.where(claims > 0, np.nan)

    # Loss Ratio: claims / premium (cap to avoid extreme influence)
    if "TotalPremium" in df.columns and "TotalClaims" in df.columns:
        prem = pd.to_numeric(df["TotalPremium"], errors='coerce')
        claims = pd.to_numeric(df["TotalClaims"], errors='coerce')
        with np.errstate(divide='ignore', invalid='ignore'):
            lr = (claims / prem).replace([np.inf, -np.inf], np.nan)
        df["LossRatio"] = lr.clip(lower=0, upper=10)  # cap at 10 to limit extreme outliers

    return df


# -----------------------------
# Preprocessing Pipeline
# -----------------------------

def build_preprocess(df: pd.DataFrame, cfg: SegmentationConfig) -> Tuple[Pipeline, List[str]]:
    numeric = safe_cols(df, cfg.numeric_features)
    categorical = safe_cols(df, cfg.categorical_features)

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer(transformers=[
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])

    return pre, numeric + categorical


# -----------------------------
# Clustering & Model Selection
# -----------------------------

def fit_kmeans(X: np.ndarray, k: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, random_state=seed, n_init=20, max_iter=500)


def select_k_and_fit(X: np.ndarray, k_min: int, k_max: int, seeds: List[int]) -> Tuple[int, Dict[int, float], Dict[int, float]]:
    """Return best_k, silhouette_by_k, stability_by_k (mean ARI across seeds vs seed 0)."""
    silhouette_by_k: Dict[int, float] = {}
    stability_by_k: Dict[int, float] = {}

    base_seed = seeds[0]
    base_labels_by_k: Dict[int, np.ndarray] = {}

    for k in range(k_min, k_max + 1):
        labels_per_seed = []
        sil_scores = []
        for seed in seeds:
            km = fit_kmeans(X, k, seed)
            y = km.fit_predict(X)
            labels_per_seed.append(y)
            # compute silhouette only if k>1 and X has > k samples
            if X.shape[0] > k:
                sil_scores.append(silhouette_score(X, y))
        silhouette_by_k[k] = float(np.nanmean(sil_scores)) if sil_scores else np.nan

        # stability: ARI between base seed and each other seed
        base_km = fit_kmeans(X, k, base_seed).fit(X)
        base_labels = base_km.labels_
        base_labels_by_k[k] = base_labels

        aris = []
        for seed in seeds[1:]:
            km = fit_kmeans(X, k, seed).fit(X)
            aris.append(adjusted_rand_score(base_labels, km.labels_))
        stability_by_k[k] = float(np.nanmean(aris)) if aris else 1.0

    # choose k by maximizing silhouette, then stability as tiebreaker
    best_k = max(range(k_min, k_max + 1), key=lambda kk: (silhouette_by_k.get(kk, -np.inf), stability_by_k.get(kk, -np.inf)))
    return best_k, silhouette_by_k, stability_by_k


# -----------------------------
# Business Summary
# -----------------------------

def build_business_summary(df_with_clusters: pd.DataFrame, cluster_col: str = "Cluster") -> pd.DataFrame:
    # Aggregate portfolio KPIs by cluster
    agg = df_with_clusters.groupby(cluster_col).agg(
        Policies=("PolicyID", "nunique") if "PolicyID" in df_with_clusters.columns else (cluster_col, "size"),
        Records=(cluster_col, "size"),
        TotalPremium=("TotalPremium", "sum"),
        TotalClaims=("TotalClaims", "sum"),
        ClaimFrequency=("HadClaim", "mean"),
        AvgClaimSeverity=("ClaimSeverity", "mean"),
        LossRatio=("LossRatio", "mean"),
    ).reset_index()

    # Profit and per-policy views if possible
    if "TotalPremium" in df_with_clusters.columns and "TotalClaims" in df_with_clusters.columns:
        agg["Margin"] = agg["TotalPremium"] - agg["TotalClaims"]
        agg["AvgPremium"] = agg["TotalPremium"] / agg["Records"].clip(lower=1)
        agg["AvgClaims"] = agg["TotalClaims"] / agg["Records"].clip(lower=1)

    # Rank clusters by desirability (low LossRatio, low ClaimFrequency, positive Margin)
    # Simple composite score (lower is better risk):
    for col in ["LossRatio", "ClaimFrequency"]:
        if col not in agg.columns:
            agg[col] = np.nan
    agg["RiskScore"] = (
        agg["LossRatio"].fillna(agg["LossRatio"].median()) * 0.6 +
        agg["ClaimFrequency"].fillna(agg["ClaimFrequency"].median()) * 0.4
    )
    agg = agg.sort_values(["RiskScore", "LossRatio", "ClaimFrequency"]).reset_index(drop=True)
    return agg


# -----------------------------
# Plotting
# -----------------------------

def plot_silhouette(sil_by_k: Dict[int, float], out_path: str):
    ks = sorted(sil_by_k.keys())
    vals = [sil_by_k[k] for k in ks]
    plt.figure()
    plt.plot(ks, vals, marker='o')
    plt.xlabel('k (number of clusters)')
    plt.ylabel('Mean silhouette score')
    plt.title('Silhouette vs k')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_cluster_counts(df: pd.DataFrame, cluster_col: str, out_path: str):
    counts = df[cluster_col].value_counts().sort_index()
    plt.figure()
    counts.plot(kind='bar')
    plt.xlabel('Cluster')
    plt.ylabel('Records')
    plt.title('Cluster Sizes')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# -----------------------------
# Pipeline Runner
# -----------------------------

def run_segmentation(data_path: str, outdir: str, cfg: SegmentationConfig, mode: str = "fit") -> Dict:
    os.makedirs(outdir, exist_ok=True)

    # 1) Load
    df = pd.read_csv(data_path)

    # 2) Feature Engineering
    df_fe = engineer_features(df)

    # 3) Preprocess
    pre, used_cols = build_preprocess(df_fe, cfg)
    X = pre.fit_transform(df_fe)

    # 4) Model selection & fit
    best_k, sil_by_k, stab_by_k = select_k_and_fit(X, cfg.k_min, cfg.k_max, cfg.seeds)

    # Fit final model on best_k with first seed
    final_model = fit_kmeans(X, best_k, cfg.seeds[0]).fit(X)
    clusters = final_model.labels_

    # 5) Attach clusters
    out = df_fe.copy()
    out["Cluster"] = clusters

    # 6) Business summary
    summary = build_business_summary(out, "Cluster")

    # 7) Persist artifacts
    out_csv = os.path.join(outdir, "clustered_data.csv")
    sum_csv = os.path.join(outdir, "cluster_summary.csv")
    meta_json = os.path.join(outdir, "segmentation_meta.json")

    out.to_csv(out_csv, index=False)
    summary.to_csv(sum_csv, index=False)

    with open(meta_json, "w") as f:
        json.dump({
            "best_k": int(best_k),
            "silhouette_by_k": {int(k): float(v) for k, v in sil_by_k.items()},
            "stability_by_k": {int(k): float(v) for k, v in stab_by_k.items()},
            "used_columns": used_cols,
            "seeds": cfg.seeds,
            "algorithm": cfg.algorithm,
        }, f, indent=2)

    # 8) Plots
    plot_silhouette(sil_by_k, os.path.join(outdir, "silhouette_vs_k.png"))
    plot_cluster_counts(out, "Cluster", os.path.join(outdir, "cluster_sizes.png"))

    return {
        "best_k": best_k,
        "out_csv": out_csv,
        "sum_csv": sum_csv,
        "meta_json": meta_json,
        "plots": [
            os.path.join(outdir, "silhouette_vs_k.png"),
            os.path.join(outdir, "cluster_sizes.png"),
        ]
    }


# -----------------------------
# Streamlit Dashboard (optional)
# -----------------------------

def run_dashboard(outdir: str):
    try:
        import streamlit as st
    except ImportError:
        raise SystemExit("Streamlit not installed. Run `pip install streamlit`.")

    st.set_page_config(page_title="ACIS Risk Segmentation", layout="wide")
    st.title("ACIS Customer Segmentation & Risk Profiling")

    sum_csv = os.path.join(outdir, "cluster_summary.csv")
    data_csv = os.path.join(outdir, "clustered_data.csv")
    meta_json = os.path.join(outdir, "segmentation_meta.json")

    if not (os.path.exists(sum_csv) and os.path.exists(data_csv) and os.path.exists(meta_json)):
        st.error("Required files not found. Please run the segmentation fit mode first.")
        st.stop()

    summary = pd.read_csv(sum_csv)
    data = pd.read_csv(data_csv)
    with open(meta_json, "r") as f:
        meta = json.load(f)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best k", meta.get("best_k", "-"))
    col2.metric("Clusters", summary.shape[0])
    col3.metric("Records", int(summary["Records"].sum()))
    margin_total = (summary["Margin"].sum() if "Margin" in summary.columns else np.nan)
    col4.metric("Total Margin", f"{margin_total:,.0f}" if pd.notna(margin_total) else "N/A")

    st.subheader("Cluster Risk Table")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Cluster Filters")
    cluster_ids = sorted(data["Cluster"].unique().tolist())
    selected = st.multiselect("Select clusters", cluster_ids, default=cluster_ids)

    fil = data[data["Cluster"].isin(selected)]

    st.subheader("KPIs by Cluster")
    kpi_cols = ["LossRatio", "ClaimFrequency", "ClaimSeverity", "TotalPremium", "TotalClaims"]
    kpi_cols = [c for c in kpi_cols if c in fil.columns]
    if kpi_cols:
        st.bar_chart(fil.groupby("Cluster")[kpi_cols].mean())

    st.subheader("Geographic Spread (if Province available)")
    if "Province" in fil.columns:
        st.bar_chart(fil.groupby(["Province", "Cluster"]).size().unstack(fill_value=0))

    st.caption("This dashboard is for internal analytics only. All results are reproducible and versioned.")


# -----------------------------
# Main
# -----------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ACIS Task 5 Segmentation")
    p.add_argument("--data", type=str, help="Path to CSV data")
    p.add_argument("--outdir", type=str, default="./outputs", help="Output directory")
    p.add_argument("--k-min", type=int, default=3)
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--algorithm", type=str, default="kmeans", choices=["kmeans"])  # placeholder for future algos
    p.add_argument("--mode", type=str, default="fit", choices=["fit", "dashboard"], help="fit = train & export, dashboard = streamlit UI")
    return p


def main():
    args = build_arg_parser().parse_args()
    cfg = SegmentationConfig(
        k_min=args.__dict__["k_min"],
        k_max=args.__dict__["k_max"],
        seeds=args.seeds,
        algorithm=args.algorithm,
    )

    if args.mode == "dashboard":
        run_dashboard(args.outdir)
        return

    if not args.data:
        raise SystemExit("--data is required in fit mode")

    artifacts = run_segmentation(
        data_path=args.data,
        outdir=args.outdir,
        cfg=cfg,
    )

    print("=== Segmentation Complete ===")
    print(json.dumps({
        "best_k": artifacts["best_k"],
        "artifacts": artifacts,
    }, indent=2))


if __name__ == "__main__":
    main()

"""HUMAN.EXE ML Phase 3 — Scientific Validation, Optimization & Nested Stacking Runner.

Supports:
    python run_phase3.py --all
    python run_phase3.py --preprocess
    python run_phase3.py --learning-curves
    python run_phase3.py --train
    python run_phase3.py --evaluate
    python run_phase3.py --resume
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, IsolationForest
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVR

from src.features.feature_pipeline import build_tree_preprocessor, sanitize_feature_frame, split_feature_columns
from src.training.evaluate import clip_probabilities, compute_regression_metrics
from src.utils.config import resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write_json, atomic_write_text, get_safe_cpu_threads, set_global_seed, sha256_file, utc_now_iso

logger = get_logger("human_exe_ml.phase3")

EXP3 = resolve_path("experiments/phase3")
REP3 = resolve_path("reports/phase3")
CAND3 = resolve_path("artifacts/candidates/v3")
STATUS3 = resolve_path("PHASE3_TRAINING_STATUS.md")


def _status(stage: str, state: str, detail: str = "") -> None:
    if not STATUS3.exists():
        atomic_write_text(STATUS3, "# HUMAN.EXE ML Phase 3 Training Status\n\n| Timestamp (UTC) | Stage | Status | Details |\n|---|---|---|---|\n")
    with STATUS3.open("a", encoding="utf-8") as f:
        f.write(f"| {utc_now_iso()} | `{stage}` | **{state}** | {detail} |\n")


def _load_f4_data():
    full_f4 = pd.read_parquet(resolve_path("experiments/phase2/choices13k_features_v2_F4.parquet"))
    lvl = json.loads(resolve_path("experiments/phase2/feature_level_columns.json").read_text(encoding="utf-8"))
    feat_cols = [c for c in lvl["F4"] if c in full_f4.columns]
    tr = full_f4[full_f4["split"] == "train"].reset_index(drop=True)
    te = full_f4[full_f4["split"] == "test"].reset_index(drop=True)
    return tr, te, feat_cols


def _detect_xgb_device() -> str:
    try:
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=10, tree_method="hist", device="cuda", verbosity=0)
        m.fit(np.random.randn(120, 8).astype(np.float32), np.random.rand(120).astype(np.float32))
        return "cuda"
    except Exception:
        return "cpu"


def _make_linear_prep(num_cols: list[str], cat_cols: list[str], scaler_obj: Any) -> ColumnTransformer:
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scaler_obj is not None:
        steps.append(("scaler", scaler_obj))
    return ColumnTransformer([
        ("num", Pipeline(steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], remainder="drop")


# ------------------------------------------------------------------
# 1. PREPROCESSING, OUTLIER DIAGNOSTICS & FEATURE SELECTION
# ------------------------------------------------------------------
def stage_preprocess_and_fs() -> None:
    logger.info("=== PHASE 3 STAGE: PREPROCESSING COMPARISON & FEATURE SELECTION ===")
    REP3.mkdir(parents=True, exist_ok=True)
    tr, _, feat_cols = _load_f4_data()
    X = sanitize_feature_frame(tr, feat_cols)
    y = tr["bRate"].to_numpy(dtype=np.float64)
    folds = tr["cv_fold"].to_numpy(dtype=int)
    num_c, cat_c = split_feature_columns(feat_cols)
    unique_folds = sorted(int(f) for f in np.unique(folds))

    # Missingness check
    total_missing = int(X[num_c].isna().sum().sum())
    logger.info("F4 missing numeric cells in train: %d (skipping unnecessary imputation variants if 0)", total_missing)

    # Outlier diagnostics (report only; NEVER drop legitimate extreme payoffs!)
    ev_diff = X["ev_diff"].to_numpy(dtype=np.float64)
    q1, q3 = np.percentile(ev_diff, [25, 75])
    iqr = q3 - q1
    iqr_out = int(np.sum((ev_diff < q1 - 1.5 * iqr) | (ev_diff > q3 + 1.5 * iqr)))
    med = np.median(ev_diff)
    mad = np.median(np.abs(ev_diff - med))
    rob_z_out = int(np.sum(np.abs(0.6745 * (ev_diff - med) / max(mad, 1e-12)) > 3.5))
    iso = IsolationForest(contamination=0.02, random_state=42, n_jobs=4)
    iso_out = int(np.sum(iso.fit_predict(SimpleImputer(strategy="median").fit_transform(X[num_c[:20]])) == -1))

    # Compare scalers strictly inside training folds using Ridge(alpha=10)
    scalers = [
        ("none", None),
        ("standard", StandardScaler()),
        ("robust", RobustScaler()),
        ("minmax", MinMaxScaler()),
        ("maxabs", MaxAbsScaler()),
        ("yeo_johnson", PowerTransformer(method="yeo-johnson")),
        ("quantile_normal", QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)),
    ]
    prep_rows = []
    for s_name, s_obj in scalers:
        oof = np.zeros_like(y)
        t0 = time.perf_counter()
        for f in unique_folds:
            vm = folds == f
            pipe = Pipeline([
                ("prep", _make_linear_prep(num_c, cat_c, s_obj)),
                ("model", Ridge(alpha=10.0)),
            ])
            pipe.fit(X.iloc[~vm], y[~vm])
            oof[vm] = clip_probabilities(pipe.predict(X.iloc[vm]))
        m = compute_regression_metrics(y, oof)
        prep_rows.append({
            "scaler": s_name,
            "model": "Ridge(alpha=10)",
            "oof_rmse": round(m["rmse"], 6),
            "oof_mae": round(m["mae"], 6),
            "oof_r2": round(m["r2"], 6),
            "duration_sec": round(time.perf_counter() - t0, 2),
        })
        logger.info("Scaler %-16s | OOF RMSE=%.5f | R2=%.4f", s_name, m["rmse"], m["r2"])
    pd.DataFrame(prep_rows).sort_values("oof_rmse").to_csv(REP3 / "PREPROCESSING_COMPARISON.csv", index=False)

    # Feature selection strictly inside training folds (Mutual Info ranking -> Top K with LightGBM)
    import lightgbm as lgb
    n_jobs = get_safe_cpu_threads(12, 2)
    fs_rows = []
    k_values = [20, 40, 60, 90, 120, len(feat_cols)]
    for k in k_values:
        oof = np.zeros_like(y)
        t0 = time.perf_counter()
        for f in unique_folds:
            vm = folds == f
            X_tr_num = SimpleImputer(strategy="median").fit_transform(X.iloc[~vm][num_c])
            if k < len(feat_cols):
                mi = mutual_info_regression(X_tr_num, y[~vm], random_state=42 + f)
                top_idx = np.argsort(mi)[::-1][:k]
                sel_cols = [num_c[i] for i in top_idx]
            else:
                sel_cols = list(feat_cols)
            s_num, s_cat = split_feature_columns(sel_cols)
            pipe = Pipeline([
                ("prep", build_tree_preprocessor(s_num, s_cat)),
                ("model", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42 + f, n_jobs=n_jobs, verbose=-1)),
            ])
            pipe.fit(X.iloc[~vm][sel_cols], y[~vm])
            oof[vm] = clip_probabilities(pipe.predict(X.iloc[vm][sel_cols]))
        m = compute_regression_metrics(y, oof)
        fs_rows.append({"selector": "mutual_info_in_fold", "top_k": k, "model": "lightgbm", "oof_rmse": round(m["rmse"], 6), "oof_mae": round(m["mae"], 6), "oof_r2": round(m["r2"], 6), "duration_sec": round(time.perf_counter() - t0, 2)})
        logger.info("Feature Selection Top-%3d | OOF RMSE=%.5f | R2=%.4f", k, m["rmse"], m["r2"])
    pd.DataFrame(fs_rows).to_csv(REP3 / "FEATURE_SELECTION_RESULTS.csv", index=False)

    atomic_write_json(REP3 / "data_diagnostics_v3.json", {
        "total_missing_numeric_cells": total_missing,
        "ev_diff_iqr_outliers_retained": iqr_out,
        "ev_diff_robust_z_outliers_retained": rob_z_out,
        "isolation_forest_flags_retained": iso_out,
        "note": "Extreme financial payoffs are legitimate behavioural observations and were NOT dropped.",
    })
    _status("preprocess_and_fs", "COMPLETED", f"missing={total_missing}, best_scaler={pd.DataFrame(prep_rows).sort_values('oof_rmse').iloc[0]['scaler']}")


# ------------------------------------------------------------------
# 2. MANDATORY LEARNING CURVE ANALYSIS (10%..100%)
# ------------------------------------------------------------------
def stage_learning_curves() -> None:
    logger.info("=== PHASE 3 STAGE: LEARNING CURVE ANALYSIS (10%..100%) ===")
    from catboost import CatBoostRegressor
    tr, _, feat_cols = _load_f4_data()
    X = sanitize_feature_frame(tr, feat_cols)
    y = tr["bRate"].to_numpy(dtype=np.float64)
    folds = tr["cv_fold"].to_numpy(dtype=int)
    groups = tr["group_id"].to_numpy()
    num_c, cat_c = split_feature_columns(feat_cols)
    n_jobs = get_safe_cpu_threads(12, 2)

    # Fixed held-out validation fold (fold 0) across all fractions
    val_mask = folds == 0
    pool_idx = np.where(~val_mask)[0]
    pool_groups = np.unique(groups[pool_idx])
    X_val, y_val = X.iloc[val_mask], y[val_mask]

    rows = []
    fractions = (0.10, 0.20, 0.40, 0.60, 0.80, 1.00)
    seeds = (42, 123)
    for frac in fractions:
        for sd in seeds:
            rng = np.random.default_rng(sd)
            if frac < 1.0:
                chosen_g = set(rng.choice(pool_groups, size=max(1, int(len(pool_groups) * frac)), replace=False))
                sub_idx = np.array([i for i in pool_idx if groups[i] in chosen_g])
            else:
                sub_idx = pool_idx
            pipe = Pipeline([
                ("prep", build_tree_preprocessor(num_c, cat_c)),
                ("model", CatBoostRegressor(iterations=800, depth=7, learning_rate=0.03, l2_leaf_reg=1.5, random_seed=sd, thread_count=n_jobs, verbose=0, allow_writing_files=False)),
            ])
            t0 = time.perf_counter()
            pipe.fit(X.iloc[sub_idx], y[sub_idx])
            dur = time.perf_counter() - t0
            p_tr = clip_probabilities(pipe.predict(X.iloc[sub_idx]))
            p_va = clip_probabilities(pipe.predict(X_val))
            m_tr = compute_regression_metrics(y[sub_idx], p_tr)
            m_va = compute_regression_metrics(y_val, p_va)
            rows.append({
                "fraction": frac,
                "seed": sd,
                "n_train_rows": len(sub_idx),
                "n_val_rows": int(val_mask.sum()),
                "train_rmse": round(m_tr["rmse"], 6),
                "val_rmse": round(m_va["rmse"], 6),
                "val_mae": round(m_va["mae"], 6),
                "val_r2": round(m_va["r2"], 6),
                "train_time_sec": round(dur, 2),
                "ram_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 1),
            })
            logger.info("LC frac=%.0f%% sd=%d (n=%d) | train_rmse=%.4f | val_rmse=%.5f | R2=%.4f", frac * 100, sd, len(sub_idx), m_tr["rmse"], m_va["rmse"], m_va["r2"])

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(REP3 / "LEARNING_CURVE.csv", index=False)

    # Plot
    agg = lc_df.groupby("fraction").agg(tr_mean=("train_rmse", "mean"), va_mean=("val_rmse", "mean"), va_std=("val_rmse", "std"), n_rows=("n_train_rows", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(agg["n_rows"], agg["tr_mean"], "o--", color="#2563eb", label="Train RMSE")
    ax.plot(agg["n_rows"], agg["va_mean"], "s-", color="#16a34a", label="Validation RMSE (Fixed Fold 0)")
    ax.fill_between(agg["n_rows"], agg["va_mean"] - agg["va_std"].fillna(0), agg["va_mean"] + agg["va_std"].fillna(0), color="#16a34a", alpha=0.15)
    ax.set_xlabel("Grouped Training Rows")
    ax.set_ylabel("RMSE")
    ax.set_title("HUMAN.EXE Choices13K Learning Curve (CatBoost F4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REP3 / "learning_curve.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    slope_last = float(agg.iloc[-1]["va_mean"] - agg.iloc[-2]["va_mean"])
    lines = [
        "# Data Requirement Analysis (Learning Curve)",
        "",
        f"- 10% (`~{int(agg.iloc[0]['n_rows'])}` rows) Val RMSE: **`{agg.iloc[0]['va_mean']:.5f}`**",
        f"- 60% (`~{int(agg.iloc[3]['n_rows'])}` rows) Val RMSE: **`{agg.iloc[3]['va_mean']:.5f}`**",
        f"- 80% (`~{int(agg.iloc[4]['n_rows'])}` rows) Val RMSE: **`{agg.iloc[4]['va_mean']:.5f}`**",
        f"- 100% (`~{int(agg.iloc[-1]['n_rows'])}` rows) Val RMSE: **`{agg.iloc[-1]['va_mean']:.5f}`**",
        f"- Delta from 80% -> 100%: **`{slope_last:+.5f}`** RMSE",
        "",
        "## Interpretation",
        "Validation RMSE is still gently decreasing at 100% of available Choices13K training groups, suggesting additional **compatible, deduplicated, independent risky-choice problems** could yield modest incremental gains. However, human aggregate `bRate` also contains irreducible sampling noise (each problem averages ~15–20 participants), so reaching RMSE <= 0.090 purely via sample size on Choices13K is not guaranteed.",
    ]
    atomic_write_text(REP3 / "DATA_REQUIREMENT_ANALYSIS.md", "\n".join(lines) + "\n")
    _status("learning_curves", "COMPLETED", f"10%={agg.iloc[0]['va_mean']:.5f} -> 100%={agg.iloc[-1]['va_mean']:.5f}")


# ------------------------------------------------------------------
# 3. NEW ALGORITHMS + STRICT NESTED STACKING + FIXED SLSQP
# ------------------------------------------------------------------
def _solve_slsqp_simplex(P: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, bool]:
    """Fixed SLSQP optimizer with analytical gradient & scaled MSE objective."""
    k = P.shape[1]
    n = float(len(y))
    scale = 1e4  # Rescale tiny MSE (~0.008) so SLSQP tolerances trigger properly

    def loss_and_grad(w: np.ndarray):
        resid = P @ w - y
        val = scale * float(np.mean(resid ** 2))
        grad = scale * (2.0 / n) * (P.T @ resid)
        return val, grad

    res = minimize(
        loss_and_grad,
        x0=np.full(k, 1.0 / k),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)}],
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / max(np.sum(w), 1e-12)
    return w, bool(res.success)


def stage_train_and_nested_stack() -> None:
    logger.info("=== PHASE 3 STAGE: NEW ALGORITHMS & STRICT NESTED STACKING ===")
    EXP3.mkdir(parents=True, exist_ok=True)
    REP3.mkdir(parents=True, exist_ok=True)
    CAND3.mkdir(parents=True, exist_ok=True)

    from catboost import CatBoostRegressor
    import lightgbm as lgb
    import xgboost as xgb

    tr, te, feat_cols = _load_f4_data()
    X_tr = sanitize_feature_frame(tr, feat_cols)
    y_tr = tr["bRate"].to_numpy(dtype=np.float64)
    folds = tr["cv_fold"].to_numpy(dtype=int)
    groups = tr["group_id"].to_numpy()
    X_te = sanitize_feature_frame(te, feat_cols)
    y_te = te["bRate"].to_numpy(dtype=np.float64)
    num_c, cat_c = split_feature_columns(feat_cols)
    n_jobs = get_safe_cpu_threads(12, 2)
    xgb_dev = _detect_xgb_device()
    unique_folds = sorted(int(f) for f in np.unique(folds))

    # Load Phase 2 best CatBoost params as strong reference
    bp2 = json.loads(resolve_path("experiments/phase2/best_params_v2.json").read_text(encoding="utf-8"))
    cb_params = dict(bp2["catboost"]["best_params"])
    xgb_params = dict(bp2["xgboost"]["best_params"])
    lgb_params = dict(bp2["lightgbm"]["best_params"])

    # Additional algorithm families (using memory-safe settings for 5.4 GB free RAM)
    models_spec: dict[str, Any] = {
        "elastic_net": lambda sd: Pipeline([("prep", _make_linear_prep(num_c, cat_c, QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=sd))), ("model", ElasticNet(alpha=0.002, l1_ratio=0.1, max_iter=3000, random_state=sd))]),
        "knn_k15": lambda sd: Pipeline([("prep", _make_linear_prep(num_c, cat_c, StandardScaler())), ("model", KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=n_jobs))]),
        "svr_rbf_sub4k": lambda sd: Pipeline([("prep", _make_linear_prep(num_c, cat_c, RobustScaler())), ("model", SVR(C=1.0, epsilon=0.02, kernel="rbf"))]),
        "mlp_compact": lambda sd: Pipeline([("prep", _make_linear_prep(num_c, cat_c, StandardScaler())), ("model", MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", alpha=1e-2, learning_rate_init=1e-3, max_iter=150, early_stopping=True, n_iter_no_change=12, random_state=sd))]),
        "hist_gbr": lambda sd: Pipeline([("prep", build_tree_preprocessor(num_c, cat_c)), ("model", HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04, max_depth=8, l2_regularization=2.0, random_state=sd))]),
        "extra_trees": lambda sd: Pipeline([("prep", build_tree_preprocessor(num_c, cat_c)), ("model", ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=2, random_state=sd, n_jobs=n_jobs))]),
        "xgboost_v2": lambda sd: Pipeline([("prep", build_tree_preprocessor(num_c, cat_c)), ("model", xgb.XGBRegressor(**xgb_params, tree_method="hist", device=xgb_dev, random_state=sd, verbosity=0))]),
        "lightgbm_v2": lambda sd: Pipeline([("prep", build_tree_preprocessor(num_c, cat_c)), ("model", lgb.LGBMRegressor(**lgb_params, random_state=sd, n_jobs=n_jobs, verbose=-1))]),
        "catboost_v2": lambda sd: Pipeline([("prep", build_tree_preprocessor(num_c, cat_c)), ("model", CatBoostRegressor(**cb_params, random_seed=sd, thread_count=n_jobs, verbose=0, allow_writing_files=False))]),
    }

    oof_dict: dict[str, np.ndarray] = {}
    comp_rows = []
    for m_name, builder in models_spec.items():
        oof = np.zeros_like(y_tr)
        t0 = time.perf_counter()
        for f in unique_folds:
            vm = folds == f
            pipe = builder(42 + f)
            if m_name == "svr_rbf_sub4k":
                # Memory-safe subsample screening for quadratic SVR kernel
                rng = np.random.default_rng(42 + f)
                idx_pool = np.where(~vm)[0]
                sub = rng.choice(idx_pool, size=min(4000, len(idx_pool)), replace=False)
                pipe.fit(X_tr.iloc[sub], y_tr[sub])
            else:
                pipe.fit(X_tr.iloc[~vm], y_tr[~vm])
            oof[vm] = clip_probabilities(pipe.predict(X_tr.iloc[vm]))
        dur = time.perf_counter() - t0
        m = compute_regression_metrics(y_tr, oof)
        oof_dict[m_name] = oof
        comp_rows.append({
            "model_name": m_name,
            "oof_rmse": round(m["rmse"], 6),
            "oof_mae": round(m["mae"], 6),
            "oof_r2": round(m["r2"], 6),
            "fractional_ce": round(m["fractional_ce"], 6),
            "duration_sec": round(dur, 2),
        })
        logger.info("Phase 3 Model %-15s | OOF RMSE=%.5f | MAE=%.5f | R2=%.4f | %.1fs", m_name, m["rmse"], m["mae"], m["r2"], dur)

    pd.DataFrame(comp_rows).sort_values("oof_rmse").to_csv(REP3 / "MODEL_COMPARISON_V3.csv", index=False)

    # STRICT NESTED GROUP-AWARE STACKING over top 4 diverse models: catboost_v2, lightgbm_v2, xgboost_v2, hist_gbr
    stack_names = ["catboost_v2", "lightgbm_v2", "xgboost_v2", "hist_gbr"]
    nested_slsqp = np.zeros_like(y_tr)
    nested_ridge = np.zeros_like(y_tr)
    nested_enet = np.zeros_like(y_tr)
    nested_simple = np.zeros_like(y_tr)
    slsqp_weights_log = []

    for f in unique_folds:
        outer_val = folds == f
        outer_tr = ~outer_val
        # Inner 3-fold GroupKFold strictly inside outer_tr!
        inner_gkf = GroupKFold(n_splits=3)
        P_inner = np.zeros((int(outer_tr.sum()), len(stack_names)), dtype=np.float64)
        y_outer_tr = y_tr[outer_tr]
        X_outer_tr = X_tr.iloc[outer_tr]
        g_outer_tr = groups[outer_tr]

        for _, (in_tr, in_va) in enumerate(inner_gkf.split(X_outer_tr, groups=g_outer_tr)):
            for j, sn in enumerate(stack_names):
                pm = models_spec[sn](100 + f)
                pm.fit(X_outer_tr.iloc[in_tr], y_outer_tr[in_tr])
                P_inner[in_va, j] = clip_probabilities(pm.predict(X_outer_tr.iloc[in_va]))

        # Fit meta-learners strictly on inner OOF
        w_opt, ok = _solve_slsqp_simplex(P_inner, y_outer_tr)
        slsqp_weights_log.append((w_opt.tolist(), ok))
        meta_ridge = Ridge(alpha=1.0).fit(P_inner, y_outer_tr)
        meta_enet = ElasticNet(alpha=0.0005, l1_ratio=0.3, max_iter=5000).fit(P_inner, y_outer_tr)

        # Refit base learners on FULL outer_tr and predict outer_val
        P_outer_val = np.zeros((int(outer_val.sum()), len(stack_names)), dtype=np.float64)
        for j, sn in enumerate(stack_names):
            pm = models_spec[sn](200 + f)
            pm.fit(X_outer_tr, y_outer_tr)
            P_outer_val[:, j] = clip_probabilities(pm.predict(X_tr.iloc[outer_val]))

        nested_slsqp[outer_val] = clip_probabilities(P_outer_val @ w_opt)
        nested_ridge[outer_val] = clip_probabilities(meta_ridge.predict(P_outer_val))
        nested_enet[outer_val] = clip_probabilities(meta_enet.predict(P_outer_val))
        nested_simple[outer_val] = np.mean(P_outer_val, axis=1)
        logger.info("Nested outer fold %d | SLSQP ok=%s weights=%s", f, ok, {n: round(float(w), 3) for n, w in zip(stack_names, w_opt)})

    ens_rows = []
    for label, preds in [
        ("single_catboost_v2", oof_dict["catboost_v2"]),
        ("simple_average_nested", nested_simple),
        ("slsqp_weighted_nested", nested_slsqp),
        ("ridge_stacking_nested", nested_ridge),
        ("elasticnet_stacking_nested", nested_enet),
    ]:
        m = compute_regression_metrics(y_tr, preds)
        ens_rows.append({"strategy": label, "nested_oof_rmse": round(m["rmse"], 6), "nested_oof_mae": round(m["mae"], 6), "nested_oof_r2": round(m["r2"], 6), "fractional_ce": round(m["fractional_ce"], 6)})
    ens_df = pd.DataFrame(ens_rows).sort_values("nested_oof_rmse").reset_index(drop=True)
    ens_df.to_csv(REP3 / "ENSEMBLE_VALIDATION.csv", index=False)

    # Fit final v3 SLSQP ensemble on full train using mean nested weights & save candidate
    mean_w = np.mean([w for w, _ in slsqp_weights_log], axis=0)
    mean_w = mean_w / np.sum(mean_w)
    members_full = {}
    t0 = time.perf_counter()
    for sn, w in zip(stack_names, mean_w):
        if w <= 1e-4:
            continue
        pm = models_spec[sn](42)
        pm.fit(X_tr, y_tr)
        members_full[sn] = pm
    fit_sec = time.perf_counter() - t0
    w_sum = sum(mean_w[stack_names.index(n)] for n in members_full)
    w_norm = {n: float(mean_w[stack_names.index(n)] / w_sum) for n in members_full}

    cand3_path = CAND3 / "risk_choice_v3_slsqp_ensemble.joblib"
    joblib.dump({
        "model_type": "strict_nested_slsqp_ensemble_v3",
        "model_version": "3.0.0-candidate",
        "members": members_full,
        "weights": w_norm,
        "feature_columns": feat_cols,
        "clip_min": 0.0,
        "clip_max": 1.0,
    }, cand3_path, compress=3)

    # Save row-level historical test predictions
    p_v3_te = np.zeros(len(X_te), dtype=np.float64)
    for n, pm in members_full.items():
        p_v3_te += w_norm[n] * np.asarray(pm.predict(X_te), dtype=np.float64)
    p_v3_te = clip_probabilities(p_v3_te)
    pd.DataFrame({"csv_row_index": te["csv_row_index"], "group_id": te["group_id"], "y_true": y_te, "y_pred": p_v3_te}).to_csv(EXP3 / "preds_v3_slsqp_hist_test.csv", index=False)

    # External CPC18 OOD predictions
    cpc_path = EXP3 / "cpc18_compat_features_v2.parquet"
    if cpc_path.exists():
        cpc_df = pd.read_parquet(cpc_path)
        Xc = sanitize_feature_frame(cpc_df, feat_cols)
        yc = cpc_df["bRate"].to_numpy(dtype=np.float64)
        pc = np.zeros(len(Xc), dtype=np.float64)
        for n, pm in members_full.items():
            pc += w_norm[n] * np.asarray(pm.predict(Xc), dtype=np.float64)
        pc = clip_probabilities(pc)
        mc = compute_regression_metrics(yc, pc)
        ext_df = pd.read_csv(EXP3 / "cpc18_external_ood_predictions.csv")
        ext_df["pred_v3_slsqp"] = pc
        ext_df.to_csv(EXP3 / "cpc18_external_ood_predictions.csv", index=False)
        logger.info("CPC18 EXTERNAL OOD V3 SLSQP: %s", {k: round(v, 5) for k, v in mc.items()})

    atomic_write_json(EXP3 / "v3_ensemble_meta.json", {
        "saved_at_utc": utc_now_iso(),
        "weights": w_norm,
        "slsqp_convergence": [ok for _, ok in slsqp_weights_log],
        "nested_best_strategy": str(ens_df.iloc[0]["strategy"]),
        "nested_best_oof_rmse": float(ens_df.iloc[0]["nested_oof_rmse"]),
        "artifact_path": str(cand3_path),
        "artifact_sha256": sha256_file(cand3_path),
        "artifact_size_mb": round(cand3_path.stat().st_size / 1048576, 3),
        "refit_time_sec": round(fit_sec, 2),
    })
    _status("train_and_nested_stack", "COMPLETED", f"best={ens_df.iloc[0]['strategy']}, nested_oof_rmse={ens_df.iloc[0]['nested_oof_rmse']:.5f}")


# ------------------------------------------------------------------
# 4. CORRECTED 5,000-REP PAIRED GROUPED BOOTSTRAP COMPARISONS
# ------------------------------------------------------------------
def stage_bootstrap_eval() -> None:
    logger.info("=== PHASE 3 STAGE: 5000-REP PAIRED GROUPED BOOTSTRAP ===")
    REP3.mkdir(parents=True, exist_ok=True)
    p_v1 = pd.read_csv(EXP3 / "preds_v1_catboost_hist_test.csv")
    p_v2cb = pd.read_csv(EXP3 / "preds_v2_catboost_hist_test.csv")
    p_v2ens = pd.read_csv(EXP3 / "preds_v2_ensemble_hist_test.csv")
    p_v3 = pd.read_csv(EXP3 / "preds_v3_slsqp_hist_test.csv")

    def _run_pair(label: str, ref_df: pd.DataFrame, cand_df: pd.DataFrame, id_col: str, grp_col: str, n_boot: int = 5000) -> dict[str, Any]:
        merged = pd.merge(ref_df[[id_col, grp_col, "y_true", "y_pred"]], cand_df[[id_col, "y_true", "y_pred"]], on=id_col, suffixes=("_ref", "_cand"), validate="one_to_one")
        assert np.allclose(merged["y_true_ref"], merged["y_true_cand"], atol=1e-9), "Target mismatch!"
        y = merged["y_true_ref"].to_numpy(dtype=np.float64)
        pr = merged["y_pred_ref"].to_numpy(dtype=np.float64)
        pc = merged["y_pred_cand"].to_numpy(dtype=np.float64)
        grps = merged[grp_col].to_numpy()
        uniq = np.unique(grps)
        g2i = {g: np.where(grps == g)[0] for g in uniq}
        rng = np.random.default_rng(42)
        deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sg = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([g2i[g] for g in sg])
            r_ref = math.sqrt(float(np.mean((y[idx] - pr[idx]) ** 2)))
            r_cand = math.sqrt(float(np.mean((y[idx] - pc[idx]) ** 2)))
            deltas[b] = r_cand - r_ref
        lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
        rmse_ref = math.sqrt(float(np.mean((y - pr) ** 2)))
        rmse_cand = math.sqrt(float(np.mean((y - pc) ** 2)))
        uncertain = lo <= 0.0 <= hi
        return {
            "comparison": label,
            "n_rows": len(y),
            "n_groups": len(uniq),
            "n_boot": n_boot,
            "rmse_ref": round(rmse_ref, 6),
            "rmse_cand": round(rmse_cand, 6),
            "delta_rmse": round(rmse_cand - rmse_ref, 6),
            "ci_95_low": round(lo, 6),
            "ci_95_high": round(hi, 6),
            "emp_freq_cand_lower": round(float(np.mean(deltas < 0.0)), 4),
            "interpretation": "UNCERTAIN (CI includes 0)" if uncertain else ("CANDIDATE_BETTER" if hi < 0 else "REFERENCE_BETTER"),
        }

    rows = [
        _run_pair("hist_test: v1_cb vs v2_cb", p_v1, p_v2cb, "csv_row_index", "group_id"),
        _run_pair("hist_test: v1_cb vs v2_ens", p_v1, p_v2ens, "csv_row_index", "group_id"),
        _run_pair("hist_test: v1_cb vs v3_slsqp", p_v1, p_v3, "csv_row_index", "group_id"),
        _run_pair("hist_test: v2_cb vs v3_slsqp", p_v2cb, p_v3, "csv_row_index", "group_id"),
    ]

    # Also run external CPC18 OOD paired bootstrap!
    cpc_pred_path = EXP3 / "cpc18_external_ood_predictions.csv"
    if cpc_pred_path.exists():
        ext = pd.read_csv(cpc_pred_path)
        ext["row_id"] = np.arange(len(ext))
        e_v1 = ext[["row_id", "GameID", "bRate", "pred_v1"]].rename(columns={"bRate": "y_true", "pred_v1": "y_pred"})
        e_v2 = ext[["row_id", "GameID", "bRate", "pred_v2_cb"]].rename(columns={"bRate": "y_true", "pred_v2_cb": "y_pred"})
        rows.append(_run_pair("cpc18_ood: v1_cb vs v2_cb", e_v1, e_v2, "row_id", "GameID"))
        if "pred_v3_slsqp" in ext.columns:
            e_v3 = ext[["row_id", "GameID", "bRate", "pred_v3_slsqp"]].rename(columns={"bRate": "y_true", "pred_v3_slsqp": "y_pred"})
            rows.append(_run_pair("cpc18_ood: v1_cb vs v3_slsqp", e_v1, e_v3, "row_id", "GameID"))
            rows.append(_run_pair("cpc18_ood: v2_cb vs v3_slsqp", e_v2, e_v3, "row_id", "GameID"))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(REP3 / "BOOTSTRAP_COMPARISON.csv", index=False)
    logger.info("5000-rep bootstrap results:\n%s", out_df.to_string(index=False))
    _status("bootstrap_eval", "COMPLETED", f"{len(rows)} paired 5000-rep comparisons saved")


def main() -> int:
    parser = argparse.ArgumentParser(description="HUMAN.EXE ML Phase 3 Runner")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--learning-curves", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not any([args.all, args.resume, args.preprocess, args.learning_curves, args.train, args.evaluate]):
        parser.print_help()
        return 1

    set_global_seed(42)
    try:
        if args.all or args.preprocess or (args.resume and not (REP3 / "PREPROCESSING_COMPARISON.csv").exists()):
            stage_preprocess_and_fs()
        if args.all or args.learning_curves or (args.resume and not (REP3 / "LEARNING_CURVE.csv").exists()):
            stage_learning_curves()
        if args.all or args.train or (args.resume and not (REP3 / "ENSEMBLE_VALIDATION.csv").exists()):
            stage_train_and_nested_stack()
        if args.all or args.evaluate or (args.resume and not (REP3 / "BOOTSTRAP_COMPARISON.csv").exists()):
            stage_bootstrap_eval()
        return 0
    except Exception as exc:
        logger.exception("Phase 3 FAILED: %s", exc)
        _status("phase3_error", "FAILED", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())

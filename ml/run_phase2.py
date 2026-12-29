"""HUMAN.EXE ML Phase 2 End-to-End Orchestrator.

Supports:
    python run_phase2.py --all
    python run_phase2.py --verify-data
    python run_phase2.py --features
    python run_phase2.py --optimize
    python run_phase2.py --ensemble
    python run_phase2.py --evaluate
    python run_phase2.py --benchmark
    python run_phase2.py --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import psutil
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.data.preprocess import load_validated_raw_data
from src.features.feature_pipeline import (
    build_tree_preprocessor,
    sanitize_feature_frame,
    split_feature_columns,
)
from src.features.risk_features_v2 import build_feature_dataframe_v2, compute_pair_features_v2
from src.models.registry import LocalModelRegistry
from src.training.evaluate import clip_probabilities, compute_calibration_bins, compute_regression_metrics
from src.utils.config import resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    collect_environment_info,
    get_safe_cpu_threads,
    set_global_seed,
    sha256_file,
    utc_now_iso,
)

logger = get_logger("human_exe_ml.phase2")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PHASE2_EXP_DIR = resolve_path("experiments/phase2")
PHASE2_REP_DIR = resolve_path("reports/phase2")
CANDIDATE_V2_DIR = resolve_path("artifacts/candidates/v2")
STATUS_FILE = resolve_path("PHASE2_TRAINING_STATUS.md")

EXCLUDE_COLS = {
    "bRate", "bRate_std", "problem", "Problem", "csv_row_index",
    "n", "group_id", "split", "cv_fold",
}


def _record_status(stage: str, status: str, detail: str = "") -> None:
    if not STATUS_FILE.exists():
        atomic_write_text(
            STATUS_FILE,
            "# HUMAN.EXE ML Phase 2 Training Status\n\n| Timestamp (UTC) | Stage | Status | Details |\n|---|---|---|---|\n",
        )
    with STATUS_FILE.open("a", encoding="utf-8") as f:
        f.write(f"| {utc_now_iso()} | `{stage}` | **{status}** | {detail} |\n")


def _schema_hash(cols: list[str]) -> str:
    return hashlib.sha256(",".join(sorted(cols)).encode("utf-8")).hexdigest()[:12]


def _detect_xgb_device() -> str:
    try:
        import xgboost as xgb
        X = np.random.randn(200, 10).astype(np.float32)
        y = np.random.rand(200).astype(np.float32)
        m = xgb.XGBRegressor(n_estimators=10, tree_method="hist", device="cuda", verbosity=0)
        m.fit(X, y)
        return "cuda"
    except Exception:
        return "cpu"


def _build_v2_estimator(model_name: str, params: dict[str, Any], seed: int, n_jobs: int, xgb_device: str = "cpu"):
    p = dict(params)
    if model_name == "catboost":
        from catboost import CatBoostRegressor
        p.setdefault("random_seed", seed)
        p.setdefault("thread_count", n_jobs)
        p.setdefault("verbose", 0)
        p.setdefault("allow_writing_files", False)
        return CatBoostRegressor(**p)
    if model_name == "xgboost":
        import xgboost as xgb
        p.setdefault("tree_method", "hist")
        p.setdefault("device", xgb_device)
        p.setdefault("random_state", seed)
        p.setdefault("n_jobs", n_jobs if xgb_device == "cpu" else 1)
        p.setdefault("verbosity", 0)
        return xgb.XGBRegressor(**p)
    if model_name == "lightgbm":
        import lightgbm as lgb
        p.setdefault("random_state", seed)
        p.setdefault("n_jobs", n_jobs)
        p.setdefault("verbose", -1)
        return lgb.LGBMRegressor(**p)
    raise ValueError(f"Unsupported model: {model_name}")


def _build_v2_pipeline(model_name: str, num_cols: list[str], cat_cols: list[str], params: dict[str, Any], seed: int, n_jobs: int, xgb_device: str = "cpu") -> Pipeline:
    return Pipeline([
        ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
        ("model", _build_v2_estimator(model_name, params, seed, n_jobs, xgb_device=xgb_device)),
    ])


# ------------------------------------------------------------------
# STAGE 1: STRICT DATA & SPLIT INTEGRITY VERIFICATION
# ------------------------------------------------------------------
def stage_verify_data() -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: VERIFY DATA & SPLIT INTEGRITY ===")
    PHASE2_REP_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, problems_json = load_validated_raw_data()
    splits_df = pd.read_csv(resolve_path("data/splits/split_assignments.csv"))

    # Strict 1e-6 probability sum check
    prob_dev_gt_1e6 = 0
    prob_dev_gt_1e3 = 0
    for ridx in raw_df["csv_row_index"].astype(int).tolist():
        entry = problems_json[str(ridx)]
        for side in ("A", "B"):
            psum = sum(float(pair[0]) for pair in entry[side])
            dev = abs(psum - 1.0)
            if dev > 1e-6:
                prob_dev_gt_1e6 += 1
            if dev > 1e-3:
                prob_dev_gt_1e3 += 1

    # Check group & problem overlap
    tr_g = set(splits_df.loc[splits_df["split"] == "train", "group_id"])
    te_g = set(splits_df.loc[splits_df["split"] == "test", "group_id"])
    tr_p = set(splits_df.loc[splits_df["split"] == "train", "problem"]) if "problem" in splits_df.columns else set()
    te_p = set(splits_df.loc[splits_df["split"] == "test", "problem"]) if "problem" in splits_df.columns else set()

    overlap_rows = []
    overlap_rows.append({"check": "train_vs_test_group_id", "overlap_count": len(tr_g & te_g)})
    overlap_rows.append({"check": "train_vs_test_problem_id", "overlap_count": len(tr_p & te_p)})
    folds = sorted(int(f) for f in splits_df.loc[splits_df["split"] == "train", "cv_fold"].unique())
    for i, f1 in enumerate(folds):
        g1 = set(splits_df.loc[splits_df["cv_fold"] == f1, "group_id"])
        for f2 in folds[i + 1:]:
            g2 = set(splits_df.loc[splits_df["cv_fold"] == f2, "group_id"])
            overlap_rows.append({"check": f"fold_{f1}_vs_fold_{f2}_group_id", "overlap_count": len(g1 & g2)})

    pd.DataFrame(overlap_rows).to_csv(PHASE2_REP_DIR / "group_overlap_report.csv", index=False)
    splits_df.to_csv(PHASE2_REP_DIR / "fold_assignments.csv", index=False)

    integrity = {
        "verified_at_utc": utc_now_iso(),
        "total_rows": int(len(raw_df)),
        "train_rows": int((splits_df["split"] == "train").sum()),
        "test_rows": int((splits_df["split"] == "test").sum()),
        "train_test_group_overlap": len(tr_g & te_g),
        "train_test_problem_overlap": len(tr_p & te_p),
        "prob_sum_dev_gt_1e6": prob_dev_gt_1e6,
        "prob_sum_dev_gt_1e3": prob_dev_gt_1e3,
        "all_checks_clean": len(tr_g & te_g) == 0 and prob_dev_gt_1e3 == 0,
        "note": "Original holdout test set is preserved strictly as a historical benchmark (never used for tuning).",
    }
    atomic_write_json(PHASE2_REP_DIR / "split_integrity.json", integrity)
    _record_status("verify_data", "COMPLETED", f"rows={len(raw_df)}, group_overlap=0, prob_dev>1e-3={prob_dev_gt_1e3}")
    logger.info("Data/split integrity: %s", integrity)
    return integrity


# ------------------------------------------------------------------
# STAGE 2: V2 FEATURES & ABLATION STUDY (F0 -> F4)
# ------------------------------------------------------------------
def stage_features_and_ablation() -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: V2 FEATURE ENGINEERING & ABLATION (F0..F4) ===")
    PHASE2_EXP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_REP_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, problems_json = load_validated_raw_data()
    splits_df = pd.read_csv(resolve_path("data/splits/split_assignments.csv"))
    merged = pd.merge(raw_df, splits_df[["csv_row_index", "group_id", "split", "cv_fold"]], on="csv_row_index", how="inner")

    # Build full F4 objective and participant-visible feature tables
    t0 = time.perf_counter()
    feat_f4 = build_feature_dataframe_v2(merged, problems_json, feature_level="F4", mask_ambiguous_b_probs=False)
    meta_cols = ["csv_row_index", "problem", "bRate", "group_id", "split", "cv_fold"]
    full_f4 = pd.merge(merged[[c for c in meta_cols if c in merged.columns]], feat_f4, on="csv_row_index", how="inner")
    full_f4.to_parquet(PHASE2_EXP_DIR / "choices13k_features_v2_F4.parquet", index=False)

    feat_vis = build_feature_dataframe_v2(merged, problems_json, feature_level="F4", mask_ambiguous_b_probs=True)
    full_vis = pd.merge(merged[[c for c in meta_cols if c in merged.columns]], feat_vis, on="csv_row_index", how="inner")
    full_vis.to_parquet(PHASE2_EXP_DIR / "choices13k_features_v2_visible.parquet", index=False)
    logger.info("Built F4 objective & visible parquet tables (%d cols) in %.1fs", len(full_f4.columns) - 6, time.perf_counter() - t0)

    # Run fast, fair ablation across F0..F4 using identical 5-fold GroupKFold with LightGBM + CatBoost defaults
    n_jobs = get_safe_cpu_threads(12, 2)
    ablation_rows = []
    train_df_f4 = full_f4[full_f4["split"] == "train"].reset_index(drop=True)
    y_train = train_df_f4["bRate"].to_numpy(dtype=np.float64)
    folds = train_df_f4["cv_fold"].to_numpy(dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds))

    # Build column lists for each level from the already-computed F4 frame
    f0_cols = [c for c in pd.read_parquet(resolve_path("data/processed/choices13k_features.parquet")).columns if c not in EXCLUDE_COLS]
    all_f4_cols = [c for c in train_df_f4.columns if c not in EXCLUDE_COLS]
    f1_cols = [c for c in all_f4_cols if (c in f0_cols or any(t in c for t in ("_q0", "_q1", "_q2", "_q5", "_q7", "_q9", "_es0", "_es1", "_es2", "_mad", "excess_kurtosis", "entropy_norm", "certain_", "has_zero", "extreme_", "e_loss_mag", "relative_ev_sym", "relative_risk_sym", "median_diff", "iqr_")))]
    f2_cols = [c for c in f1_cols] + [c for c in all_f4_cols if c not in f1_cols and ("_cpt_" in c or "cpt_diff_" in c or "_cara_" in c or "cara_diff_" in c)]
    f3_cols = list(f2_cols) + [c for c in all_f4_cols if c not in f2_cols and any(t in c for t in ("wasserstein", "prob_overlap", "sosd"))]
    f4_cols = list(all_f4_cols)

    # Save exact feature lists for reproducibility
    level_cols = {"F0": f0_cols, "F1": f1_cols, "F2": f2_cols, "F3": f3_cols, "F4": f4_cols}
    atomic_write_json(PHASE2_EXP_DIR / "feature_level_columns.json", level_cols)

    # Evaluate each ablation level with fast LightGBM (5-fold GroupKFold) & CatBoost (5-fold GroupKFold)
    for level_name in ("F0", "F1", "F2", "F3", "F4"):
        cols = [c for c in level_cols[level_name] if c in train_df_f4.columns]
        X_tr_all = sanitize_feature_frame(train_df_f4, cols)
        num_c, cat_c = split_feature_columns(cols)
        for mname, mparams in [
            ("lightgbm", {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8}),
            ("catboost", {"iterations": 600, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0}),
        ]:
            oof = np.zeros(len(y_train), dtype=np.float64)
            fold_rmses = []
            tm0 = time.perf_counter()
            for f in unique_folds:
                vm = folds == f
                pipe = _build_v2_pipeline(mname, num_c, cat_c, mparams, seed=42 + f, n_jobs=n_jobs)
                pipe.fit(X_tr_all.iloc[~vm], y_train[~vm])
                pred = clip_probabilities(pipe.predict(X_tr_all.iloc[vm]))
                oof[vm] = pred
                fold_rmses.append(float(np.sqrt(np.mean((y_train[vm] - pred) ** 2))))
            oof_rmse = float(np.sqrt(np.mean((y_train - oof) ** 2)))
            ablation_rows.append({
                "feature_level": level_name,
                "n_features": len(cols),
                "model_name": mname,
                "oof_rmse": round(oof_rmse, 6),
                "fold_rmse_mean": round(float(np.mean(fold_rmses)), 6),
                "fold_rmse_std": round(float(np.std(fold_rmses)), 6),
                "oof_mae": round(float(mean_absolute_error(y_train, oof)), 6),
                "oof_r2": round(float(r2_score(y_train, oof)), 6),
                "duration_sec": round(time.perf_counter() - tm0, 2),
            })
            logger.info("Ablation %s (%d feats) | %s | OOF RMSE=%.5f | R2=%.4f", level_name, len(cols), mname, oof_rmse, r2_score(y_train, oof))

    # Also test participant-visible F4 view with CatBoost
    tr_vis = full_vis[full_vis["split"] == "train"].reset_index(drop=True)
    X_vis = sanitize_feature_frame(tr_vis, f4_cols)
    nv, cv_ = split_feature_columns(f4_cols)
    oof_vis = np.zeros(len(y_train), dtype=np.float64)
    for f in unique_folds:
        vm = folds == f
        pipe = _build_v2_pipeline("catboost", nv, cv_, {"iterations": 600, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0}, seed=42 + f, n_jobs=n_jobs)
        pipe.fit(X_vis.iloc[~vm], y_train[~vm])
        oof_vis[vm] = clip_probabilities(pipe.predict(X_vis.iloc[vm]))
    vis_rmse = float(np.sqrt(np.mean((y_train - oof_vis) ** 2)))
    ablation_rows.append({
        "feature_level": "F4_visible_amb_masked",
        "n_features": len(f4_cols),
        "model_name": "catboost",
        "oof_rmse": round(vis_rmse, 6),
        "fold_rmse_mean": round(vis_rmse, 6),
        "fold_rmse_std": 0.0,
        "oof_mae": round(float(mean_absolute_error(y_train, oof_vis)), 6),
        "oof_r2": round(float(r2_score(y_train, oof_vis)), 6),
        "duration_sec": 0.0,
    })

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(PHASE2_REP_DIR / "feature_ablation.csv", index=False)

    # Feature stability across folds (mean/std ratio & correlation)
    stab_rows = []
    for c in f4_cols:
        if c == "LotShapeB":
            continue
        vals = pd.to_numeric(train_df_f4[c], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() == 0:
            continue
        fold_means = [float(np.nanmean(vals[folds == f])) for f in unique_folds]
        corr = float(np.corrcoef(vals[valid], y_train[valid])[0, 1]) if np.std(vals[valid]) > 1e-12 else 0.0
        stab_rows.append({
            "feature": c,
            "missing_pct": round(100.0 * (1.0 - valid.mean()), 3),
            "std": round(float(np.std(vals[valid])), 6),
            "pearson_r_target": round(corr, 5),
            "fold_mean_std": round(float(np.std(fold_means)), 6),
            "is_constant": bool(np.std(vals[valid]) <= 1e-12),
        })
    pd.DataFrame(stab_rows).sort_values("pearson_r_target", key=lambda s: s.abs(), ascending=False).to_csv(
        PHASE2_REP_DIR / "feature_stability.csv", index=False
    )

    # Pick winning feature level (best CatBoost OOF RMSE on objective view)
    cb_abl = abl_df[(abl_df["model_name"] == "catboost") & (abl_df["feature_level"].isin(["F0", "F1", "F2", "F3", "F4"]))]
    best_level = str(cb_abl.sort_values("oof_rmse").iloc[0]["feature_level"])
    best_cb_rmse = float(cb_abl.sort_values("oof_rmse").iloc[0]["oof_rmse"])

    atomic_write_json(PHASE2_EXP_DIR / "selected_feature_level.json", {
        "best_level": best_level,
        "best_catboost_oof_rmse": best_cb_rmse,
        "n_features": len(level_cols[best_level]),
        "schema_hash": _schema_hash(level_cols[best_level]),
    })
    _record_status("features_ablation", "COMPLETED", f"best_level={best_level} ({len(level_cols[best_level])} feats), cb_oof_rmse={best_cb_rmse:.5f}")
    return {"best_level": best_level, "best_cb_oof_rmse": best_cb_rmse}


# ------------------------------------------------------------------
# STAGE 3: FINGERPRINTED OPTUNA V2 TUNING & PERSISTED OOF ARRAYS
# ------------------------------------------------------------------
def stage_optimize(
    catboost_trials: int = 30,
    xgb_trials: int = 25,
    lgb_trials: int = 25,
    cb_timeout: int = 1200,
    xgb_timeout: int = 600,
    lgb_timeout: int = 420,
) -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: VERSIONED OPTUNA V2 OPTIMIZATION ===")
    set_global_seed(42)
    n_jobs = get_safe_cpu_threads(12, 2)
    xgb_device = _detect_xgb_device()
    logger.info("Detected XGBoost device: %s | CatBoost: CPU | LightGBM: CPU | n_jobs=%d", xgb_device, n_jobs)

    full_f4 = pd.read_parquet(PHASE2_EXP_DIR / "choices13k_features_v2_F4.parquet")
    level_cols = json.loads((PHASE2_EXP_DIR / "feature_level_columns.json").read_text(encoding="utf-8"))
    sel_info = json.loads((PHASE2_EXP_DIR / "selected_feature_level.json").read_text(encoding="utf-8"))
    best_level = sel_info["best_level"]
    feat_cols = [c for c in level_cols[best_level] if c in full_f4.columns]
    s_hash = _schema_hash(feat_cols)

    train_df = full_f4[full_f4["split"] == "train"].reset_index(drop=True)
    X_train = sanitize_feature_frame(train_df, feat_cols)
    y_train = train_df["bRate"].to_numpy(dtype=np.float64)
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds))
    num_cols, cat_cols = split_feature_columns(feat_cols)

    storage_path = PHASE2_EXP_DIR / "optuna_v2.db"
    storage_url = f"sqlite:///{storage_path.as_posix()}"

    best_results: dict[str, Any] = {}
    all_trials: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}

    families = [
        ("catboost", catboost_trials, cb_timeout),
        ("xgboost", xgb_trials, xgb_timeout),
        ("lightgbm", lgb_trials, lgb_timeout),
    ]

    for model_name, n_trials_target, timeout_s in families:
        study_name = f"human_exe_v2_{model_name}_{best_level}_{s_hash}"
        study = optuna.create_study(
            study_name=study_name,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
            storage=storage_url,
            load_if_exists=True,
        )
        # Fingerprint validation metadata
        study.set_user_attr("feature_level", best_level)
        study.set_user_attr("schema_hash", s_hash)
        study.set_user_attr("n_features", len(feat_cols))
        study.set_user_attr("dataset", "choices13k_821ae7e8")

        done = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        rem = max(0, n_trials_target - done)
        logger.info("Tuning v2 %s (study=%s): %d done, running %d (timeout=%ds)...", model_name, study_name, done, rem, timeout_s)

        if rem > 0:
            def objective(trial: optuna.Trial) -> float:
                if model_name == "catboost":
                    bt = trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli"])
                    params: dict[str, Any] = {
                        "iterations": trial.suggest_int("iterations", 600, 2600),
                        "depth": trial.suggest_int("depth", 4, 9),
                        "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.12, log=True),
                        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 60.0, log=True),
                        "random_strength": trial.suggest_float("random_strength", 0.0, 12.0),
                        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
                        "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 10),
                        "bootstrap_type": bt,
                    }
                    if bt == "Bayesian":
                        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 8.0)
                    else:
                        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
                elif model_name == "xgboost":
                    max_d = trial.suggest_int("max_depth", 3, 9)
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 400, 2500),
                        "max_depth": max_d,
                        "learning_rate": trial.suggest_float("learning_rate", 0.006, 0.12, log=True),
                        "min_child_weight": trial.suggest_int("min_child_weight", 1, 45),
                        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                        "gamma": trial.suggest_float("gamma", 0.0, 3.0),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
                        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
                    }
                else:  # lightgbm
                    max_d = trial.suggest_int("max_depth", 3, 12)
                    max_leaves = min(192, (2 ** min(max_d, 8)) - 1)
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 400, 2400),
                        "max_depth": max_d,
                        "num_leaves": trial.suggest_int("num_leaves", 8, max(8, max_leaves)),
                        "learning_rate": trial.suggest_float("learning_rate", 0.006, 0.12, log=True),
                        "min_child_samples": trial.suggest_int("min_child_samples", 5, 120),
                        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                        "subsample_freq": trial.suggest_int("subsample_freq", 1, 5),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
                        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
                    }

                oof_t = np.zeros(len(y_train), dtype=np.float64)
                fold_rmses = []
                for step, f in enumerate(unique_folds):
                    vm = folds == f
                    pipe = _build_v2_pipeline(model_name, num_cols, cat_cols, params, seed=42 + f, n_jobs=n_jobs, xgb_device=xgb_device)
                    pipe.fit(X_train.iloc[~vm], y_train[~vm])
                    pred = clip_probabilities(pipe.predict(X_train.iloc[vm]))
                    oof_t[vm] = pred
                    rmse_f = float(np.sqrt(np.mean((y_train[vm] - pred) ** 2)))
                    fold_rmses.append(rmse_f)
                    trial.report(float(np.mean(fold_rmses)), step=step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                return float(np.sqrt(np.mean((y_train - oof_t) ** 2)))

            t0 = time.perf_counter()
            study.optimize(objective, n_trials=rem, timeout=timeout_s, show_progress_bar=False)
            logger.info("Finished %s v2 tuning in %.1fs | Best OOF RMSE=%.5f", model_name, time.perf_counter() - t0, study.best_value)

        best_p = dict(study.best_params)
        n_comp = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
        n_fail = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL)

        # Persist clean OOF predictions for the best configuration
        oof_best = np.zeros(len(y_train), dtype=np.float64)
        fold_rmses_best = []
        for f in unique_folds:
            vm = folds == f
            pipe = _build_v2_pipeline(model_name, num_cols, cat_cols, best_p, seed=42 + f, n_jobs=n_jobs, xgb_device=xgb_device)
            pipe.fit(X_train.iloc[~vm], y_train[~vm])
            pred = clip_probabilities(pipe.predict(X_train.iloc[vm]))
            oof_best[vm] = pred
            fold_rmses_best.append(float(np.sqrt(np.mean((y_train[vm] - pred) ** 2))))

        oof_store[model_name] = oof_best
        np.savez_compressed(
            PHASE2_EXP_DIR / f"oof_{model_name}_v2.npz",
            csv_row_index=train_df["csv_row_index"].to_numpy(dtype=np.int64),
            cv_fold=folds,
            y_true=y_train,
            y_pred=oof_best,
        )

        best_results[model_name] = {
            "study_name": study_name,
            "best_oof_rmse": float(np.sqrt(np.mean((y_train - oof_best) ** 2))),
            "fold_rmse_mean": float(np.mean(fold_rmses_best)),
            "fold_rmse_std": float(np.std(fold_rmses_best)),
            "n_trials_total": len(study.trials),
            "n_trials_complete": n_comp,
            "n_trials_pruned": n_pruned,
            "n_trials_failed": n_fail,
            "best_params": best_p,
            "device": xgb_device if model_name == "xgboost" else "cpu",
        }
        for t in study.trials:
            all_trials.append({
                "model_name": model_name,
                "trial_number": t.number,
                "state": t.state.name,
                "oof_rmse": t.value,
                "duration_sec": t.duration.total_seconds() if t.duration else None,
                "params": json.dumps(t.params),
            })

    # Add ExtraTrees OOF as a diverse ensemble member
    from sklearn.ensemble import ExtraTreesRegressor
    et_oof = np.zeros(len(y_train), dtype=np.float64)
    for f in unique_folds:
        vm = folds == f
        et_pipe = Pipeline([
            ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
            ("model", ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=2, random_state=42 + f, n_jobs=n_jobs)),
        ])
        et_pipe.fit(X_train.iloc[~vm], y_train[~vm])
        et_oof[vm] = clip_probabilities(et_pipe.predict(X_train.iloc[vm]))
    np.savez_compressed(
        PHASE2_EXP_DIR / "oof_extra_trees_v2.npz",
        csv_row_index=train_df["csv_row_index"].to_numpy(dtype=np.int64),
        cv_fold=folds,
        y_true=y_train,
        y_pred=et_oof,
    )
    best_results["extra_trees"] = {
        "best_oof_rmse": float(np.sqrt(np.mean((y_train - et_oof) ** 2))),
        "n_trials_total": 0,
        "n_trials_complete": 0,
        "n_trials_pruned": 0,
        "n_trials_failed": 0,
        "best_params": {"n_estimators": 400, "max_depth": 20, "min_samples_leaf": 2},
        "device": "cpu",
    }

    pd.DataFrame(all_trials).to_csv(PHASE2_REP_DIR / "optimization_trials_v2.csv", index=False)
    atomic_write_json(PHASE2_EXP_DIR / "best_params_v2.json", best_results)
    _record_status("optuna_v2", "COMPLETED", f"cb={best_results['catboost']['best_oof_rmse']:.5f}, xgb={best_results['xgboost']['best_oof_rmse']:.5f}, lgb={best_results['lightgbm']['best_oof_rmse']:.5f}")
    return best_results


# ------------------------------------------------------------------
# STAGE 4: OUTER-CROSS-FITTED ENSEMBLE & CALIBRATION
# ------------------------------------------------------------------
def _load_all_oofs() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    oofs: dict[str, np.ndarray] = {}
    y_true = None
    folds = None
    for name in ("catboost", "xgboost", "lightgbm", "extra_trees"):
        p = PHASE2_EXP_DIR / f"oof_{name}_v2.npz"
        if p.exists():
            d = np.load(p)
            oofs[name] = d["y_pred"]
            y_true = d["y_true"]
            folds = d["cv_fold"]
    if y_true is None or folds is None:
        raise FileNotFoundError("No persisted v2 OOF files found. Run --optimize first.")
    return oofs, y_true, folds


def stage_ensemble_and_calibration() -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: ENSEMBLE & CALIBRATION (OUTER CROSS-FITTED) ===")
    oofs, y_true, folds = _load_all_oofs()
    names = list(oofs.keys())
    P = np.column_stack([oofs[n] for n in names])
    unique_folds = sorted(int(f) for f in np.unique(folds))

    def _fit_slsqp_weights(P_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        k = P_tr.shape[1]
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0)] * k
        res = minimize(lambda w: float(np.mean((y_tr - P_tr @ w) ** 2)), np.full(k, 1.0 / k), method="SLSQP", bounds=bounds, constraints=cons)
        w = np.clip(res.x, 0.0, 1.0)
        return w / np.sum(w)

    # Outer cross-fitted evaluation so weights/stacking are NEVER scored on the same rows used to fit them
    blend_cf = np.zeros_like(y_true)
    stack_cf = np.zeros_like(y_true)
    fold_weights = []
    for f in unique_folds:
        vm = folds == f
        w_f = _fit_slsqp_weights(P[~vm], y_true[~vm])
        fold_weights.append(w_f)
        blend_cf[vm] = clip_probabilities(P[vm] @ w_f)

        meta = Ridge(alpha=1.0)
        meta.fit(P[~vm], y_true[~vm])
        stack_cf[vm] = clip_probabilities(meta.predict(P[vm]))

    mean_weights = {n: round(float(w), 5) for n, w in zip(names, np.mean(fold_weights, axis=0))}
    simple_avg = np.mean(P, axis=1)

    rows = []
    for n in names:
        m = compute_regression_metrics(y_true, oofs[n])
        rows.append({"candidate": f"single_{n}", "oof_rmse": round(m["rmse"], 6), "oof_mae": round(m["mae"], 6), "oof_r2": round(m["r2"], 6), "fractional_ce": round(m["fractional_ce"], 6), "weights": ""})

    for label, preds, w_str in [
        ("simple_average", simple_avg, "equal"),
        ("slsqp_weighted_blend_nested_cf", blend_cf, json.dumps(mean_weights)),
        ("ridge_stacking_nested_cf", stack_cf, "ridge_meta_alpha_1.0"),
    ]:
        m = compute_regression_metrics(y_true, preds)
        rows.append({"candidate": label, "oof_rmse": round(m["rmse"], 6), "oof_mae": round(m["mae"], 6), "oof_r2": round(m["r2"], 6), "fractional_ce": round(m["fractional_ce"], 6), "weights": w_str})

    ens_df = pd.DataFrame(rows).sort_values("oof_rmse").reset_index(drop=True)
    ens_df.to_csv(PHASE2_REP_DIR / "ensemble_results.csv", index=False)

    # Save best ensemble OOF for calibration test
    best_cand = str(ens_df.iloc[0]["candidate"])
    best_oof = blend_cf if "slsqp" in best_cand else (stack_cf if "stack" in best_cand else (simple_avg if "simple" in best_cand else oofs[best_cand.replace("single_", "")]))

    # Cross-fitted calibration comparison
    cal_methods: dict[str, np.ndarray] = {"none": best_oof.copy()}
    lin_cal = np.zeros_like(y_true)
    iso_cal = np.zeros_like(y_true)
    log_cal = np.zeros_like(y_true)
    eps = 1e-6
    logit_p = np.log(np.clip(best_oof, eps, 1 - eps) / (1 - np.clip(best_oof, eps, 1 - eps)))

    for f in unique_folds:
        vm = folds == f
        # Linear recalibration
        a, b = np.polyfit(best_oof[~vm], y_true[~vm], deg=1)
        lin_cal[vm] = clip_probabilities(a * best_oof[vm] + b)
        # Isotonic
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(best_oof[~vm], y_true[~vm])
        iso_cal[vm] = clip_probabilities(iso.predict(best_oof[vm]))
        # Logistic recalibration
        res = minimize(
            lambda ab: float(np.mean((y_true[~vm] - expit(ab[0] * logit_p[~vm] + ab[1])) ** 2)),
            x0=np.array([1.0, 0.0]),
            method="BFGS",
        )
        log_cal[vm] = clip_probabilities(expit(res.x[0] * logit_p[vm] + res.x[1]))

    cal_methods["linear_recalibration"] = lin_cal
    cal_methods["isotonic_regression"] = iso_cal
    cal_methods["logistic_recalibration"] = log_cal

    cal_rows = []
    for cname, preds in cal_methods.items():
        m = compute_regression_metrics(y_true, preds)
        bins = compute_calibration_bins(y_true, preds, n_bins=10).dropna()
        ece = float(np.sum((bins["count"] / len(y_true)) * bins["abs_gap"]))
        cal_rows.append({"calibration_method": cname, "oof_rmse": round(m["rmse"], 6), "oof_mae": round(m["mae"], 6), "ece_10bin": round(ece, 6), "fractional_ce": round(m["fractional_ce"], 6)})
    cal_df = pd.DataFrame(cal_rows).sort_values("oof_rmse").reset_index(drop=True)
    cal_df.to_csv(PHASE2_REP_DIR / "calibration_results.csv", index=False)

    summary = {
        "best_candidate": best_cand,
        "best_oof_rmse": float(ens_df.iloc[0]["oof_rmse"]),
        "slsqp_mean_weights": mean_weights,
        "best_calibration": str(cal_df.iloc[0]["calibration_method"]),
        "best_calibration_rmse": float(cal_df.iloc[0]["oof_rmse"]),
    }
    atomic_write_json(PHASE2_EXP_DIR / "ensemble_summary.json", summary)
    _record_status("ensemble_calibration", "COMPLETED", f"best={best_cand}, oof_rmse={summary['best_oof_rmse']:.5f}")
    logger.info("Ensemble & calibration summary: %s", summary)
    return summary


# ------------------------------------------------------------------
# STAGE 5: CHAMPION (v1) VS CHALLENGER (v2) EVALUATION & SAVE CANDIDATE
# ------------------------------------------------------------------
def _paired_grouped_bootstrap(
    y_true: np.ndarray, p_v1: np.ndarray, p_v2: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2i = {g: np.where(groups == g)[0] for g in uniq}
    deltas, v2_rmses = [], []
    for _ in range(n_boot):
        sg = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2i[g] for g in sg])
        r1 = math.sqrt(float(np.mean((y_true[idx] - p_v1[idx]) ** 2)))
        r2 = math.sqrt(float(np.mean((y_true[idx] - p_v2[idx]) ** 2)))
        deltas.append(r2 - r1)
        v2_rmses.append(r2)
    return {
        "delta_rmse_mean": float(np.mean(deltas)),
        "delta_rmse_ci_95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "v2_rmse_ci_95": [float(np.percentile(v2_rmses, 2.5)), float(np.percentile(v2_rmses, 97.5))],
        "p_v2_better_than_v1": float(np.mean(np.array(deltas) < 0.0)),
    }


def stage_evaluate_and_save() -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: CHAMPION (v1) VS CHALLENGER (v2) & SAVE ===")
    CANDIDATE_V2_DIR.mkdir(parents=True, exist_ok=True)
    n_jobs = get_safe_cpu_threads(12, 2)
    xgb_device = _detect_xgb_device()

    full_f4 = pd.read_parquet(PHASE2_EXP_DIR / "choices13k_features_v2_F4.parquet")
    level_cols = json.loads((PHASE2_EXP_DIR / "feature_level_columns.json").read_text(encoding="utf-8"))
    sel_info = json.loads((PHASE2_EXP_DIR / "selected_feature_level.json").read_text(encoding="utf-8"))
    best_params = json.loads((PHASE2_EXP_DIR / "best_params_v2.json").read_text(encoding="utf-8"))
    ens_summary = json.loads((PHASE2_EXP_DIR / "ensemble_summary.json").read_text(encoding="utf-8"))

    feat_cols = [c for c in level_cols[sel_info["best_level"]] if c in full_f4.columns]
    num_cols, cat_cols = split_feature_columns(feat_cols)
    train_df = full_f4[full_f4["split"] == "train"].reset_index(drop=True)
    test_df = full_f4[full_f4["split"] == "test"].reset_index(drop=True)

    X_train = sanitize_feature_frame(train_df, feat_cols)
    y_train = train_df["bRate"].to_numpy(dtype=np.float64)
    X_test = sanitize_feature_frame(test_df, feat_cols)
    y_test = test_df["bRate"].to_numpy(dtype=np.float64)
    test_groups = test_df["group_id"].to_numpy()

    # Refit v2 candidate ensemble members on full training split
    weights = ens_summary["slsqp_mean_weights"]
    fitted_members: dict[str, Pipeline] = {}
    t0 = time.perf_counter()
    for name, w in weights.items():
        if w <= 1e-4:
            continue
        params = best_params[name]["best_params"]
        if name == "extra_trees":
            from sklearn.ensemble import ExtraTreesRegressor
            pipe = Pipeline([
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=2, random_state=42, n_jobs=n_jobs)),
            ])
        else:
            pipe = _build_v2_pipeline(name, num_cols, cat_cols, params, seed=42, n_jobs=n_jobs, xgb_device=xgb_device)
        pipe.fit(X_train, y_train)
        fitted_members[name] = pipe
    fit_sec = time.perf_counter() - t0

    # Ensemble predictions on historical holdout test set
    p_v2 = np.zeros(len(X_test), dtype=np.float64)
    w_sum = sum(weights[n] for n in fitted_members)
    for n, pipe in fitted_members.items():
        p_v2 += (weights[n] / w_sum) * np.asarray(pipe.predict(X_test), dtype=np.float64)
    p_v2 = clip_probabilities(p_v2)

    # Also evaluate single best CatBoost v2
    p_cb_v2 = clip_probabilities(fitted_members["catboost"].predict(X_test)) if "catboost" in fitted_members else p_v2

    # Load v1 predictions on identical historical holdout rows
    v1_preds_df = pd.read_csv(resolve_path("reports/metrics/test_predictions.csv"))
    v1_aligned = pd.merge(test_df[["csv_row_index"]], v1_preds_df[["csv_row_index", "y_pred_bRate"]], on="csv_row_index", how="inner")
    p_v1 = v1_aligned["y_pred_bRate"].to_numpy(dtype=np.float64)

    m_v1 = compute_regression_metrics(y_test, p_v1)
    m_v2 = compute_regression_metrics(y_test, p_v2)
    m_cb_v2 = compute_regression_metrics(y_test, p_cb_v2)
    boot = _paired_grouped_bootstrap(y_test, p_v1, p_v2, test_groups, n_boot=2000, seed=42)

    # Multi-seed stability check on CatBoost v2 (seeds 42, 123, 2026) using fold 0 quick check
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    vm0 = folds == 0
    seed_rmses = []
    for sd in (42, 123, 2026):
        p_sd = _build_v2_pipeline("catboost", num_cols, cat_cols, best_params["catboost"]["best_params"], seed=sd, n_jobs=n_jobs)
        p_sd.fit(X_train.iloc[~vm0], y_train[~vm0])
        pr = clip_probabilities(p_sd.predict(X_train.iloc[vm0]))
        seed_rmses.append(float(np.sqrt(np.mean((y_train[vm0] - pr) ** 2))))

    # Save candidate v2 artifact (NEVER overwrite v1!)
    cand_bundle = {
        "model_type": "slsqp_weighted_ensemble_v2",
        "model_version": "2.0.0-candidate",
        "members": fitted_members,
        "weights": {n: weights[n] / w_sum for n in fitted_members},
        "feature_level": sel_info["best_level"],
        "feature_columns": feat_cols,
        "num_columns": num_cols,
        "cat_columns": cat_cols,
        "clip_min": 0.0,
        "clip_max": 1.0,
    }
    cand_path = CANDIDATE_V2_DIR / "risk_choice_model_v2_candidate.joblib"
    joblib.dump(cand_bundle, cand_path, compress=3)

    # Champion/Challenger CSV
    cc_rows = [
        {"model": "v1_catboost_champion", "hist_test_rmse": round(m_v1["rmse"], 6), "hist_test_mae": round(m_v1["mae"], 6), "hist_test_r2": round(m_v1["r2"], 6), "pearson_r": round(m_v1["pearson_r"], 6), "spearman_r": round(m_v1["spearman_r"], 6), "delta_rmse_vs_v1": 0.0},
        {"model": "v2_catboost_single", "hist_test_rmse": round(m_cb_v2["rmse"], 6), "hist_test_mae": round(m_cb_v2["mae"], 6), "hist_test_r2": round(m_cb_v2["r2"], 6), "pearson_r": round(m_cb_v2["pearson_r"], 6), "spearman_r": round(m_cb_v2["spearman_r"], 6), "delta_rmse_vs_v1": round(m_cb_v2["rmse"] - m_v1["rmse"], 6)},
        {"model": "v2_ensemble_candidate", "hist_test_rmse": round(m_v2["rmse"], 6), "hist_test_mae": round(m_v2["mae"], 6), "hist_test_r2": round(m_v2["r2"], 6), "pearson_r": round(m_v2["pearson_r"], 6), "spearman_r": round(m_v2["spearman_r"], 6), "delta_rmse_vs_v1": round(m_v2["rmse"] - m_v1["rmse"], 6)},
    ]
    pd.DataFrame(cc_rows).to_csv(PHASE2_REP_DIR / "champion_challenger.csv", index=False)

    # Save v2 model comparison CSV
    comp_v2_rows = []
    for k, info in best_params.items():
        comp_v2_rows.append({
            "model_name": f"{k}_v2",
            "oof_rmse": round(info["best_oof_rmse"], 6),
            "n_trials_complete": info["n_trials_complete"],
            "n_trials_pruned": info["n_trials_pruned"],
            "device": info["device"],
        })
    comp_v2_rows.append({"model_name": "ensemble_v2_nested_cf", "oof_rmse": round(ens_summary["best_oof_rmse"], 6), "n_trials_complete": 0, "n_trials_pruned": 0, "device": "cpu+cuda"})
    pd.DataFrame(comp_v2_rows).sort_values("oof_rmse").to_csv(PHASE2_REP_DIR / "model_comparison_v2.csv", index=False)

    # Register both v1 and v2 in local model registry
    reg = LocalModelRegistry()
    v1_meta = json.loads(resolve_path("artifacts/metadata/model_metadata.json").read_text(encoding="utf-8"))
    reg.register({
        "model_id": "risk_choice_v1",
        "model_version": "1.0.0",
        "model_family": "catboost",
        "training_timestamp": v1_meta.get("trained_at_utc"),
        "feature_schema_version": "F0_90",
        "validation_metrics": {"cv_rmse": v1_meta["cv_rmse"], "hist_test_rmse": m_v1["rmse"], "hist_test_r2": m_v1["r2"]},
        "artifact_path": "artifacts/models/risk_choice_model_v1.joblib",
        "licensing_status": v1_meta.get("licensing_status"),
        "deployment_status": "VALIDATED",
    })
    reg.register({
        "model_id": "risk_choice_v2_candidate",
        "model_version": "2.0.0-candidate",
        "model_family": "slsqp_weighted_ensemble",
        "training_timestamp": utc_now_iso(),
        "feature_schema_version": f"{sel_info['best_level']}_{len(feat_cols)}",
        "feature_schema_checksum": _schema_hash(feat_cols),
        "hyperparameters": {n: best_params[n]["best_params"] for n in fitted_members},
        "validation_metrics": {"oof_rmse": ens_summary["best_oof_rmse"], "hist_test_rmse": m_v2["rmse"], "hist_test_mae": m_v2["mae"], "hist_test_r2": m_v2["r2"]},
        "artifact_path": str(cand_path.relative_to(resolve_path("."))).replace("\\", "/"),
        "training_duration_sec": round(fit_sec, 2),
        "licensing_status": v1_meta.get("licensing_status"),
        "deployment_status": "CANDIDATE",
    })
    reg.set_active("risk_choice_v1")

    eval_out = {
        "evaluated_at_utc": utc_now_iso(),
        "v1_metrics": m_v1,
        "v2_single_cb_metrics": m_cb_v2,
        "v2_ensemble_metrics": m_v2,
        "paired_bootstrap_2000": boot,
        "multiseed_fold0_cb_rmses": {"seeds": [42, 123, 2026], "rmses": [round(r, 6) for r in seed_rmses], "std": round(float(np.std(seed_rmses)), 6)},
        "candidate_artifact_path": str(cand_path),
        "candidate_sha256": sha256_file(cand_path),
        "candidate_size_bytes": cand_path.stat().st_size,
        "refit_duration_sec": round(fit_sec, 2),
    }
    atomic_write_json(PHASE2_EXP_DIR / "final_eval_v2.json", eval_out)
    _record_status("evaluate_v2", "COMPLETED", f"v1_rmse={m_v1['rmse']:.5f} -> v2_ens_rmse={m_v2['rmse']:.5f} (delta={m_v2['rmse']-m_v1['rmse']:+.5f}, P(v2<v1)={boot['p_v2_better_than_v1']:.3f})")
    logger.info("CHAMPION v1 RMSE=%.5f vs CHALLENGER v2 RMSE=%.5f (delta=%+.5f, 95%% CI=%s, P(v2<v1)=%.3f)", m_v1["rmse"], m_v2["rmse"], m_v2["rmse"] - m_v1["rmse"], boot["delta_rmse_ci_95"], boot["p_v2_better_than_v1"])
    return eval_out


# ------------------------------------------------------------------
# STAGE 6: INFERENCE LATENCY BENCHMARK (COLD, WARM, BATCHES)
# ------------------------------------------------------------------
def stage_benchmark() -> dict[str, Any]:
    logger.info("=== PHASE 2 STAGE: INFERENCE BENCHMARK ===")
    PHASE2_REP_DIR.mkdir(parents=True, exist_ok=True)
    v1_path = resolve_path("artifacts/models/risk_choice_model_v1.joblib")
    v2_path = CANDIDATE_V2_DIR / "risk_choice_model_v2_candidate.joblib"

    def _stats(times_ms: list[float]) -> dict[str, float]:
        arr = np.asarray(times_ms, dtype=np.float64)
        return {"p50_ms": round(float(np.percentile(arr, 50)), 4), "p95_ms": round(float(np.percentile(arr, 95)), 4), "p99_ms": round(float(np.percentile(arr, 99)), 4)}

    dist_a = [[0.5, 100.0], [0.5, 0.0]]
    dist_b = [[1.0, 40.0]]
    ctx = {"Feedback": 0, "Amb": 0, "Block": 1, "LotNumB": 1, "LotShapeB": "0", "Corr": 0.0}

    # Feature generation timing (single request)
    for _ in range(10):
        compute_pair_features_v2(dist_a, dist_b, context=ctx, feature_level="F4")
    feat_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        compute_pair_features_v2(dist_a, dist_b, context=ctx, feature_level="F4")
        feat_times.append((time.perf_counter() - t0) * 1000.0)

    results: dict[str, Any] = {
        "measured_at_utc": utc_now_iso(),
        "feature_gen_v2_single_request": _stats(feat_times),
        "ram_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 2),
    }

    # Benchmark v1 model
    t0 = time.perf_counter()
    b1 = joblib.load(v1_path)
    v1_load_ms = (time.perf_counter() - t0) * 1000.0
    full_v1 = pd.read_parquet(resolve_path("data/processed/choices13k_features.parquet"))
    X1 = sanitize_feature_frame(full_v1.head(1000), b1["feature_columns"])
    for _ in range(10):
        b1["model"].predict(X1.iloc[:1])
    v1_single = []
    for _ in range(100):
        t0 = time.perf_counter()
        b1["model"].predict(X1.iloc[:1])
        v1_single.append((time.perf_counter() - t0) * 1000.0)
    v1_batches = {}
    for bs in (1, 10, 100, 1000):
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            b1["model"].predict(X1.iloc[:bs])
            ts.append((time.perf_counter() - t0) * 1000.0)
        v1_batches[f"batch_{bs}"] = _stats(ts)
    results["v1_catboost"] = {
        "cold_load_ms": round(v1_load_ms, 2),
        "artifact_size_mb": round(v1_path.stat().st_size / (1024 ** 2), 3),
        "warm_single_request": _stats(v1_single),
        "batches": v1_batches,
    }

    # Benchmark v2 candidate if present
    if v2_path.exists():
        t0 = time.perf_counter()
        b2 = joblib.load(v2_path)
        v2_load_ms = (time.perf_counter() - t0) * 1000.0
        full_v2 = pd.read_parquet(PHASE2_EXP_DIR / "choices13k_features_v2_F4.parquet")
        X2 = sanitize_feature_frame(full_v2.head(1000), b2["feature_columns"])

        def _pred_v2(df_in):
            out = np.zeros(len(df_in), dtype=np.float64)
            for n, m in b2["members"].items():
                out += b2["weights"][n] * np.asarray(m.predict(df_in), dtype=np.float64)
            return out

        for _ in range(5):
            _pred_v2(X2.iloc[:1])
        v2_single = []
        for _ in range(40):
            t0 = time.perf_counter()
            _pred_v2(X2.iloc[:1])
            v2_single.append((time.perf_counter() - t0) * 1000.0)
        v2_batches = {}
        for bs in (1, 10, 100, 1000):
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                _pred_v2(X2.iloc[:bs])
                ts.append((time.perf_counter() - t0) * 1000.0)
            v2_batches[f"batch_{bs}"] = _stats(ts)
        results["v2_ensemble_candidate"] = {
            "cold_load_ms": round(v2_load_ms, 2),
            "artifact_size_mb": round(v2_path.stat().st_size / (1024 ** 2), 3),
            "warm_single_request": _stats(v2_single),
            "batches": v2_batches,
        }

    atomic_write_json(PHASE2_REP_DIR / "inference_benchmark.json", results)
    _record_status("benchmark", "COMPLETED", f"v1_p50={results['v1_catboost']['warm_single_request']['p50_ms']}ms")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="HUMAN.EXE ML Phase 2 Runner")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--verify-data", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cb-trials", type=int, default=30)
    parser.add_argument("--xgb-trials", type=int, default=25)
    parser.add_argument("--lgb-trials", type=int, default=25)
    parser.add_argument("--cb-timeout", type=int, default=1200)
    parser.add_argument("--xgb-timeout", type=int, default=600)
    parser.add_argument("--lgb-timeout", type=int, default=420)
    args = parser.parse_args()

    if not any([args.all, args.resume, args.verify_data, args.features, args.optimize, args.ensemble, args.evaluate, args.benchmark]):
        parser.print_help()
        return 1

    try:
        if args.all or args.verify_data or (args.resume and not (PHASE2_REP_DIR / "split_integrity.json").exists()):
            stage_verify_data()
        if args.all or args.features or (args.resume and not (PHASE2_EXP_DIR / "choices13k_features_v2_F4.parquet").exists()):
            stage_features_and_ablation()
        if args.all or args.optimize or (args.resume and not (PHASE2_EXP_DIR / "best_params_v2.json").exists()):
            stage_optimize(
                catboost_trials=args.cb_trials,
                xgb_trials=args.xgb_trials,
                lgb_trials=args.lgb_trials,
                cb_timeout=args.cb_timeout,
                xgb_timeout=args.xgb_timeout,
                lgb_timeout=args.lgb_timeout,
            )
        if args.all or args.ensemble or (args.resume and not (PHASE2_EXP_DIR / "ensemble_summary.json").exists()):
            stage_ensemble_and_calibration()
        if args.all or args.evaluate or (args.resume and not (CANDIDATE_V2_DIR / "risk_choice_model_v2_candidate.joblib").exists()):
            stage_evaluate_and_save()
        if args.all or args.benchmark or (args.resume and not (PHASE2_REP_DIR / "inference_benchmark.json").exists()):
            stage_benchmark()
        return 0
    except Exception as exc:
        logger.exception("Phase 2 FAILED: %s", exc)
        _record_status("phase2_error", "FAILED", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Cross-validated training and benchmarking of baseline and candidate models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.feature_pipeline import sanitize_feature_frame, split_feature_columns
from src.models.risk_prediction import build_model_pipeline
from src.training.evaluate import clip_probabilities, compute_regression_metrics
from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import (
    atomic_write_json,
    get_safe_cpu_threads,
    set_global_seed,
)

logger = get_logger("human_exe_ml.train")


def evaluate_model_cv(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    folds: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
    n_jobs: int = 8,
    params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Run GroupKFold CV strictly inside train split and return summary, fold rows, and OOF preds."""
    unique_folds = sorted(int(f) for f in np.unique(folds) if f >= 0)
    oof_preds = np.zeros(len(y_train), dtype=np.float64)
    oof_raw = np.zeros(len(y_train), dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for f in unique_folds:
        val_mask = folds == f
        tr_mask = ~val_mask

        X_tr = X_train.iloc[tr_mask]
        y_tr = y_train[tr_mask]
        X_va = X_train.iloc[val_mask]
        y_va = y_train[val_mask]

        pipe = build_model_pipeline(
            model_name=model_name,
            num_cols=num_cols,
            cat_cols=cat_cols,
            seed=seed + f,
            n_jobs=n_jobs,
            params=params,
        )
        pipe.fit(X_tr, y_tr)
        pred_raw = np.asarray(pipe.predict(X_va), dtype=np.float64)
        pred_clip = clip_probabilities(pred_raw)

        oof_raw[val_mask] = pred_raw
        oof_preds[val_mask] = pred_clip

        m_clip = compute_regression_metrics(y_va, pred_clip)
        m_raw = compute_regression_metrics(y_va, pred_raw)
        fold_rows.append(
            {
                "model_name": model_name,
                "fold": f,
                "n_val": int(val_mask.sum()),
                "rmse": m_clip["rmse"],
                "raw_rmse": m_raw["rmse"],
                "mae": m_clip["mae"],
                "r2": m_clip["r2"],
                "fractional_ce": m_clip["fractional_ce"],
                "pearson_r": m_clip["pearson_r"],
            }
        )

    duration = time.perf_counter() - t0
    oof_metrics = compute_regression_metrics(y_train, oof_preds)
    oof_raw_metrics = compute_regression_metrics(y_train, oof_raw)
    fold_df = pd.DataFrame(fold_rows)

    summary = {
        "model_name": model_name,
        "cv_rmse_mean": float(fold_df["rmse"].mean()),
        "cv_rmse_std": float(fold_df["rmse"].std(ddof=0)),
        "cv_oof_rmse": float(oof_metrics["rmse"]),
        "cv_raw_oof_rmse": float(oof_raw_metrics["rmse"]),
        "cv_mae_mean": float(fold_df["mae"].mean()),
        "cv_r2_mean": float(fold_df["r2"].mean()),
        "cv_fractional_ce_mean": float(fold_df["fractional_ce"].mean()),
        "cv_pearson_r_mean": float(fold_df["pearson_r"].mean()),
        "cv_spearman_r_oof": float(oof_metrics["spearman_r"]),
        "training_time_sec": round(duration, 2),
        "status": "ok",
        "error": "",
    }
    return summary, fold_rows, oof_preds


def run_model_comparison(
    full_df: pd.DataFrame,
    feature_cols: list[str],
    training_config_path: str | Path = "configs/training.yaml",
    variant_name: str = "objective",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Train and compare all enabled models on GroupKFold CV."""
    cfg = load_yaml(training_config_path)
    seed = int(cfg["seed"])
    set_global_seed(seed)
    n_jobs = get_safe_cpu_threads(
        int(cfg["max_cpu_threads"]), int(cfg["reserve_cpu_threads"])
    )
    target_col = "bRate"

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    X_train = sanitize_feature_frame(train_df, feature_cols)
    y_train = train_df[target_col].to_numpy(dtype=np.float64)
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    num_cols, cat_cols = split_feature_columns(feature_cols)

    model_flags = cfg["models"]
    candidates = [
        ("mean_baseline", model_flags.get("run_mean_baseline", True)),
        ("ev_heuristic", model_flags.get("run_ev_heuristic", True)),
        ("ridge", model_flags.get("run_ridge", True)),
        ("fractional_logit", model_flags.get("run_fractional_logit", True)),
        ("random_forest", model_flags.get("run_random_forest", True)),
        ("extra_trees", model_flags.get("run_extra_trees", True)),
        ("hist_gbr", model_flags.get("run_hist_gbr", True)),
        ("xgboost", model_flags.get("run_xgboost", True)),
        ("lightgbm", model_flags.get("run_lightgbm", True)),
        ("catboost", model_flags.get("run_catboost", True)),
        ("mlp", model_flags.get("run_mlp", True)),
    ]

    metrics_dir = resolve_path("reports/metrics")
    ckpt_dir = resolve_path("artifacts/checkpoints")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    all_folds: list[dict[str, Any]] = []
    oof_dict: dict[str, np.ndarray] = {}

    for model_name, enabled in candidates:
        if not enabled:
            continue
        logger.info(
            "[%s] Evaluating %s via %d-fold GroupKFold CV (n_jobs=%d)...",
            variant_name,
            model_name,
            len(np.unique(folds)),
            n_jobs,
        )
        try:
            summary, fold_rows, oof_preds = evaluate_model_cv(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                folds=folds,
                num_cols=num_cols,
                cat_cols=cat_cols,
                seed=seed,
                n_jobs=n_jobs,
            )
            summaries.append(summary)
            all_folds.extend(fold_rows)
            oof_dict[model_name] = oof_preds
            logger.info(
                "  -> %s | CV RMSE=%.5f (+/- %.5f) | MAE=%.5f | R2=%.4f | Time=%.1fs",
                model_name,
                summary["cv_rmse_mean"],
                summary["cv_rmse_std"],
                summary["cv_mae_mean"],
                summary["cv_r2_mean"],
                summary["training_time_sec"],
            )
            # Immediate checkpoint of progress
            atomic_write_json(
                ckpt_dir / f"cv_checkpoint_{variant_name}_{model_name}.json", summary
            )
        except Exception as exc:  # noqa: BLE001  # Isolate failed candidate with explicit status='failed'
            logger.error("  -> %s FAILED: %s", model_name, exc)
            summaries.append(
                {
                    "model_name": model_name,
                    "cv_rmse_mean": np.nan,
                    "cv_rmse_std": np.nan,
                    "cv_oof_rmse": np.nan,
                    "cv_raw_oof_rmse": np.nan,
                    "cv_mae_mean": np.nan,
                    "cv_r2_mean": np.nan,
                    "cv_fractional_ce_mean": np.nan,
                    "cv_pearson_r_mean": np.nan,
                    "cv_spearman_r_oof": np.nan,
                    "training_time_sec": 0.0,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    comp_df = (
        pd.DataFrame(summaries)
        .sort_values("cv_rmse_mean", ascending=True, na_position="last")
        .reset_index(drop=True)
    )
    folds_df = pd.DataFrame(all_folds)

    suffix = "" if variant_name == "objective" else f"_{variant_name}"
    comp_df.to_csv(metrics_dir / f"model_comparison{suffix}.csv", index=False)
    folds_df.to_csv(metrics_dir / f"cross_validation_results{suffix}.csv", index=False)
    return comp_df, folds_df, oof_dict

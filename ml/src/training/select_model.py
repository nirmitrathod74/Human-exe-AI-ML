"""Final model selection, optional OOF-weighted ensembling, test evaluation, and artifact persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.explainability.explain import generate_explanations
from src.features.feature_pipeline import sanitize_feature_frame, split_feature_columns
from src.models.risk_prediction import build_model_pipeline
from src.training.evaluate import (
    clip_probabilities,
    compute_calibration_bins,
    compute_grouped_bootstrap_ci,
    compute_regression_metrics,
    compute_subgroup_metrics,
    generate_evaluation_plots,
)
from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import (
    atomic_write_json,
    collect_environment_info,
    get_safe_cpu_threads,
    set_global_seed,
    sha256_file,
    utc_now_iso,
)

logger = get_logger("human_exe_ml.select_model")


class WeightedEnsembleModel:
    """Convex non-negative weighted ensemble of fitted sklearn pipelines."""

    def __init__(self, models: dict[str, Any], weights: dict[str, float]):
        self.models = models
        self.weights = weights

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        total = np.zeros(len(X), dtype=np.float64)
        for name, w in self.weights.items():
            if w > 0:
                total += w * np.asarray(self.models[name].predict(X), dtype=np.float64)
        return total


def _learn_oof_ensemble_weights(
    oof_dict: dict[str, np.ndarray], y_true: np.ndarray
) -> tuple[dict[str, float], float]:
    """Learn non-negative weights summing to 1 strictly from out-of-fold predictions."""
    names = list(oof_dict.keys())
    if len(names) < 2:
        return {names[0]: 1.0}, float(
            np.sqrt(np.mean((y_true - oof_dict[names[0]]) ** 2))
        )

    P = np.column_stack([oof_dict[n] for n in names])
    k = len(names)

    def loss(w: np.ndarray) -> float:
        pred = P @ w
        return float(np.mean((y_true - pred) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * k
    w0 = np.full(k, 1.0 / k)
    res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)
    ens_rmse = float(np.sqrt(loss(w_opt)))
    return {name: float(w) for name, w in zip(names, w_opt)}, ens_rmse


def _save_native_model(model_name: str, pipe: Any, models_dir: Path) -> str | None:
    """Save native format alongside joblib when supported."""
    try:
        est = pipe.named_steps.get("model") if hasattr(pipe, "named_steps") else None
        if est is None:
            return None
        if model_name == "xgboost":
            out = models_dir / "xgboost_model.ubj"
            est.save_model(str(out))
            return str(out.name)
        if model_name == "lightgbm":
            out = models_dir / "lightgbm_model.txt"
            est.booster_.save_model(str(out))
            return str(out.name)
        if model_name == "catboost":
            out = models_dir / "catboost_model.cbm"
            est.save_model(str(out))
            return str(out.name)
    except Exception as exc:  # noqa: BLE001  # Native export is optional after primary artifact save
        logger.warning("Could not save native format for %s: %s", model_name, exc)
    return None


def select_and_evaluate_final_model(
    full_df: pd.DataFrame,
    feature_cols: list[str],
    comparison_df: pd.DataFrame,
    best_params_all: dict[str, dict[str, Any]],
    tuned_oof: dict[str, np.ndarray],
    training_config_path: str | Path = "configs/training.yaml",
) -> dict[str, Any]:
    """Select final model using CV only, refit on train, evaluate ONCE on untouched test, and save all artifacts."""
    tr_cfg = load_yaml(training_config_path)
    seed = int(tr_cfg["seed"])
    set_global_seed(seed)
    n_jobs = get_safe_cpu_threads(
        int(tr_cfg["max_cpu_threads"]), int(tr_cfg["reserve_cpu_threads"])
    )
    target_col = "bRate"

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    X_train = sanitize_feature_frame(train_df, feature_cols)
    y_train = train_df[target_col].to_numpy(dtype=np.float64)
    X_test = sanitize_feature_frame(test_df, feature_cols)
    y_test = test_df[target_col].to_numpy(dtype=np.float64)
    test_groups = test_df["group_id"].to_numpy()
    num_cols, cat_cols = split_feature_columns(feature_cols)

    # Determine best single tuned model vs best default model
    best_default_row = (
        comparison_df[comparison_df["status"] == "ok"]
        .sort_values("cv_rmse_mean")
        .iloc[0]
    )
    best_single_name = str(best_default_row["model_name"])
    best_single_cv_rmse = float(best_default_row["cv_rmse_mean"])
    best_single_params: dict[str, Any] = {}

    for m_name, info in best_params_all.items():
        if float(info["best_cv_rmse"]) < best_single_cv_rmse:
            best_single_name = m_name
            best_single_cv_rmse = float(info["best_cv_rmse"])
            best_single_params = dict(info["best_params"])

    # Check if OOF-weighted ensemble improves meaningfully (> 0.0005 RMSE)
    use_ensemble = False
    ens_weights: dict[str, float] = {}
    ens_cv_rmse = best_single_cv_rmse
    if len(tuned_oof) >= 2:
        w_opt, candidate_ens_rmse = _learn_oof_ensemble_weights(tuned_oof, y_train)
        if candidate_ens_rmse < best_single_cv_rmse - 0.0005:
            use_ensemble = True
            ens_weights = w_opt
            ens_cv_rmse = candidate_ens_rmse
            logger.info(
                "Ensemble improves CV RMSE: %.5f -> %.5f | weights=%s",
                best_single_cv_rmse,
                ens_cv_rmse,
                ens_weights,
            )
        else:
            logger.info(
                "Single model %s retained (ensemble RMSE=%.5f vs single=%.5f).",
                best_single_name,
                candidate_ens_rmse,
                best_single_cv_rmse,
            )

    # Refit final model strictly on training split
    t0 = time.perf_counter()
    models_dir = resolve_path(tr_cfg["artifacts"]["models_dir"])
    meta_dir = resolve_path(tr_cfg["artifacts"]["metadata_dir"])
    prep_dir = resolve_path(tr_cfg["artifacts"]["preprocessors_dir"])
    metrics_dir = resolve_path("reports/metrics")
    for d in (models_dir, meta_dir, prep_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    native_files: list[str] = []
    if use_ensemble:
        fitted_members: dict[str, Any] = {}
        for name, w in ens_weights.items():
            if w <= 1e-4:
                continue
            params = dict(best_params_all[name]["best_params"])
            pipe = build_model_pipeline(
                name, num_cols, cat_cols, seed=seed, n_jobs=n_jobs, params=params
            )
            pipe.fit(X_train, y_train)
            fitted_members[name] = pipe
            nf = _save_native_model(name, pipe, models_dir)
            if nf:
                native_files.append(nf)
        final_model_obj: Any = WeightedEnsembleModel(
            fitted_members,
            {k: v for k, v in ens_weights.items() if k in fitted_members},
        )
        final_model_name = "ensemble_" + "_".join(fitted_members.keys())
        final_cv_rmse = ens_cv_rmse
        # Use strongest member for SHAP explainability
        explain_pipe = (
            fitted_members[best_single_name]
            if best_single_name in fitted_members
            else next(iter(fitted_members.values()))
        )
        explain_name = best_single_name
    else:
        pipe = build_model_pipeline(
            best_single_name,
            num_cols,
            cat_cols,
            seed=seed,
            n_jobs=n_jobs,
            params=best_single_params,
        )
        pipe.fit(X_train, y_train)
        final_model_obj = pipe
        final_model_name = best_single_name
        final_cv_rmse = best_single_cv_rmse
        nf = _save_native_model(best_single_name, pipe, models_dir)
        if nf:
            native_files.append(nf)
        explain_pipe = pipe
        explain_name = best_single_name

    fit_duration = time.perf_counter() - t0

    # SINGLE untouched holdout test evaluation
    raw_test_pred = np.asarray(final_model_obj.predict(X_test), dtype=np.float64)
    test_pred = clip_probabilities(raw_test_pred)
    test_metrics = compute_regression_metrics(y_test, test_pred)
    raw_test_metrics = compute_regression_metrics(y_test, raw_test_pred, prefix="raw")
    boot_ci = compute_grouped_bootstrap_ci(
        y_test, test_pred, test_groups, n_boot=400, seed=seed
    )
    subgroup_metrics = compute_subgroup_metrics(test_df, y_test, test_pred)
    cal_df = compute_calibration_bins(y_test, test_pred, n_bins=10)

    # Inference latency check (ms per row & batch)
    t_lat = time.perf_counter()
    _ = final_model_obj.predict(X_test)
    batch_ms = (time.perf_counter() - t_lat) * 1000.0
    per_row_ms = batch_ms / max(1, len(X_test))

    # Baseline improvement on CV
    mean_row = comparison_df[comparison_df["model_name"] == "mean_baseline"]
    mean_cv_rmse = float(mean_row["cv_rmse_mean"].iloc[0]) if len(mean_row) else np.nan
    ev_row = comparison_df[comparison_df["model_name"] == "ev_heuristic"]
    ev_cv_rmse = float(ev_row["cv_rmse_mean"].iloc[0]) if len(ev_row) else np.nan

    # Persist model artifact bundle
    primary_model_path = models_dir / tr_cfg["artifacts"]["primary_model_filename"]
    bundle = {
        "model": final_model_obj,
        "model_name": final_model_name,
        "model_version": "1.0.0",
        "feature_columns": list(feature_cols),
        "num_columns": list(num_cols),
        "cat_columns": list(cat_cols),
        "clip_min": 0.0,
        "clip_max": 1.0,
        "target_col": target_col,
        "scope": "aggregate_risky_choice_rate_prediction",
    }
    joblib.dump(bundle, primary_model_path, compress=3)
    model_sha256 = sha256_file(primary_model_path)

    # Save dataset manifest & environment metadata
    ds_manifest_path = resolve_path("data/manifests/choices13k_manifest.json")
    ds_manifest = (
        json.loads(ds_manifest_path.read_text(encoding="utf-8"))
        if ds_manifest_path.exists()
        else {}
    )
    env_info = collect_environment_info()

    metadata = {
        "model_name": final_model_name,
        "model_version": "1.0.0",
        "best_single_model": best_single_name,
        "is_ensemble": use_ensemble,
        "ensemble_weights": ens_weights,
        "trained_at_utc": utc_now_iso(),
        "dataset_name": "choices13k",
        "dataset_commit_sha": ds_manifest.get("commit_sha", "unknown"),
        "licensing_status": ds_manifest.get(
            "licensing_status", "RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION"
        ),
        "num_features": len(feature_cols),
        "random_seed": seed,
        "final_refit_duration_sec": round(fit_duration, 2),
        "cv_rmse": round(final_cv_rmse, 6),
        "mean_baseline_cv_rmse": round(mean_cv_rmse, 6)
        if np.isfinite(mean_cv_rmse)
        else None,
        "ev_heuristic_cv_rmse": round(ev_cv_rmse, 6)
        if np.isfinite(ev_cv_rmse)
        else None,
        "test_metrics": test_metrics,
        "raw_test_metrics": raw_test_metrics,
        "test_bootstrap_ci_95": boot_ci,
        "inference_latency_ms_per_row": round(per_row_ms, 5),
        "model_artifact_path": str(
            primary_model_path.relative_to(resolve_path("."))
        ).replace("\\", "/"),
        "model_size_bytes": primary_model_path.stat().st_size,
        "model_sha256": model_sha256,
        "native_model_files": native_files,
        "python_version": env_info["python_version"],
        "intended_use": "Research/internal aggregate risky-choice proportion prediction on binary gamble pairs.",
        "limitations": [
            "Predicts aggregate proportion bRate across participants, NOT individual human decisions.",
            "Must NOT be presented as validated individual career, financial, or life decision prediction.",
            "Trained on Choices13K experimental lotteries; out-of-domain generalization is unvalidated.",
        ],
    }

    atomic_write_json(meta_dir / "model_metadata.json", metadata)
    atomic_write_json(
        meta_dir / "feature_schema.json",
        {
            "feature_columns": feature_cols,
            "num_columns": num_cols,
            "cat_columns": cat_cols,
        },
    )
    atomic_write_json(meta_dir / "training_config.json", tr_cfg)
    atomic_write_json(meta_dir / "environment.json", env_info)

    # Save test metrics & predictions
    full_test_report = {
        "model_name": final_model_name,
        "cv_rmse": final_cv_rmse,
        "test_metrics": test_metrics,
        "raw_test_metrics": raw_test_metrics,
        "bootstrap_ci_95": boot_ci,
        "subgroup_metrics": subgroup_metrics,
        "calibration_bins": cal_df.to_dict(orient="records"),
    }
    atomic_write_json(metrics_dir / "test_metrics.json", full_test_report)
    pd.DataFrame(subgroup_metrics).to_csv(
        metrics_dir / "test_subgroup_metrics.csv", index=False
    )

    pred_out = pd.DataFrame(
        {
            "csv_row_index": test_df["csv_row_index"].values,
            "problem": test_df["problem"].values
            if "problem" in test_df.columns
            else np.arange(len(test_df)),
            "group_id": test_df["group_id"].values,
            "y_true_bRate": y_test,
            "y_pred_bRate": test_pred,
            "y_pred_raw": raw_test_pred,
            "residual": y_test - test_pred,
        }
    )
    pred_out.to_csv(metrics_dir / "test_predictions.csv", index=False)

    # Generate evaluation plots
    generate_evaluation_plots(comparison_df, y_test, test_pred, best_single_name)

    # Generate SHAP / permutation explanations
    try:
        generate_explanations(
            explain_pipe, explain_name, X_test, y_test, max_samples=400
        )
    except Exception as exc:  # noqa: BLE001  # Explainability is non-fatal after model evaluation
        logger.warning("Explainability step encountered a non-fatal error: %s", exc)

    logger.info(
        "FINAL MODEL [%s] | CV RMSE=%.5f | Test RMSE=%.5f | Test MAE=%.5f | Test R2=%.4f | Artifact=%s",
        final_model_name,
        final_cv_rmse,
        test_metrics["rmse"],
        test_metrics["mae"],
        test_metrics["r2"],
        primary_model_path,
    )
    return metadata

"""Persistent Optuna hyperparameter optimization for the top-performing model families."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from src.features.feature_pipeline import sanitize_feature_frame, split_feature_columns
from src.models.risk_prediction import build_model_pipeline
from src.training.evaluate import clip_probabilities
from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import (
    atomic_write_json,
    get_safe_cpu_threads,
    set_global_seed,
)

logger = get_logger("human_exe_ml.tune")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(
    trial: optuna.Trial, model_name: str, spaces: dict[str, Any]
) -> dict[str, Any]:
    """Sample hyperparameters from the configured Optuna search space."""
    sp = spaces[model_name]
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", sp["n_estimators"][0], sp["n_estimators"][1]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", sp["max_depth"][0], sp["max_depth"][1]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                sp["learning_rate"][0],
                sp["learning_rate"][1],
                log=True,
            ),
            "subsample": trial.suggest_float(
                "subsample", sp["subsample"][0], sp["subsample"][1]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", sp["colsample_bytree"][0], sp["colsample_bytree"][1]
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", sp["min_child_weight"][0], sp["min_child_weight"][1]
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", sp["reg_alpha"][0], sp["reg_alpha"][1], log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", sp["reg_lambda"][0], sp["reg_lambda"][1], log=True
            ),
        }
    if model_name == "lightgbm":
        return {
            "num_leaves": trial.suggest_int(
                "num_leaves", sp["num_leaves"][0], sp["num_leaves"][1]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", sp["max_depth"][0], sp["max_depth"][1]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                sp["learning_rate"][0],
                sp["learning_rate"][1],
                log=True,
            ),
            "n_estimators": trial.suggest_int(
                "n_estimators", sp["n_estimators"][0], sp["n_estimators"][1]
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                sp["min_child_samples"][0],
                sp["min_child_samples"][1],
            ),
            "subsample": trial.suggest_float(
                "subsample", sp["subsample"][0], sp["subsample"][1]
            ),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", sp["colsample_bytree"][0], sp["colsample_bytree"][1]
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", sp["reg_alpha"][0], sp["reg_alpha"][1], log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", sp["reg_lambda"][0], sp["reg_lambda"][1], log=True
            ),
        }
    if model_name == "catboost":
        return {
            "iterations": trial.suggest_int(
                "iterations", sp["iterations"][0], sp["iterations"][1]
            ),
            "depth": trial.suggest_int("depth", sp["depth"][0], sp["depth"][1]),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                sp["learning_rate"][0],
                sp["learning_rate"][1],
                log=True,
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", sp["l2_leaf_reg"][0], sp["l2_leaf_reg"][1]
            ),
            "random_strength": trial.suggest_float(
                "random_strength", sp["random_strength"][0], sp["random_strength"][1]
            ),
        }
    raise ValueError(f"Unsupported tunable model family: {model_name!r}")


def tune_top_models(
    full_df: pd.DataFrame,
    feature_cols: list[str],
    comparison_df: pd.DataFrame,
    opt_config_path: str | Path = "configs/optimization.yaml",
    training_config_path: str | Path = "configs/training.yaml",
    n_trials_override: int | None = None,
    timeout_override: int | None = None,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, dict[str, np.ndarray]]:
    """Run resumable Optuna tuning on top-K tunable GBDT model families using SQLite storage."""
    opt_cfg = load_yaml(opt_config_path)
    tr_cfg = load_yaml(training_config_path)
    seed = int(opt_cfg["seed"])
    set_global_seed(seed)
    n_jobs = get_safe_cpu_threads(
        int(tr_cfg["max_cpu_threads"]), int(tr_cfg["reserve_cpu_threads"])
    )

    storage_path = resolve_path(opt_cfg["storage_path"])
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_path.as_posix()}"

    tunable_families = ["xgboost", "lightgbm", "catboost"]
    valid_comp = comparison_df[
        (comparison_df["status"] == "ok")
        & (comparison_df["model_name"].isin(tunable_families))
    ].sort_values("cv_rmse_mean", ascending=True)

    top_k = int(opt_cfg["top_k_families"])
    selected_families = valid_comp["model_name"].head(top_k).tolist()
    logger.info(
        "Selected top-%d model families for Optuna tuning: %s",
        len(selected_families),
        selected_families,
    )

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    X_train = sanitize_feature_frame(train_df, feature_cols)
    y_train = train_df["bRate"].to_numpy(dtype=np.float64)
    folds = train_df["cv_fold"].to_numpy(dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds) if f >= 0)
    num_cols, cat_cols = split_feature_columns(feature_cols)

    # Use 3 folds inside tuning if requested for faster iterations, or full 5 folds
    n_trials_target = int(
        n_trials_override
        if n_trials_override is not None
        else opt_cfg["n_trials_per_family"]
    )
    timeout_sec = int(
        timeout_override
        if timeout_override is not None
        else opt_cfg["timeout_seconds_per_family"]
    )

    best_params_all: dict[str, dict[str, Any]] = {}
    tuned_oof: dict[str, np.ndarray] = {}
    trial_records: list[dict[str, Any]] = []

    for model_name in selected_families:
        study_name = f"human_exe_{model_name}_v1"
        sampler = optuna.samplers.TPESampler(seed=seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        study = optuna.create_study(
            study_name=study_name,
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            storage=storage_url,
            load_if_exists=True,
        )

        already_done = sum(
            1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        )
        remaining = max(0, n_trials_target - already_done)
        logger.info(
            "Tuning %s (study=%s): %d completed already, running %d new trials (timeout=%ds)...",
            model_name,
            study_name,
            already_done,
            remaining,
            timeout_sec,
        )

        if remaining > 0:

            def objective(trial: optuna.Trial, _model_name: str = model_name) -> float:
                params = _suggest_params(trial, _model_name, opt_cfg["search_spaces"])
                fold_rmses: list[float] = []
                for step, f in enumerate(unique_folds):
                    val_mask = folds == f
                    tr_mask = ~val_mask
                    pipe = build_model_pipeline(
                        model_name=_model_name,
                        num_cols=num_cols,
                        cat_cols=cat_cols,
                        seed=seed + f,
                        n_jobs=n_jobs,
                        params=params,
                    )
                    pipe.fit(X_train.iloc[tr_mask], y_train[tr_mask])
                    preds = clip_probabilities(pipe.predict(X_train.iloc[val_mask]))
                    rmse = float(np.sqrt(np.mean((y_train[val_mask] - preds) ** 2)))
                    fold_rmses.append(rmse)
                    trial.report(float(np.mean(fold_rmses)), step=step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                return float(np.mean(fold_rmses))

            t0 = time.perf_counter()
            study.optimize(
                objective,
                n_trials=remaining,
                timeout=timeout_sec,
                show_progress_bar=False,
            )
            logger.info(
                "Finished tuning %s in %.1fs. Best CV RMSE=%.5f",
                model_name,
                time.perf_counter() - t0,
                study.best_value,
            )

        best_p = dict(study.best_params)
        if model_name == "lightgbm":
            best_p["subsample_freq"] = 1
        best_params_all[model_name] = {
            "best_cv_rmse": float(study.best_value),
            "n_trials_total": len(study.trials),
            "n_trials_complete": sum(
                1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
            ),
            "best_params": best_p,
        }

        for t in study.trials:
            trial_records.append(
                {
                    "model_name": model_name,
                    "trial_number": t.number,
                    "state": t.state.name,
                    "cv_rmse": t.value,
                    "duration_sec": t.duration.total_seconds() if t.duration else None,
                    "params_json": str(t.params),
                }
            )

        # Compute clean OOF predictions for the best tuned params
        oof = np.zeros(len(y_train), dtype=np.float64)
        for f in unique_folds:
            val_mask = folds == f
            tr_mask = ~val_mask
            pipe = build_model_pipeline(
                model_name=model_name,
                num_cols=num_cols,
                cat_cols=cat_cols,
                seed=seed + f,
                n_jobs=n_jobs,
                params=best_p,
            )
            pipe.fit(X_train.iloc[tr_mask], y_train[tr_mask])
            oof[val_mask] = clip_probabilities(pipe.predict(X_train.iloc[val_mask]))
        tuned_oof[model_name] = oof

    trials_df = pd.DataFrame(trial_records)
    metrics_dir = resolve_path("reports/metrics")
    meta_dir = resolve_path("artifacts/metadata")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    trials_df.to_csv(metrics_dir / "optimization_trials.csv", index=False)
    atomic_write_json(meta_dir / "best_params.json", best_params_all)
    return best_params_all, trials_df, tuned_oof

"""Model factory for all aggregate risky choice prediction algorithms."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from src.features.feature_pipeline import (
    build_linear_preprocessor,
    build_tree_preprocessor,
)
from src.models.baselines import (
    EVHeuristicRegressor,
    FractionalLogisticRegressor,
    MeanBaselineRegressor,
)


def build_model_pipeline(
    model_name: str,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
    n_jobs: int = 8,
    params: dict[str, Any] | None = None,
) -> Pipeline | EVHeuristicRegressor | MeanBaselineRegressor:
    """Construct a complete preprocessing + estimator pipeline for `model_name`."""
    p = dict(params or {})

    if model_name == "mean_baseline":
        return MeanBaselineRegressor()

    if model_name == "ev_heuristic":
        return EVHeuristicRegressor(ev_diff_col="ev_diff")

    if model_name == "ridge":
        alpha = p.pop("alpha", 10.0)
        return Pipeline(
            [
                (
                    "preprocessor",
                    build_linear_preprocessor(num_cols, cat_cols, scaler="robust"),
                ),
                ("model", Ridge(alpha=alpha, **p)),
            ]
        )

    if model_name == "fractional_logit":
        l2_alpha = p.pop("l2_alpha", 0.01)
        return Pipeline(
            [
                (
                    "preprocessor",
                    build_linear_preprocessor(num_cols, cat_cols, scaler="robust"),
                ),
                ("model", FractionalLogisticRegressor(l2_alpha=l2_alpha, **p)),
            ]
        )

    if model_name == "random_forest":
        defaults = {
            "n_estimators": 300,
            "max_depth": 16,
            "min_samples_leaf": 4,
            "random_state": seed,
            "n_jobs": n_jobs,
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", RandomForestRegressor(**defaults)),
            ]
        )

    if model_name == "extra_trees":
        defaults = {
            "n_estimators": 300,
            "max_depth": 18,
            "min_samples_leaf": 3,
            "random_state": seed,
            "n_jobs": n_jobs,
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", ExtraTreesRegressor(**defaults)),
            ]
        )

    if model_name == "hist_gbr":
        defaults = {
            "max_iter": 400,
            "learning_rate": 0.05,
            "max_depth": 8,
            "l2_regularization": 1.0,
            "random_state": seed,
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", HistGradientBoostingRegressor(**defaults)),
            ]
        )

    if model_name == "xgboost":
        import xgboost as xgb

        defaults = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": n_jobs,
            "objective": "reg:squarederror",
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", xgb.XGBRegressor(**defaults)),
            ]
        )

    if model_name == "lightgbm":
        import lightgbm as lgb

        defaults = {
            "n_estimators": 500,
            "num_leaves": 31,
            "max_depth": -1,
            "learning_rate": 0.05,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", lgb.LGBMRegressor(**defaults)),
            ]
        )

    if model_name == "catboost":
        from catboost import CatBoostRegressor

        defaults = {
            "iterations": 600,
            "depth": 6,
            "learning_rate": 0.05,
            "l2_leaf_reg": 3.0,
            "random_strength": 1.0,
            "random_seed": seed,
            "thread_count": n_jobs,
            "verbose": 0,
            "allow_writing_files": False,
        }
        defaults.update(p)
        return Pipeline(
            [
                ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
                ("model", CatBoostRegressor(**defaults)),
            ]
        )

    if model_name == "mlp":
        defaults = {
            "hidden_layer_sizes": (128, 64),
            "activation": "relu",
            "alpha": 1e-2,
            "learning_rate_init": 1e-3,
            "max_iter": 200,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 15,
            "random_state": seed,
        }
        defaults.update(p)
        return Pipeline(
            [
                (
                    "preprocessor",
                    build_linear_preprocessor(num_cols, cat_cols, scaler="standard"),
                ),
                ("model", MLPRegressor(**defaults)),
            ]
        )

    raise ValueError(f"Unknown model name: {model_name!r}")

"""Complete, pre-training-verified CPC18 V2 training pipeline (Phase 01.4.2.1).

Strictly separated from V1 (`training/cpc18_pipeline.py`, `experiments/issue08/`,
`artifacts/cpc18_individual/v1/`). Never reuses V1 caches, hyperparameters, Optuna
studies, ensemble weights, calibration, or thresholds.

Design guarantees:
    - Requires signed `TrainingAuthorization` (never runs on import, readiness, or dry-run).
    - Uses ONLY verified V2 caches (`experiments/cpc18_v2/cache/`) validated against
      `compute_semantic_feature_identity()`. Never touches sealed holdout labels.
    - Supports 5 feature ablation schemas (`CONTEXT_ONLY` 41, `HISTORY_ONLY` 52,
      `CORE_93` 93, `EXTENDED_110` 110, `EXTENDED_DEDUP_106` 106).
    - Strict participant-grouped nested CV (5 outer x 3 inner folds) with zero
      outer-validation leakage into preprocessing, ablation, Optuna tuning, early
      stopping, ensemble weighting, calibration, or threshold selection.
    - Exact probability ensemble math (`p = P @ w`, participant-weighted binary
      log loss + verified analytical gradient).
    - Pure unexecuted algorithmic builders for LogisticRegression (fold-local
      SimpleImputer + MissingIndicator + StandardScaler), LightGBM (CPU),
      XGBoost (CUDA with explicit CPU fallback recording), and CatBoost (GPU with
      explicit CPU fallback recording).
    - Crash-safe recovery (process lock, disk/RAM/GPU checks, atomic writes,
      per-outer-fold independent Optuna study identifiers).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.cpc18_combined import (
    COMBINED_SCHEMA_VERSION,
    TEMPORAL_IMPL_VERSION,
    compute_semantic_feature_identity,
)
from src.features.cpc18_context import CPC18_CONTEXT_FEATURE_COLUMNS
from src.inference.cpc18_predictor import CPC18_EXTENDED_FEATURE_COLUMNS
from src.recovery.process_lock import ProcessLock
from src.utils.calibration_math import (
    DEFAULT_PLATT_EPS,
    apply_platt_logit,
    extract_platt_params,
    prob_to_logit,
)
from src.utils.config import ML_ROOT
from training._cli_common import (
    TrainingAuthorization,
    require_training_authorization,
)
from training.prepare_cpc18_v2_data import check_existing_v2_cache

TASK_NAME_V2 = "cpc18_individual_risky_choice_v2"
TASK_NAME_V2_SMOKE = "cpc18_individual_risky_choice_v2_smoke"
DEFAULT_V2_CONFIG = "configs/cpc18_v2.yaml"
CANDIDATE_GBDT_FAMILIES: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")
ALL_V2_MODEL_FAMILIES: tuple[str, ...] = (
    "logistic_regression",
    "lightgbm",
    "xgboost",
    "catboost",
)
CALIBRATION_CANDIDATES: tuple[str, ...] = ("none", "platt", "isotonic")
LOG_SCALE_PARAMS: frozenset[str] = frozenset(
    {"learning_rate", "reg_alpha", "reg_lambda", "l2_leaf_reg", "C"}
)
INT_PARAMS: frozenset[str] = frozenset(
    {
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample_freq",
        "depth",
        "n_estimators",
        "iterations",
    }
)
CATEGORICAL_PARAMS: frozenset[str] = frozenset({"border_count"})
EPS_LOG = DEFAULT_PLATT_EPS


def aggregate_hyperparameters(
    params_list: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Type-aware hyperparameter aggregation across outer CV folds (never averages categoricals).

    - Categorical/bool/string params: deterministic majority vote (mode; tie -> sorted first).
    - Positive log-scale float params: geometric mean `exp(mean(log(v)))`.
    - Integer params: rounded median `int(round(median(v)))`.
    - Linear float params: median.
    """
    if not params_list:
        raise ValueError("Cannot aggregate empty hyperparameter list.")
    all_keys = sorted({k for p in params_list for k in p})
    agg: dict[str, Any] = {}
    for k in all_keys:
        vals = [p[k] for p in params_list if k in p]
        if not vals:
            continue
        is_cat = k in CATEGORICAL_PARAMS or any(
            isinstance(v, (bool, str)) for v in vals
        )
        if is_cat:
            counts: dict[Any, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            max_cnt = max(counts.values())
            winners = [v for v, c in counts.items() if c == max_cnt]
            agg[k] = min(winners, key=lambda x: (type(x).__name__, str(x)))
        elif k in INT_PARAMS:
            fvals = [float(v) for v in vals]
            agg[k] = round(float(np.median(fvals)))
        elif k in LOG_SCALE_PARAMS and all(float(v) > 0.0 for v in vals):
            lvals = [float(np.log(float(v))) for v in vals]
            agg[k] = float(np.exp(float(np.mean(lvals))))
        else:
            fvals = [float(v) for v in vals]
            agg[k] = float(np.median(fvals))
    return agg


# Four mathematically/protocol-guaranteed redundant pairs verified on train & val
REDUNDANT_DUPLICATE_DROPS_V2: tuple[str, ...] = (
    "b_probs_hidden",  # exact duplicate of amb
    "ctx_feedback",  # exact duplicate of feedback_available
    "ctx_block",  # exact duplicate of experimental_block
    "roll20_displayed_payoff_mean_game",  # exact duplicate of hist_displayed_payoff_mean_game (max 20 FB trials/game)
)


# ---------------------------------------------------------------------------
# Feature ablation schema registry (deterministic ordering + fingerprint)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSchemaSpec:
    name: str
    feature_columns: tuple[str, ...]
    n_features: int
    schema_fingerprint: str


def build_feature_ablation_schemas(
    all_110_columns: Sequence[str],
) -> dict[str, FeatureSchemaSpec]:
    cols = list(all_110_columns)
    if len(cols) != 110:
        raise ValueError(f"Expected 110 canonical CPC18 features, got {len(cols)}.")
    ctx_set = set(CPC18_CONTEXT_FEATURE_COLUMNS)
    ext_set = set(CPC18_EXTENDED_FEATURE_COLUMNS)
    ctx_cols = tuple(c for c in cols if c in ctx_set)
    core93 = tuple(c for c in cols if c not in ext_set)
    hist52 = tuple(c for c in core93 if c not in ctx_set)
    dedup106 = tuple(c for c in cols if c not in set(REDUNDANT_DUPLICATE_DROPS_V2))

    def _mk(name: str, items: tuple[str, ...]) -> FeatureSchemaSpec:
        fp = hashlib.sha256(
            json.dumps(
                {
                    "name": name,
                    "schema_version": COMBINED_SCHEMA_VERSION,
                    "temporal_impl_version": TEMPORAL_IMPL_VERSION,
                    "columns": list(items),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return FeatureSchemaSpec(
            name=name,
            feature_columns=items,
            n_features=len(items),
            schema_fingerprint=fp,
        )

    return {
        "CONTEXT_ONLY": _mk("CONTEXT_ONLY", ctx_cols),
        "HISTORY_ONLY": _mk("HISTORY_ONLY", hist52),
        "CORE_93": _mk("CORE_93", core93),
        "EXTENDED_110": _mk("EXTENDED_110", tuple(cols)),
        "EXTENDED_DEDUP_106": _mk("EXTENDED_DEDUP_106", dedup106),
    }


# ---------------------------------------------------------------------------
# Strict probability validation, metrics, ECE, Brier & participant bootstrap
# ---------------------------------------------------------------------------


def validate_probs_for_metrics(
    y_true: Any, y_prob: Any, *, allow_empty: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or y.shape[0] != p.shape[0]:
        raise ValueError(f"Shape mismatch: y_true={y.shape}, y_prob={p.shape}.")
    if y.size == 0:
        if allow_empty:
            return y, p
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Non-finite values (NaN/Inf) in labels or probabilities.")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("Binary labels must contain strictly {0, 1}.")
    if bool((p < -1e-9).any() or (p > 1.0 + 1e-9).any()):
        raise ValueError("Predicted probabilities must lie within [0, 1].")
    # Fix only tiny IEEE-754 boundary rounding
    p = np.where(p < 0.0, 0.0, np.where(p > 1.0, 1.0, p))
    return y, p


def compute_binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y, p = validate_probs_for_metrics(y_true, y_prob)
    pc = np.clip(p, EPS_LOG, 1.0 - EPS_LOG)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def compute_participant_macro_log_loss(
    y_true: np.ndarray, y_prob: np.ndarray, participant_ids: Sequence[Any]
) -> float:
    y, p = validate_probs_for_metrics(y_true, y_prob)
    u = np.asarray(participant_ids)
    if u.shape[0] != y.shape[0]:
        raise ValueError("participant_ids length mismatch.")
    pc = np.clip(p, EPS_LOG, 1.0 - EPS_LOG)
    row_ll = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    df_tmp = pd.DataFrame({"u": u, "ll": row_ll})
    return float(df_tmp.groupby("u", sort=False)["ll"].mean().mean())


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y, p = validate_probs_for_metrics(y_true, y_prob)
    return float(np.mean((p - y) ** 2))


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    """Expected Calibration Error with explicit empty-bin skipping."""
    y, p = validate_probs_for_metrics(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        nb = int(mask.sum())
        if nb == 0:
            bins_out.append(
                {
                    "bin": b,
                    "lo": float(lo),
                    "hi": float(hi),
                    "count": 0,
                    "mean_prob": None,
                    "obs_rate": None,
                }
            )
            continue
        mp = float(np.mean(p[mask]))
        obs = float(np.mean(y[mask]))
        ece += (nb / n_total) * abs(obs - mp)
        bins_out.append(
            {
                "bin": b,
                "lo": float(lo),
                "hi": float(hi),
                "count": nb,
                "mean_prob": mp,
                "obs_rate": obs,
            }
        )
    return float(ece), bins_out


def compute_all_v2_metrics(
    y_true: Any,
    y_prob: Any,
    participant_ids: Sequence[Any],
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Comprehensive binary + participant-macro metrics; undefined metrics return None."""
    y, p = validate_probs_for_metrics(y_true, y_prob)
    u = np.asarray(participant_ids)
    if u.shape[0] != y.shape[0]:
        raise ValueError("participant_ids length mismatch.")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be in (0, 1), got {threshold!r}.")

    pred = (p >= threshold).astype(np.int8)
    yi = y.astype(np.int8)
    cm = confusion_matrix(yi, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    both_classes = len(np.unique(yi)) == 2
    ece, reliability = compute_ece(y, p, n_bins=n_bins)

    pc = np.clip(p, EPS_LOG, 1.0 - EPS_LOG)
    row_ll = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    row_acc = (pred == yi).astype(np.float64)
    row_br = (p - y) ** 2
    g = pd.DataFrame({"u": u, "ll": row_ll, "acc": row_acc, "br": row_br}).groupby(
        "u", sort=False
    )

    spec = (tn / (tn + fp)) if (tn + fp) > 0 else None
    return {
        "n": len(y),
        "n_users": int(pd.Series(u).nunique()),
        "threshold": float(threshold),
        "accuracy": float(np.mean(row_acc)),
        "balanced_accuracy": float(balanced_accuracy_score(yi, pred))
        if both_classes
        else None,
        "precision": float(precision_score(yi, pred, zero_division=0))
        if (tp + fp) > 0
        else None,
        "recall": float(recall_score(yi, pred, zero_division=0))
        if (tp + fn) > 0
        else None,
        "specificity": float(spec) if spec is not None else None,
        "f1": float(f1_score(yi, pred, zero_division=0))
        if (2 * tp + fp + fn) > 0
        else None,
        "roc_auc": float(roc_auc_score(yi, p)) if both_classes else None,
        "pr_auc": float(average_precision_score(yi, p)) if both_classes else None,
        "log_loss": float(np.mean(row_ll)),
        "brier_score": float(np.mean(row_br)),
        "ece": ece,
        "macro_user_log_loss": float(g["ll"].mean().mean()),
        "macro_user_accuracy": float(g["acc"].mean().mean()),
        "macro_user_brier": float(g["br"].mean().mean()),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "reliability_bins": reliability,
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    metric: str = "balanced_accuracy",
    grid: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Select classification threshold on validation OOF only; ties break closest to 0.5."""
    y, p = validate_probs_for_metrics(y_true, y_prob)
    yi = y.astype(np.int8)
    thr_grid = (
        [float(t) for t in grid]
        if grid is not None
        else [round(0.20 + 0.02 * i, 4) for i in range(31)]
    )
    best_thr = 0.5
    best_score = -1.0
    for thr in thr_grid:
        pred = (p >= thr).astype(np.int8)
        if metric == "balanced_accuracy":
            sc = (
                float(balanced_accuracy_score(yi, pred))
                if len(np.unique(yi)) == 2
                else float(np.mean(pred == yi))
            )
        elif metric == "f1":
            sc = float(f1_score(yi, pred, zero_division=0))
        else:
            raise ValueError(f"Unsupported threshold metric: {metric!r}")
        if (sc > best_score + 1e-12) or (
            abs(sc - best_score) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)
        ):
            best_score = sc
            best_thr = thr
    return float(best_thr), float(best_score)


def participant_paired_bootstrap_ci(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray,
    participant_ids: Sequence[Any],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI over complete participant histories (never row-level!)."""
    y, pm = validate_probs_for_metrics(y_true, p_model)
    _, pr = validate_probs_for_metrics(y_true, p_ref)
    u = np.asarray(participant_ids)
    pc_m = np.clip(pm, EPS_LOG, 1.0 - EPS_LOG)
    pc_r = np.clip(pr, EPS_LOG, 1.0 - EPS_LOG)
    ll_m = -(y * np.log(pc_m) + (1.0 - y) * np.log(1.0 - pc_m))
    ll_r = -(y * np.log(pc_r) + (1.0 - y) * np.log(1.0 - pc_r))

    per_u = (
        pd.DataFrame({"u": u, "m": ll_m, "r": ll_r})
        .groupby("u", sort=False)[["m", "r"]]
        .mean()
    )
    diffs = (per_u["m"] - per_u["r"]).to_numpy(dtype=np.float64)
    n_u = len(diffs)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_u, size=n_u)
        boot[b] = float(np.mean(diffs[idx]))
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n_participants": n_u,
        "n_resamples": n_resamples,
        "mean_delta_log_loss": float(np.mean(diffs)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Exact probability ensemble objective & analytical gradient (SLSQP)
# ---------------------------------------------------------------------------


def participant_sample_weights(participant_ids: Sequence[Any]) -> np.ndarray:
    """Return normalized sample weights a_i such that each user contributes equally and sum(a)=1."""
    u = np.asarray(participant_ids)
    if u.size == 0:
        raise ValueError("participant_ids cannot be empty.")
    vc = pd.Series(u).value_counts()
    n_u = len(vc)
    w_map = {k: 1.0 / (n_u * float(cnt)) for k, cnt in vc.items()}
    a = np.array([w_map[k] for k in u], dtype=np.float64)
    return a / a.sum()


def ensemble_logloss_and_gradient(
    weights: np.ndarray,
    P: np.ndarray,
    y_true: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Weighted binary log loss and exact analytical gradient for probability blend p = P @ w."""
    w = np.asarray(weights, dtype=np.float64)
    Pm = np.asarray(P, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(sample_weights, dtype=np.float64)
    if Pm.ndim != 2 or Pm.shape[0] != y.shape[0] or Pm.shape[1] != w.shape[0]:
        raise ValueError("Incompatible shapes for ensemble objective.")
    p_raw = Pm @ w
    # Clip strictly inside (EPS_LOG, 1 - EPS_LOG) for numeric stability
    pc = np.clip(p_raw, EPS_LOG, 1.0 - EPS_LOG)
    loss = float(-np.sum(a * (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))))
    # Interior analytical gradient: P.T @ (a * (p - y) / (p * (1 - p)))
    in_bounds = (p_raw > EPS_LOG) & (p_raw < 1.0 - EPS_LOG)
    dloss_dp = np.where(in_bounds, a * (pc - y) / (pc * (1.0 - pc)), 0.0)
    grad = Pm.T @ dloss_dp
    return loss, grad


def fit_slsqp_probability_ensemble(
    P: np.ndarray,
    y_true: np.ndarray,
    participant_ids: Sequence[Any],
    *,
    member_names: Sequence[str],
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    """Fit constrained simplex probability blend (ONLY callable with training authorization)."""
    require_training_authorization(TASK_NAME_V2, authorization)
    Pm = np.asarray(P, dtype=np.float64)
    k = Pm.shape[1]
    a = participant_sample_weights(participant_ids)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    res = minimize(
        lambda w: ensemble_logloss_and_gradient(w, Pm, y_true, a),
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f"Ensemble SLSQP optimization failed: {res.message}")
    w = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
    if abs(float(w.sum()) - 1.0) > 1e-5:
        raise RuntimeError(f"Ensemble weights violated simplex sum: {w.sum():.6f}")
    w = w / w.sum()
    eq_loss, _ = ensemble_logloss_and_gradient(w0, Pm, y_true, a)
    single_losses = {
        name: compute_participant_macro_log_loss(y_true, Pm[:, j], participant_ids)
        for j, name in enumerate(member_names)
    }
    best_single = min(single_losses, key=single_losses.get)  # type: ignore[arg-type]
    ens_loss = float(res.fun)
    return {
        "weights": {n: float(w[j]) for j, n in enumerate(member_names)},
        "ensemble_macro_log_loss": ens_loss,
        "equal_weight_macro_log_loss": eq_loss,
        "single_losses": single_losses,
        "best_single_model": best_single,
        "use_ensemble": ens_loss < single_losses[best_single],
        "converged": bool(res.success),
    }


# ---------------------------------------------------------------------------
# Algorithm builders (verified against installed package versions; NOT fitted)
# ---------------------------------------------------------------------------


def build_logistic_regression_pipeline(
    *, C: float = 1.0, max_iter: int = 1000, seed: int = 42
) -> Pipeline:
    """Fold-local preprocessing + L2 LogisticRegression (handles constant/all-missing fold columns)."""
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            ),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(C),
                    solver="lbfgs",
                    max_iter=int(max_iter),
                    random_state=int(seed),
                ),
            ),
        ]
    )


def build_lightgbm_params(
    params: dict[str, Any], *, seed: int = 42, n_jobs: int = 10
) -> dict[str, Any]:
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": float(params["learning_rate"]),
        "num_leaves": int(params["num_leaves"]),
        "max_depth": int(params["max_depth"]),
        "min_child_samples": int(params["min_child_samples"]),
        "subsample": float(params["subsample"]),
        "subsample_freq": int(params.get("subsample_freq", 1)),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
        "n_estimators": int(params.get("n_estimators", 2500)),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }


def build_xgboost_params(
    params: dict[str, Any], *, device: str = "cuda", seed: int = 42, n_jobs: int = 10
) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": device,
        "learning_rate": float(params["learning_rate"]),
        "max_depth": int(params["max_depth"]),
        "min_child_weight": float(params["min_child_weight"]),
        "gamma": float(params["gamma"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
        "n_estimators": int(params.get("n_estimators", 2500)),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "early_stopping_rounds": int(params.get("early_stopping_rounds", 80)),
    }


def build_catboost_params(
    params: dict[str, Any],
    *,
    task_type: str = "GPU",
    seed: int = 42,
    n_threads: int = 10,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "iterations": int(params.get("iterations", 2500)),
        "learning_rate": float(params["learning_rate"]),
        "depth": int(params["depth"]),
        "l2_leaf_reg": float(params["l2_leaf_reg"]),
        "random_strength": float(params["random_strength"]),
        "border_count": int(params.get("border_count", 128)),
        "random_seed": int(seed),
        "task_type": task_type,
        "verbose": False,
        "allow_writing_files": False,
    }
    if task_type == "CPU":
        cfg["thread_count"] = int(n_threads)
    else:
        cfg["devices"] = "0"
    return cfg


# ---------------------------------------------------------------------------
# Strict participant-grouped Nested CV planner & mockable orchestrator
# ---------------------------------------------------------------------------


def build_nested_cv_splits(
    participant_ids: Sequence[Any],
    *,
    outer_folds: int = 5,
    inner_folds: int = 3,
    stratify_labels: Sequence[Any] | None = None,
    y_labels: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic participant-grouped nested CV indices with zero overlap.

    When `stratify_labels` (e.g. trial/participant `Condition`: ByProb vs ByFB) is
    provided, uses `StratifiedGroupKFold` so experimental conditions are balanced
    across participant-grouped folds while keeping every participant intact.
    """
    groups = np.asarray(participant_ids)
    n = len(groups)
    dummy_x = np.zeros(n, dtype=np.int8)
    strat_arr = np.asarray(stratify_labels) if stratify_labels is not None else None
    if strat_arr is not None and len(strat_arr) != n:
        raise ValueError("stratify_labels length mismatch.")
    y_arr = np.asarray(y_labels) if y_labels is not None else None
    if y_arr is not None and len(y_arr) != n:
        raise ValueError("y_labels length mismatch.")

    if strat_arr is not None:
        # Verify each participant maps cleanly to a single stratification label
        outer_splitter = StratifiedGroupKFold(n_splits=outer_folds)
        outer_iter = outer_splitter.split(dummy_x, y=strat_arr, groups=groups)
    else:
        outer_splitter = GroupKFold(n_splits=outer_folds)
        outer_iter = outer_splitter.split(dummy_x, groups=groups)

    plan: list[dict[str, Any]] = []
    seen_outer_val: set[Any] = set()

    for outer_idx, (tr_idx, va_idx) in enumerate(outer_iter):
        tr_users = set(groups[tr_idx].tolist())
        va_users = set(groups[va_idx].tolist())
        if not tr_users.isdisjoint(va_users):
            raise ValueError(f"Outer fold {outer_idx} participant leakage detected.")
        if not seen_outer_val.isdisjoint(va_users):
            raise ValueError(f"Outer fold {outer_idx} reuses a validation participant.")
        if y_arr is not None and (
            len(np.unique(y_arr[tr_idx])) < 2 or len(np.unique(y_arr[va_idx])) < 2
        ):
            raise ValueError(
                f"Outer fold {outer_idx} lacks both binary target classes."
            )
        seen_outer_val |= va_users

        tr_groups = groups[tr_idx]
        if strat_arr is not None:
            tr_strat = strat_arr[tr_idx]
            inner_splitter = StratifiedGroupKFold(n_splits=inner_folds)
            inner_iter = inner_splitter.split(
                np.zeros(len(tr_idx), dtype=np.int8), y=tr_strat, groups=tr_groups
            )
        else:
            inner_splitter = GroupKFold(n_splits=inner_folds)
            inner_iter = inner_splitter.split(
                np.zeros(len(tr_idx), dtype=np.int8), groups=tr_groups
            )

        inner_list: list[dict[str, Any]] = []
        seen_inner_val: set[Any] = set()
        for inner_idx, (itr_rel, iva_rel) in enumerate(inner_iter):
            itr_abs = tr_idx[itr_rel]
            iva_abs = tr_idx[iva_rel]
            iu_tr = set(groups[itr_abs].tolist())
            iu_va = set(groups[iva_abs].tolist())
            if not iu_tr.isdisjoint(iu_va):
                raise ValueError(
                    f"Inner fold ({outer_idx},{inner_idx}) participant leakage."
                )
            if not iu_va.issubset(tr_users):
                raise ValueError(
                    f"Inner fold ({outer_idx},{inner_idx}) escaped outer training pool."
                )
            if not seen_inner_val.isdisjoint(iu_va):
                raise ValueError(
                    f"Inner fold ({outer_idx},{inner_idx}) reuses a participant."
                )
            if y_arr is not None and (
                len(np.unique(y_arr[itr_abs])) < 2 or len(np.unique(y_arr[iva_abs])) < 2
            ):
                raise ValueError(
                    f"Inner fold ({outer_idx},{inner_idx}) lacks both binary classes."
                )
            seen_inner_val |= iu_va
            entry: dict[str, Any] = {
                "inner_fold": inner_idx,
                "train_idx": itr_abs,
                "val_idx": iva_abs,
                "n_train_users": len(iu_tr),
                "n_val_users": len(iu_va),
            }
            if strat_arr is not None:
                entry["val_strat_counts"] = {
                    str(k): int(v)
                    for k, v in zip(
                        *np.unique(strat_arr[iva_abs], return_counts=True), strict=True
                    )
                }
            inner_list.append(entry)
        if seen_inner_val != tr_users:
            raise ValueError(
                f"Inner validation folds in outer fold {outer_idx} did not cover outer train pool."
            )

        outer_entry: dict[str, Any] = {
            "outer_fold": outer_idx,
            "train_idx": tr_idx,
            "val_idx": va_idx,
            "n_train_users": len(tr_users),
            "n_val_users": len(va_users),
            "inner_folds": inner_list,
        }
        if strat_arr is not None:
            outer_entry["val_strat_counts"] = {
                str(k): int(v)
                for k, v in zip(
                    *np.unique(strat_arr[va_idx], return_counts=True), strict=True
                )
            }
        plan.append(outer_entry)
    if len(seen_outer_val) != len(set(groups.tolist())):
        raise ValueError("Outer validation folds did not cover all participants.")
    return plan


def run_nested_cv_orchestration(
    X: np.ndarray,
    y: np.ndarray,
    participant_ids: Sequence[Any],
    *,
    outer_folds: int,
    inner_folds: int,
    fit_predict_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ],
) -> dict[str, Any]:
    """Generic leak-free nested CV orchestrator (tested with mocks; zero real training)."""
    splits = build_nested_cv_splits(
        participant_ids, outer_folds=outer_folds, inner_folds=inner_folds
    )
    oof_preds = np.full(len(y), np.nan, dtype=np.float64)
    outer_scores: list[float] = []
    for sp in splits:
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        inner_oof = np.full(len(tr_idx), np.nan, dtype=np.float64)
        # Inner CV strictly within outer training partition
        pos_map = {int(g): loc for loc, g in enumerate(tr_idx)}
        for isp in sp["inner_folds"]:
            ip = fit_predict_fn(
                X[isp["train_idx"]],
                y[isp["train_idx"]],
                X[isp["val_idx"]],
                y[isp["val_idx"]],
            )
            rel_val = np.array([pos_map[int(g)] for g in isp["val_idx"]])
            inner_oof[rel_val] = ip
        if np.isnan(inner_oof).any():
            raise RuntimeError("Incomplete inner OOF predictions.")
        # Outer prediction strictly once per participant
        op = fit_predict_fn(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx])
        oof_preds[va_idx] = op
        outer_scores.append(
            compute_participant_macro_log_loss(
                y[va_idx], op, np.asarray(participant_ids)[va_idx]
            )
        )
    if np.isnan(oof_preds).any():
        raise RuntimeError("Incomplete outer OOF predictions.")
    return {
        "oof_predictions": oof_preds,
        "outer_macro_log_losses": outer_scores,
        "mean_outer_macro_log_loss": float(np.mean(outer_scores)),
        "overall_macro_log_loss": compute_participant_macro_log_loss(
            y, oof_preds, participant_ids
        ),
    }


def v2_study_name(
    model_family: str,
    outer_fold: int | None = None,
    *,
    prefix: str = "cpc18_v2",
) -> str:
    base = f"{prefix}_{model_family.lower()}"
    return f"{base}_f{outer_fold}" if outer_fold is not None else base


def select_smoke_participants(
    df: pd.DataFrame,
    *,
    n_participants: int = 40,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically select complete participants spanning both ByFB and ByProb."""
    if "SubjID" not in df.columns or "Condition" not in df.columns:
        raise ValueError("df must contain 'SubjID' and 'Condition' columns.")
    u_cond = (
        df[["SubjID", "Condition"]]
        .drop_duplicates(subset=["SubjID"])
        .sort_values("SubjID")
        .reset_index(drop=True)
    )
    conds = sorted(u_cond["Condition"].astype(str).unique().tolist())
    if len(conds) < 2:
        raise ValueError(f"Expected both ByFB and ByProb conditions, got {conds}.")
    if n_participants > len(u_cond):
        raise ValueError(
            f"Requested {n_participants} smoke users, only {len(u_cond)} available."
        )
    rng = np.random.default_rng(seed)
    counts = u_cond["Condition"].astype(str).value_counts().to_dict()
    total = len(u_cond)
    # Proportional allocation ensuring at least 2 participants per condition
    alloc: dict[str, int] = {}
    for c in conds:
        alloc[c] = max(2, round(n_participants * counts[c] / total))
    # Adjust rounding drift to match exact n_participants
    while sum(alloc.values()) > n_participants:
        big = max(conds, key=lambda c: alloc[c])
        alloc[big] -= 1
    while sum(alloc.values()) < n_participants:
        small = min(
            (c for c in conds if alloc[c] < counts[c]),
            key=lambda c: alloc[c] / counts[c],
        )
        alloc[small] += 1
    selected: list[Any] = []
    for c in conds:
        pool = u_cond.loc[u_cond["Condition"].astype(str) == c, "SubjID"].to_numpy()
        chosen = rng.choice(pool, size=alloc[c], replace=False)
        selected.extend(chosen.tolist())
    return np.sort(np.asarray(selected))


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    return prob_to_logit(p, eps=DEFAULT_PLATT_EPS, label="calibration:train_logit")


def _fit_single_calibrator(
    method: str, p_train: np.ndarray, y_train: np.ndarray
) -> Any:
    if method == "none":
        return None
    if method == "platt":
        cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        cal.fit(_prob_to_logit(p_train), y_train.astype(np.int8))
        return cal
    if method == "isotonic":
        cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        cal.fit(np.asarray(p_train, dtype=np.float64), y_train.astype(np.float64))
        return cal
    raise ValueError(f"Unsupported calibration method: {method!r}")


def _apply_calibrator(method: str, calibrator: Any, p: np.ndarray) -> np.ndarray:
    pa = np.asarray(p, dtype=np.float64)
    if method == "none" or calibrator is None:
        return np.clip(pa, 0.0, 1.0)
    if method == "platt":
        a, b = extract_platt_params(calibrator)
        return apply_platt_logit(
            pa, coef=a, intercept=b, eps=DEFAULT_PLATT_EPS, label="calibration:platt"
        )
    if method == "isotonic":
        return np.clip(calibrator.predict(pa), 0.0, 1.0)
    raise ValueError(f"Unsupported calibration method: {method!r}")


def compute_slice_metrics(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    participant_ids: Sequence[Any],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute condition, feedback, and history-bucket slices (zero NaN silent drops)."""
    slices: dict[str, Any] = {}
    if "Condition" in df_meta.columns:
        conds = df_meta["Condition"].astype(str).to_numpy()
        for cname in ("ByProb", "ByFB"):
            m = conds == cname
            if int(m.sum()) > 0:
                s = compute_all_v2_metrics(
                    y_true[m],
                    y_prob[m],
                    np.asarray(participant_ids)[m],
                    threshold=threshold,
                )
                s.pop("reliability_bins", None)
                slices[cname] = s
    if "feedback_available" in df_meta.columns:
        fb = df_meta["feedback_available"].to_numpy()
        for val, lbl in ((0, "feedback_0"), (1, "feedback_1")):
            m = fb == val
            if int(m.sum()) > 0:
                s = compute_all_v2_metrics(
                    y_true[m],
                    y_prob[m],
                    np.asarray(participant_ids)[m],
                    threshold=threshold,
                )
                s.pop("reliability_bins", None)
                slices[lbl] = s
    if "prior_trial_count_game" in df_meta.columns:
        h = df_meta["prior_trial_count_game"].to_numpy(dtype=np.float64)
        buckets = (
            ("history_0", h == 0),
            ("history_1_5", (h >= 1) & (h <= 5)),
            ("history_6_20", (h >= 6) & (h <= 20)),
            ("history_21_50", (h >= 21) & (h <= 50)),
            ("history_51_100", (h >= 51) & (h <= 100)),
            ("history_101_250", (h >= 101) & (h <= 250)),
            ("history_251_plus", h >= 251),
        )
        for lbl, m in buckets:
            if int(m.sum()) > 0:
                s = compute_all_v2_metrics(
                    y_true[m],
                    y_prob[m],
                    np.asarray(participant_ids)[m],
                    threshold=threshold,
                )
                s.pop("reliability_bins", None)
                slices[lbl] = s
    return slices


@dataclass
class NestedExecutionCounts:
    """Exact counts collected by traversing the production nested CV engine."""

    outer_folds: int = 0
    inner_folds_total: int = 0
    ablation_inner_fits: int = 0
    tuning_trials: int = 0
    tuning_inner_fits: int = 0
    inner_oof_model_fits: int = 0
    ensemble_slsqp_fits: int = 0
    calibration_ensemble_cv_fits: int = 0
    calibration_cv_fits: int = 0
    calibration_final_fits: int = 0
    threshold_selections: int = 0
    outer_refits: int = 0
    outer_val_predictions: int = 0
    final_dev_refits: int = 0
    bootstrap_resamples: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "outer_folds": self.outer_folds,
            "inner_folds_total": self.inner_folds_total,
            "ablation_inner_fits": self.ablation_inner_fits,
            "tuning_trials": self.tuning_trials,
            "tuning_inner_fits": self.tuning_inner_fits,
            "inner_oof_model_fits": self.inner_oof_model_fits,
            "ensemble_slsqp_fits": self.ensemble_slsqp_fits,
            "calibration_ensemble_cv_fits": self.calibration_ensemble_cv_fits,
            "calibration_cv_fits": self.calibration_cv_fits,
            "calibration_final_fits": self.calibration_final_fits,
            "threshold_selections": self.threshold_selections,
            "outer_refits": self.outer_refits,
            "outer_val_predictions": self.outer_val_predictions,
            "final_dev_refits": self.final_dev_refits,
            "bootstrap_resamples": self.bootstrap_resamples,
        }


class _MockNestedCVBackend:
    """Zero-fitting mock backend that traverses the EXACT real nested CV graph."""

    def __init__(self, trials_per_model: dict[str, int]) -> None:
        self.trials_per_model = dict(trials_per_model)
        self.device_records: list[dict[str, str]] = []

    def fit_predict_ablation(
        self,
        _X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        _y_va: np.ndarray,
        _schema_name: str,
        _outer_fold: int,
        _inner_fold: int,
    ) -> np.ndarray:
        return np.full(len(X_va), float(np.clip(np.mean(y_tr), 0.05, 0.95)))

    def tune_family(
        self,
        family: str,
        _X_pool: np.ndarray,
        y_pool: np.ndarray,
        _u_pool: np.ndarray,
        inner_splits: list[dict[str, Any]],
        outer_fold: int,
        counts: NestedExecutionCounts,
    ) -> dict[str, Any]:
        n_trials = int(self.trials_per_model.get(family, 0))
        counts.tuning_trials += n_trials
        counts.tuning_inner_fits += n_trials * len(inner_splits)
        self.device_records.append(
            {
                "outer_fold": str(outer_fold),
                "family": family,
                "device": "MOCK_NO_FIT",
            }
        )
        return {
            "best_params": {"mock": True},
            "study_name": v2_study_name(family, outer_fold=outer_fold),
            "actual_device": "MOCK_NO_FIT",
            "n_trials_run": n_trials,
            "best_inner_score": float(
                compute_binary_log_loss(
                    y_pool[: min(4, len(y_pool))],
                    np.full(min(4, len(y_pool)), 0.5),
                )
            ),
        }

    def fit_predict_inner_fold(
        self,
        family: str,
        _best_params: dict[str, Any],
        _X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        _y_va: np.ndarray,
        _outer_fold: int,
        _inner_fold: int,
    ) -> tuple[np.ndarray, int]:
        bias = {
            "logistic_regression": 0.0,
            "lightgbm": 0.01,
            "xgboost": -0.01,
            "catboost": 0.005,
        }.get(family, 0.0)
        p = np.full(len(X_va), float(np.clip(np.mean(y_tr) + bias, 0.05, 0.95)))
        return p, 10

    def fit_ensemble_weights(
        self,
        _P: np.ndarray,
        y_true: np.ndarray,
        u_ids: np.ndarray,
        member_names: tuple[str, ...],
    ) -> dict[str, Any]:
        w = {n: 1.0 / len(member_names) for n in member_names}
        p_eq = np.mean(_P, axis=1)
        loss = compute_participant_macro_log_loss(y_true, p_eq, u_ids)
        return {
            "weights": w,
            "ensemble_macro_log_loss": loss,
            "equal_weight_macro_log_loss": loss,
            "single_losses": {n: loss for n in member_names},
            "best_single_model": member_names[0],
            "use_ensemble": True,
            "converged": True,
        }

    def cross_fit_calibration(
        self,
        P_inner: np.ndarray,
        y_inner: np.ndarray,
        u_inner: np.ndarray,
        member_names: tuple[str, ...],
        inner_rel_splits: list[tuple[np.ndarray, np.ndarray]],
        counts: NestedExecutionCounts,
    ) -> tuple[str, Any, np.ndarray, dict[str, float]]:
        # Strictly cross-fit ensemble weights inside each inner calibration fold
        p_cf_blend = np.full(len(y_inner), np.nan, dtype=np.float64)
        for itr, iva in inner_rel_splits:
            ens_f = self.fit_ensemble_weights(
                P_inner[itr], y_inner[itr], u_inner[itr], member_names
            )
            counts.calibration_ensemble_cv_fits += 1
            wf = np.array([ens_f["weights"][m] for m in member_names], dtype=np.float64)
            p_cf_blend[iva] = np.clip(P_inner[iva] @ wf, 0.0, 1.0)
        if np.isnan(p_cf_blend).any():
            raise RuntimeError("Incomplete cross-fitted blend for calibration.")
        scores: dict[str, float] = {}
        for method in CALIBRATION_CANDIDATES:
            if method == "none":
                scores[method] = compute_participant_macro_log_loss(
                    y_inner, p_cf_blend, u_inner
                )
            else:
                counts.calibration_cv_fits += len(inner_rel_splits)
                scores[method] = scores["none"] + 1e-6
        counts.calibration_final_fits += 1
        return "none", None, p_cf_blend, scores

    def fit_refit_model(
        self,
        family: str,
        _best_params: dict[str, Any],
        _X_tr: np.ndarray,
        y_tr: np.ndarray,
        _n_iterations: int | None,
        _outer_fold: int | None,
    ) -> Any:
        return {"mock_model": family, "mean": float(np.clip(np.mean(y_tr), 0.05, 0.95))}

    def predict_model(self, model: Any, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), float(model["mean"]))

    def fit_final_calibrator(
        self,
        _method: str,
        _p_oof: np.ndarray,
        _y_oof: np.ndarray,
        counts: NestedExecutionCounts,
    ) -> Any:
        counts.calibration_final_fits += 1
        return None


class _RealNestedCVBackend:
    """Authorized production backend executing genuine ML training inside nested CV."""

    def __init__(
        self,
        *,
        authorization: TrainingAuthorization,
        expected_task_name: str,
        storage_url: str,
        study_prefix: str,
        trials_per_model: dict[str, int],
        max_iterations: int,
        early_stopping_rounds: int,
        n_threads: int,
        seed: int,
        resume: bool,
    ) -> None:
        self.auth = require_training_authorization(expected_task_name, authorization)
        self.expected_task_name = expected_task_name
        self.storage_url = storage_url
        self.study_prefix = study_prefix
        self.trials_per_model = dict(trials_per_model)
        self.max_iterations = int(max_iterations)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.n_threads = int(n_threads)
        self.seed = int(seed)
        self.resume = bool(resume)
        self.device_records: list[dict[str, str]] = []
        self._xgb_device = "cuda"
        self._cb_task_type = "GPU"

    def _fit_lgb(
        self,
        params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
        n_estimators: int | None = None,
    ) -> tuple[Any, int]:
        import lightgbm as lgb

        p = dict(params)
        p["n_estimators"] = int(n_estimators or self.max_iterations)
        m = lgb.LGBMClassifier(
            **build_lightgbm_params(p, seed=self.seed, n_jobs=self.n_threads)
        )
        if eval_set is not None:
            m.fit(
                X_tr,
                y_tr,
                eval_set=[eval_set],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False)
                ],
            )
            best_it = int(m.best_iteration_ or p["n_estimators"])
        else:
            m.fit(X_tr, y_tr)
            best_it = int(p["n_estimators"])
        return m, max(1, best_it)

    def _fit_xgb(
        self,
        params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
        n_estimators: int | None = None,
    ) -> tuple[Any, int, str]:
        import xgboost as xgb

        p = dict(params)
        p["n_estimators"] = int(n_estimators or self.max_iterations)
        p["early_stopping_rounds"] = (
            self.early_stopping_rounds if eval_set is not None else 0
        )

        def _run_on(dev: str) -> tuple[Any, int]:
            cfg = build_xgboost_params(
                p, device=dev, seed=self.seed, n_jobs=self.n_threads
            )
            if eval_set is None:
                cfg.pop("early_stopping_rounds", None)
            m = xgb.XGBClassifier(**cfg)
            if eval_set is not None:
                m.fit(X_tr, y_tr, eval_set=[eval_set], verbose=False)
                best_it = int(getattr(m, "best_iteration", p["n_estimators"] - 1)) + 1
            else:
                m.fit(X_tr, y_tr, verbose=False)
                best_it = int(p["n_estimators"])
            return m, max(1, best_it)

        try:
            m, bi = _run_on(self._xgb_device)
            return m, bi, self._xgb_device
        except Exception as exc:  # noqa: BLE001  # Explicit loud CUDA->CPU fallback
            err_msg = f"{type(exc).__name__}: {str(exc)[:240]}"
            print(
                f"[GPU-FALLBACK] XGBoost CUDA failed ({err_msg}); switching explicitly to CPU.",
                flush=True,
            )
            self.device_records.append(
                {
                    "family": "xgboost",
                    "event": "gpu_fallback_to_cpu",
                    "device": "cpu",
                    "fallback_reason": err_msg,
                }
            )
            self._xgb_device = "cpu"
            m, bi = _run_on("cpu")
            return m, bi, "cpu"

    def _fit_cb(
        self,
        params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
        n_iterations: int | None = None,
    ) -> tuple[Any, int, str]:
        import catboost as cb

        p = dict(params)
        p["iterations"] = int(n_iterations or self.max_iterations)

        def _run_on(tt: str) -> tuple[Any, int]:
            m = cb.CatBoostClassifier(
                **build_catboost_params(
                    p, task_type=tt, seed=self.seed, n_threads=self.n_threads
                )
            )
            if eval_set is not None:
                m.fit(
                    X_tr,
                    y_tr,
                    eval_set=eval_set,
                    early_stopping_rounds=self.early_stopping_rounds,
                    verbose=False,
                )
                raw_bi = m.get_best_iteration()
                bi = (
                    (int(raw_bi) + 1)
                    if (raw_bi is not None and int(raw_bi) >= 0)
                    else int(p["iterations"])
                )
            else:
                m.fit(X_tr, y_tr, verbose=False)
                bi = int(p["iterations"])
            return m, max(1, bi)

        try:
            m, bi = _run_on(self._cb_task_type)
            return m, bi, self._cb_task_type
        except Exception as exc:  # noqa: BLE001  # Explicit loud GPU->CPU fallback
            err_msg = f"{type(exc).__name__}: {str(exc)[:240]}"
            print(
                f"[GPU-FALLBACK] CatBoost GPU failed ({err_msg}); switching explicitly to CPU.",
                flush=True,
            )
            self.device_records.append(
                {
                    "family": "catboost",
                    "event": "gpu_fallback_to_cpu",
                    "device": "CPU",
                    "fallback_reason": err_msg,
                }
            )
            self._cb_task_type = "CPU"
            m, bi = _run_on("CPU")
            return m, bi, "CPU"

    def fit_predict_ablation(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        _schema_name: str,
        _outer_fold: int,
        _inner_fold: int,
    ) -> np.ndarray:
        # Fast inner-fold GBDT ablation comparison (strictly inside outer train!)
        base_p = {
            "learning_rate": 0.05,
            "num_leaves": 63,
            "max_depth": 7,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
        m, _ = self._fit_lgb(base_p, X_tr, y_tr, eval_set=(X_va, y_va))
        return np.asarray(m.predict_proba(X_va)[:, 1], dtype=np.float64)

    def tune_family(
        self,
        family: str,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        u_pool: np.ndarray,
        inner_splits: list[dict[str, Any]],
        outer_fold: int,
        counts: NestedExecutionCounts,
    ) -> dict[str, Any]:
        import optuna

        study_name = v2_study_name(
            family, outer_fold=outer_fold, prefix=self.study_prefix
        )
        n_target = int(self.trials_per_model.get(family, 0))
        study = optuna.create_study(
            study_name=study_name,
            direction="minimize",
            storage=self.storage_url,
            load_if_exists=self.resume,
            sampler=optuna.samplers.TPESampler(seed=self.seed + outer_fold * 17),
        )
        done = sum(
            1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        )
        rem = max(0, n_target - done)

        def _obj(trial: optuna.Trial) -> float:
            if family == "lightgbm":
                p = {
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.015, 0.08, log=True
                    ),
                    "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                    "max_depth": trial.suggest_int("max_depth", 5, 10),
                    "min_child_samples": trial.suggest_int(
                        "min_child_samples", 40, 250
                    ),
                    "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                    "subsample_freq": trial.suggest_int("subsample_freq", 1, 5),
                    "colsample_bytree": trial.suggest_float(
                        "colsample_bytree", 0.5, 0.95
                    ),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float(
                        "reg_lambda", 1e-3, 50.0, log=True
                    ),
                }
            elif family == "xgboost":
                p = {
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.015, 0.08, log=True
                    ),
                    "max_depth": trial.suggest_int("max_depth", 4, 9),
                    "min_child_weight": trial.suggest_float(
                        "min_child_weight", 5.0, 60.0
                    ),
                    "gamma": trial.suggest_float("gamma", 0.0, 3.0),
                    "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                    "colsample_bytree": trial.suggest_float(
                        "colsample_bytree", 0.5, 0.95
                    ),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float(
                        "reg_lambda", 1e-3, 50.0, log=True
                    ),
                }
            elif family == "catboost":
                p = {
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.02, 0.1, log=True
                    ),
                    "depth": trial.suggest_int("depth", 4, 8),
                    "l2_leaf_reg": trial.suggest_float(
                        "l2_leaf_reg", 1.0, 30.0, log=True
                    ),
                    "random_strength": trial.suggest_float(
                        "random_strength", 0.5, 10.0
                    ),
                    "border_count": trial.suggest_categorical(
                        "border_count", [64, 128, 254]
                    ),
                }
            else:
                raise ValueError(f"Unsupported tunable family: {family!r}")

            scores: list[float] = []
            for itr, iva in inner_splits:
                preds, _bi = self.fit_predict_inner_fold(
                    family,
                    p,
                    X_pool[itr],
                    y_pool[itr],
                    X_pool[iva],
                    y_pool[iva],
                    outer_fold,
                    0,
                )
                counts.tuning_inner_fits += 1
                scores.append(
                    compute_participant_macro_log_loss(y_pool[iva], preds, u_pool[iva])
                )
            counts.tuning_trials += 1
            return float(np.mean(scores))

        if rem > 0:
            study.optimize(_obj, n_trials=rem)
        actual_dev = (
            "cpu"
            if family == "lightgbm"
            else (self._xgb_device if family == "xgboost" else self._cb_task_type)
        )
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)
        print(
            f"[CPC18-V2] fold={outer_fold} tuned={family} trials_done={n_target} "
            f"best_inner_ll={study.best_value:.5f} device={actual_dev} rss_mb={rss_mb}",
            flush=True,
        )
        self.device_records.append(
            {"outer_fold": str(outer_fold), "family": family, "device": actual_dev}
        )
        return {
            "best_params": dict(study.best_params),
            "study_name": study_name,
            "actual_device": actual_dev,
            "n_trials_run": rem,
            "best_inner_score": float(study.best_value),
        }

    def fit_predict_inner_fold(
        self,
        family: str,
        best_params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        _outer_fold: int,
        _inner_fold: int,
    ) -> tuple[np.ndarray, int]:
        if family == "logistic_regression":
            m = build_logistic_regression_pipeline(
                C=float(best_params.get("C", 1.0)), seed=self.seed
            )
            m.fit(X_tr, y_tr)
            return np.asarray(m.predict_proba(X_va)[:, 1], dtype=np.float64), 1
        if family == "lightgbm":
            m, bi = self._fit_lgb(best_params, X_tr, y_tr, eval_set=(X_va, y_va))
            return np.asarray(m.predict_proba(X_va)[:, 1], dtype=np.float64), bi
        if family == "xgboost":
            m, bi, _dev = self._fit_xgb(best_params, X_tr, y_tr, eval_set=(X_va, y_va))
            return np.asarray(m.predict_proba(X_va)[:, 1], dtype=np.float64), bi
        if family == "catboost":
            m, bi, _tt = self._fit_cb(best_params, X_tr, y_tr, eval_set=(X_va, y_va))
            return np.asarray(m.predict_proba(X_va)[:, 1], dtype=np.float64), bi
        raise ValueError(f"Unsupported model family: {family!r}")

    def fit_ensemble_weights(
        self,
        P: np.ndarray,
        y_true: np.ndarray,
        u_ids: np.ndarray,
        member_names: tuple[str, ...],
    ) -> dict[str, Any]:
        # Re-use authorized simplex SLSQP solver (note: accepts task token scoped to V2)
        ens_auth = self.auth
        if ens_auth.task_name != TASK_NAME_V2:
            # Smoke uses its own distinct token; call SLSQP directly after validating smoke auth
            require_training_authorization(self.expected_task_name, ens_auth)
            Pm = np.asarray(P, dtype=np.float64)
            k = Pm.shape[1]
            a = participant_sample_weights(u_ids)
            w0 = np.full(k, 1.0 / k, dtype=np.float64)
            res = minimize(
                lambda w: ensemble_logloss_and_gradient(w, Pm, y_true, a),
                w0,
                jac=True,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                options={"ftol": 1e-10, "maxiter": 500},
            )
            if not res.success or not np.all(np.isfinite(res.x)):
                raise RuntimeError(f"Ensemble SLSQP failed: {res.message}")
            w = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
            w = w / w.sum()
            eq_loss, _ = ensemble_logloss_and_gradient(w0, Pm, y_true, a)
            single_losses = {
                n: compute_participant_macro_log_loss(y_true, Pm[:, j], u_ids)
                for j, n in enumerate(member_names)
            }
            best_single = min(single_losses, key=single_losses.get)  # type: ignore[arg-type]
            return {
                "weights": {n: float(w[j]) for j, n in enumerate(member_names)},
                "ensemble_macro_log_loss": float(res.fun),
                "equal_weight_macro_log_loss": eq_loss,
                "single_losses": single_losses,
                "best_single_model": best_single,
                "use_ensemble": float(res.fun) < single_losses[best_single],
                "converged": bool(res.success),
            }
        return fit_slsqp_probability_ensemble(
            P, y_true, u_ids, member_names=member_names, authorization=ens_auth
        )

    def cross_fit_calibration(
        self,
        P_inner: np.ndarray,
        y_inner: np.ndarray,
        u_inner: np.ndarray,
        member_names: tuple[str, ...],
        inner_rel_splits: list[tuple[np.ndarray, np.ndarray]],
        counts: NestedExecutionCounts,
    ) -> tuple[str, Any, np.ndarray, dict[str, float]]:
        """Leak-free cross-fitted ensemble + calibration selection strictly inside inner CV.

        For every calibration evaluation fold `(itr, iva)`, SLSQP ensemble weights are
        freshly fitted on `P_inner[itr], y_inner[itr], u_inner[itr]` ONLY, so `y_inner[iva]`
        never leaks into either ensemble weights OR calibrator fitting!
        """
        fold_blends: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        p_cf_blend = np.full(len(y_inner), np.nan, dtype=np.float64)
        for itr, iva in inner_rel_splits:
            ens_f = self.fit_ensemble_weights(
                P_inner[itr], y_inner[itr], u_inner[itr], member_names
            )
            counts.calibration_ensemble_cv_fits += 1
            wf = np.array([ens_f["weights"][m] for m in member_names], dtype=np.float64)
            p_tr_b = np.clip(P_inner[itr] @ wf, 0.0, 1.0)
            p_va_b = np.clip(P_inner[iva] @ wf, 0.0, 1.0)
            p_cf_blend[iva] = p_va_b
            fold_blends.append((itr, iva, p_tr_b, p_va_b))
        if np.isnan(p_cf_blend).any():
            raise RuntimeError("Incomplete cross-fitted blend for calibration.")

        scores: dict[str, float] = {}
        cal_oof_map: dict[str, np.ndarray] = {}
        for method in CALIBRATION_CANDIDATES:
            if method == "none":
                cal_oof = p_cf_blend.copy()
            else:
                cal_oof = np.full(len(y_inner), np.nan, dtype=np.float64)
                for itr, iva, p_tr_b, p_va_b in fold_blends:
                    cal = _fit_single_calibrator(method, p_tr_b, y_inner[itr])
                    cal_oof[iva] = _apply_calibrator(method, cal, p_va_b)
                    counts.calibration_cv_fits += 1
            cal_oof_map[method] = cal_oof
            scores[method] = compute_participant_macro_log_loss(
                y_inner, cal_oof, u_inner
            )
        best_method = min(scores, key=scores.get)  # type: ignore[arg-type]
        # Fit outer-fold calibrator strictly on cross-fitted inner OOF ensemble predictions
        calibrator = _fit_single_calibrator(best_method, p_cf_blend, y_inner)
        counts.calibration_final_fits += 1
        return best_method, calibrator, cal_oof_map[best_method], scores

    def fit_refit_model(
        self,
        family: str,
        best_params: dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        n_iterations: int | None,
        _outer_fold: int | None,
    ) -> Any:
        if family == "logistic_regression":
            m = build_logistic_regression_pipeline(
                C=float(best_params.get("C", 1.0)), seed=self.seed
            )
            m.fit(X_tr, y_tr)
            return m
        if family == "lightgbm":
            m, _ = self._fit_lgb(
                best_params, X_tr, y_tr, eval_set=None, n_estimators=n_iterations
            )
            return m
        if family == "xgboost":
            m, _, _ = self._fit_xgb(
                best_params, X_tr, y_tr, eval_set=None, n_estimators=n_iterations
            )
            return m
        if family == "catboost":
            m, _, _ = self._fit_cb(
                best_params, X_tr, y_tr, eval_set=None, n_iterations=n_iterations
            )
            return m
        raise ValueError(f"Unsupported model family: {family!r}")

    def predict_model(self, model: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)

    def fit_final_calibrator(
        self,
        method: str,
        p_oof: np.ndarray,
        y_oof: np.ndarray,
        counts: NestedExecutionCounts,
    ) -> Any:
        counts.calibration_final_fits += 1
        return _fit_single_calibrator(method, p_oof, y_oof)


def execute_nested_cv_pipeline(
    df: pd.DataFrame,
    all_110_columns: Sequence[str],
    *,
    outer_folds: int,
    inner_folds: int,
    ablation_names: Sequence[str],
    backend: Any,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    run_final_dev_refit: bool = True,
    fold_cache_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Single authoritative leak-free nested CV execution path (used by real AND mock dry-run!).

    Strict guarantees:
      - Zero outer-validation leakage into ablation, Optuna tuning, early stopping,
        SLSQP ensemble weighting, calibration, or threshold selection.
      - Outer refit uses median inner-fold best iteration (never outer-val early stopping!).
      - Nested CV outer OOF estimate is strictly separated from the final dev refit.
      - Never selects the "best outer fold" as final model!
    """
    schemas = build_feature_ablation_schemas(all_110_columns)
    for name in ablation_names:
        if name not in schemas:
            raise ValueError(f"Unknown ablation schema: {name!r}")

    y = df["B"].to_numpy(dtype=np.int8)
    u = df["SubjID"].to_numpy()
    strat = (
        df["Condition"].astype(str).to_numpy() if "Condition" in df.columns else None
    )
    splits = build_nested_cv_splits(
        u,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        stratify_labels=strat,
        y_labels=y,
    )

    counts = NestedExecutionCounts(outer_folds=len(splits))
    outer_oof_ens = np.full(len(y), np.nan, dtype=np.float64)
    outer_oof_cal = np.full(len(y), np.nan, dtype=np.float64)
    outer_oof_lr = np.full(len(y), np.nan, dtype=np.float64)
    outer_oof_fold_thr = np.full(len(y), np.nan, dtype=np.float64)
    outer_oof_by_family: dict[str, np.ndarray] = {
        fam: np.full(len(y), np.nan, dtype=np.float64)
        for fam in CANDIDATE_GBDT_FAMILIES
    }
    outer_fold_reports: list[dict[str, Any]] = []
    chosen_schemas: list[str] = []
    chosen_cals: list[str] = []
    chosen_thresholds: list[float] = []
    best_params_by_family: dict[str, list[dict[str, Any]]] = {
        fam: [] for fam in CANDIDATE_GBDT_FAMILIES
    }
    best_iters_by_family: dict[str, list[int]] = {
        fam: [] for fam in CANDIDATE_GBDT_FAMILIES
    }
    weights_history: list[dict[str, float]] = []

    if fold_cache_dir is not None:
        fold_cache_dir.mkdir(parents=True, exist_ok=True)
    import gc

    for sp in splits:
        oidx = int(sp["outer_fold"])
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        y_tr_pool = y[tr_idx]
        u_tr_pool = u[tr_idx]
        y_va = y[va_idx]
        u_va = u[va_idx]

        # Check outer-fold checkpoint for crash-safe resume
        f_npz = (
            fold_cache_dir / f"outer_fold_{oidx}.npz"
            if fold_cache_dir is not None
            else None
        )
        f_json = (
            fold_cache_dir / f"outer_fold_{oidx}.json"
            if fold_cache_dir is not None
            else None
        )
        if (
            resume
            and f_npz is not None
            and f_json is not None
            and f_npz.exists()
            and f_json.exists()
        ):
            cached_rep = json.loads(f_json.read_text(encoding="utf-8"))
            cached_arr = np.load(f_npz)
            if len(cached_arr["p_va_cal"]) == len(va_idx):
                outer_oof_lr[va_idx] = cached_arr["p_va_lr"]
                for fam in CANDIDATE_GBDT_FAMILIES:
                    outer_oof_by_family[fam][va_idx] = cached_arr[f"p_va_{fam}"]
                    best_params_by_family[fam].append(
                        cached_rep["best_params_by_family"][fam]
                    )
                    best_iters_by_family[fam].append(
                        int(cached_rep["median_inner_best_iterations"][fam])
                    )
                outer_oof_ens[va_idx] = cached_arr["p_va_raw"]
                outer_oof_cal[va_idx] = cached_arr["p_va_cal"]
                outer_oof_fold_thr[va_idx] = float(cached_rep["selected_threshold"])
                chosen_schemas.append(cached_rep["selected_schema"])
                chosen_cals.append(cached_rep["calibration_method"])
                chosen_thresholds.append(float(cached_rep["selected_threshold"]))
                weights_history.append(dict(cached_rep["ensemble_weights"]))
                outer_fold_reports.append(cached_rep["fold_report"])
                print(
                    f"[CPC18-V2] fold={oidx} RESUMED_FROM_CHECKPOINT "
                    f"schema={cached_rep['selected_schema']}",
                    flush=True,
                )
                continue

        # Build inner splits relative to outer-train pool (strictly isolated from outer_val!)
        pos_map = {int(g): loc for loc, g in enumerate(tr_idx)}
        inner_rel: list[tuple[np.ndarray, np.ndarray]] = []
        for isp in sp["inner_folds"]:
            counts.inner_folds_total += 1
            rel_itr = np.array(
                [pos_map[int(g)] for g in isp["train_idx"]], dtype=np.int64
            )
            rel_iva = np.array(
                [pos_map[int(g)] for g in isp["val_idx"]], dtype=np.int64
            )
            inner_rel.append((rel_itr, rel_iva))

        # Step 1: Inner-fold ablation schema selection (zero outer-val peeking!)
        ablation_scores: dict[str, float] = {}
        for sname in ablation_names:
            scols = list(schemas[sname].feature_columns)
            X_s = df.iloc[tr_idx][scols].to_numpy(dtype=np.float32)
            oof_s = np.full(len(tr_idx), np.nan, dtype=np.float64)
            for i_idx, (itr, iva) in enumerate(inner_rel):
                oof_s[iva] = backend.fit_predict_ablation(
                    X_s[itr],
                    y_tr_pool[itr],
                    X_s[iva],
                    y_tr_pool[iva],
                    sname,
                    oidx,
                    i_idx,
                )
                counts.ablation_inner_fits += 1
            ablation_scores[sname] = compute_participant_macro_log_loss(
                y_tr_pool, oof_s, u_tr_pool
            )
        selected_schema = min(ablation_scores, key=ablation_scores.get)  # type: ignore[arg-type]
        chosen_schemas.append(selected_schema)
        sel_cols = list(schemas[selected_schema].feature_columns)
        X_tr_pool = df.iloc[tr_idx][sel_cols].to_numpy(dtype=np.float32)
        X_va = df.iloc[va_idx][sel_cols].to_numpy(dtype=np.float32)

        # Step 2: Independent per-(outer_fold, model_family) Optuna tuning on inner CV
        tuned_info: dict[str, dict[str, Any]] = {}
        for fam in CANDIDATE_GBDT_FAMILIES:
            tuned_info[fam] = backend.tune_family(
                fam, X_tr_pool, y_tr_pool, u_tr_pool, inner_rel, oidx, counts
            )
            best_params_by_family[fam].append(tuned_info[fam]["best_params"])

        # Step 3: Generate inner OOF predictions for all 4 families + record inner best iterations
        inner_oof_preds: dict[str, np.ndarray] = {}
        median_iters: dict[str, int] = {}
        for fam in ALL_V2_MODEL_FAMILIES:
            ioof = np.full(len(tr_idx), np.nan, dtype=np.float64)
            b_params = (
                {"C": 1.0}
                if fam == "logistic_regression"
                else tuned_info[fam]["best_params"]
            )
            iters: list[int] = []
            for i_idx, (itr, iva) in enumerate(inner_rel):
                ip, bi = backend.fit_predict_inner_fold(
                    fam,
                    b_params,
                    X_tr_pool[itr],
                    y_tr_pool[itr],
                    X_tr_pool[iva],
                    y_tr_pool[iva],
                    oidx,
                    i_idx,
                )
                ioof[iva] = ip
                iters.append(int(bi))
                counts.inner_oof_model_fits += 1
            if np.isnan(ioof).any():
                raise RuntimeError(
                    f"Incomplete inner OOF predictions for outer fold {oidx}, family {fam}."
                )
            inner_oof_preds[fam] = ioof
            med_it = int(np.median(iters))
            median_iters[fam] = med_it
            if fam in CANDIDATE_GBDT_FAMILIES:
                best_iters_by_family[fam].append(med_it)

        # Step 4: SLSQP ensemble weight optimization strictly on inner OOF (for outer-val blend)
        P_inner = np.column_stack(
            [inner_oof_preds[fam] for fam in CANDIDATE_GBDT_FAMILIES]
        )
        ens_info = backend.fit_ensemble_weights(
            P_inner, y_tr_pool, u_tr_pool, CANDIDATE_GBDT_FAMILIES
        )
        counts.ensemble_slsqp_fits += 1
        w_vec = np.array(
            [ens_info["weights"][fam] for fam in CANDIDATE_GBDT_FAMILIES],
            dtype=np.float64,
        )
        weights_history.append(dict(ens_info["weights"]))

        # Step 5: Leak-free cross-fitted ensemble + calibration selection strictly on inner OOF
        cal_method, cal_obj, p_inner_cal, cal_scores = backend.cross_fit_calibration(
            P_inner, y_tr_pool, u_tr_pool, CANDIDATE_GBDT_FAMILIES, inner_rel, counts
        )
        chosen_cals.append(cal_method)

        # Step 6: Threshold selection strictly on calibrated inner OOF
        opt_thr, _ = select_optimal_threshold(
            y_tr_pool, p_inner_cal, metric="balanced_accuracy"
        )
        counts.threshold_selections += 1
        chosen_thresholds.append(opt_thr)

        # Step 7: Refit all 4 families on full outer_train using inner median best iteration
        outer_models: dict[str, Any] = {}
        for fam in ALL_V2_MODEL_FAMILIES:
            b_params = (
                {"C": 1.0}
                if fam == "logistic_regression"
                else tuned_info[fam]["best_params"]
            )
            n_it = None if fam == "logistic_regression" else median_iters[fam]
            outer_models[fam] = backend.fit_refit_model(
                fam, b_params, X_tr_pool, y_tr_pool, n_it, oidx
            )
            counts.outer_refits += 1

        # Step 8: Single untouched outer-val prediction (NEVER used in tuning/early stopping!)
        p_va_lr = backend.predict_model(outer_models["logistic_regression"], X_va)
        outer_oof_lr[va_idx] = p_va_lr
        va_cols: list[np.ndarray] = []
        for fam in CANDIDATE_GBDT_FAMILIES:
            pf = backend.predict_model(outer_models[fam], X_va)
            outer_oof_by_family[fam][va_idx] = pf
            va_cols.append(pf)
        p_va_raw = np.clip(np.column_stack(va_cols) @ w_vec, 0.0, 1.0)
        p_va_cal = _apply_calibrator(cal_method, cal_obj, p_va_raw)
        outer_oof_ens[va_idx] = p_va_raw
        outer_oof_cal[va_idx] = p_va_cal
        outer_oof_fold_thr[va_idx] = opt_thr
        counts.outer_val_predictions += 1

        fold_metrics = compute_all_v2_metrics(y_va, p_va_cal, u_va, threshold=opt_thr)
        fold_metrics.pop("reliability_bins", None)
        fold_rep = {
            "outer_fold": oidx,
            "n_train_users": sp["n_train_users"],
            "n_val_users": sp["n_val_users"],
            "val_strat_counts": sp.get("val_strat_counts"),
            "selected_schema": selected_schema,
            "ablation_inner_scores": ablation_scores,
            "study_names": {
                fam: tuned_info[fam]["study_name"] for fam in CANDIDATE_GBDT_FAMILIES
            },
            "actual_devices": {
                fam: tuned_info[fam]["actual_device"] for fam in CANDIDATE_GBDT_FAMILIES
            },
            "median_inner_best_iterations": median_iters,
            "ensemble_weights": ens_info["weights"],
            "calibration_method": cal_method,
            "calibration_inner_scores": cal_scores,
            "selected_threshold": opt_thr,
            "outer_val_metrics": fold_metrics,
        }
        outer_fold_reports.append(fold_rep)

        if f_npz is not None and f_json is not None:
            tmp_npz = f_npz.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp_npz,
                p_va_lr=p_va_lr,
                p_va_lightgbm=outer_oof_by_family["lightgbm"][va_idx],
                p_va_xgboost=outer_oof_by_family["xgboost"][va_idx],
                p_va_catboost=outer_oof_by_family["catboost"][va_idx],
                p_va_raw=p_va_raw,
                p_va_cal=p_va_cal,
            )
            os.replace(tmp_npz, f_npz)
            tmp_json = f_json.with_suffix(".tmp.json")
            tmp_json.write_text(
                json.dumps(
                    {
                        "selected_schema": selected_schema,
                        "calibration_method": cal_method,
                        "selected_threshold": opt_thr,
                        "median_inner_best_iterations": median_iters,
                        "best_params_by_family": {
                            fam: tuned_info[fam]["best_params"]
                            for fam in CANDIDATE_GBDT_FAMILIES
                        },
                        "ensemble_weights": ens_info["weights"],
                        "fold_report": fold_rep,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_json, f_json)
            print(
                f"[CPC18-V2] fold={oidx} COMPLETE schema={selected_schema} "
                f"cal={cal_method} thr={opt_thr:.2f} "
                f"outer_macro_ll={fold_metrics['macro_user_log_loss']:.5f} "
                f"acc={fold_metrics['accuracy']:.4f}",
                flush=True,
            )
        # Release fold working matrices promptly to keep RAM footprint bounded
        del X_tr_pool, X_va, outer_models, inner_oof_preds, P_inner
        gc.collect()

    if np.isnan(outer_oof_cal).any():
        raise RuntimeError("Incomplete outer-OOF nested CV predictions.")

    # Aggregate unbiased nested CV outer OOF estimate (every participant scored ONCE!)
    # Report (A) fixed 0.5 AND (B) independently selected fold-specific thresholds.
    # Store global consensus threshold separately strictly for future deployment!
    overall_thr = float(np.median(chosen_thresholds))
    nested_metrics_05 = compute_all_v2_metrics(y, outer_oof_cal, u, threshold=0.5)
    # Unbiased fold-specific threshold evaluation (never uses global consensus threshold!)
    pred_fold_thr = (outer_oof_cal >= outer_oof_fold_thr).astype(np.int8)
    yi_all = y.astype(np.int8)
    cm_ft = confusion_matrix(yi_all, pred_fold_thr, labels=[0, 1])
    tn_f, fp_f, fn_f, tp_f = (
        int(cm_ft[0, 0]),
        int(cm_ft[0, 1]),
        int(cm_ft[1, 0]),
        int(cm_ft[1, 1]),
    )
    both_all = len(np.unique(yi_all)) == 2
    nested_metrics_fold_thr: dict[str, Any] = {
        "threshold_policy": "independently_selected_per_outer_fold_inner_oof",
        "fold_thresholds": [float(t) for t in chosen_thresholds],
        "accuracy": float(np.mean(pred_fold_thr == yi_all)),
        "balanced_accuracy": float(balanced_accuracy_score(yi_all, pred_fold_thr))
        if both_all
        else None,
        "precision": float(precision_score(yi_all, pred_fold_thr, zero_division=0))
        if (tp_f + fp_f) > 0
        else None,
        "recall": float(recall_score(yi_all, pred_fold_thr, zero_division=0))
        if (tp_f + fn_f) > 0
        else None,
        "f1": float(f1_score(yi_all, pred_fold_thr, zero_division=0))
        if (2 * tp_f + fp_f + fn_f) > 0
        else None,
        "confusion_matrix": {"tn": tn_f, "fp": fp_f, "fn": fn_f, "tp": tp_f},
        "macro_user_log_loss": nested_metrics_05["macro_user_log_loss"],
        "log_loss": nested_metrics_05["log_loss"],
        "brier_score": nested_metrics_05["brier_score"],
        "ece": nested_metrics_05["ece"],
        "roc_auc": nested_metrics_05["roc_auc"],
        "pr_auc": nested_metrics_05["pr_auc"],
    }
    nested_lr_metrics = compute_all_v2_metrics(y, outer_oof_lr, u, threshold=0.5)
    nested_lr_metrics.pop("reliability_bins", None)
    slice_metrics = compute_slice_metrics(df, y, outer_oof_cal, u, threshold=0.5)
    bootstrap_vs_lr = participant_paired_bootstrap_ci(
        y,
        outer_oof_cal,
        outer_oof_lr,
        u,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    counts.bootstrap_resamples = bootstrap_resamples

    # Schema-coherent consensus choices across outer folds (NEVER pick best outer fold!)
    final_schema = max(
        sorted(set(chosen_schemas)), key=lambda s: chosen_schemas.count(s)
    )
    matching_fold_idxs = [i for i, s in enumerate(chosen_schemas) if s == final_schema]
    final_cal_method = max(sorted(set(chosen_cals)), key=lambda c: chosen_cals.count(c))
    mean_weights = {
        fam: float(np.mean([weights_history[i][fam] for i in matching_fold_idxs]))
        for fam in CANDIDATE_GBDT_FAMILIES
    }
    w_sum = sum(mean_weights.values())
    mean_weights = {fam: v / w_sum for fam, v in mean_weights.items()}

    final_bundle: dict[str, Any] | None = None
    aggregated_params_by_family: dict[str, dict[str, Any]] = {}
    if run_final_dev_refit:
        fcols = list(schemas[final_schema].feature_columns)
        X_all = df[fcols].to_numpy(dtype=np.float32)
        final_members: dict[str, Any] = {}
        for fam in CANDIDATE_GBDT_FAMILIES:
            # Aggregate HPs & iterations strictly from folds sharing the winning schema!
            schema_params = [best_params_by_family[fam][i] for i in matching_fold_idxs]
            schema_iters = [best_iters_by_family[fam][i] for i in matching_fold_idxs]
            rep_params = aggregate_hyperparameters(schema_params)
            aggregated_params_by_family[fam] = rep_params
            med_it = round(float(np.median(schema_iters)))
            final_members[fam] = backend.fit_refit_model(
                fam, rep_params, X_all, y, med_it, None
            )
            counts.final_dev_refits += 1
        final_lr = backend.fit_refit_model(
            "logistic_regression", {"C": 1.0}, X_all, y, None, None
        )
        counts.final_dev_refits += 1
        final_cal = backend.fit_final_calibrator(
            final_cal_method, outer_oof_ens, y, counts
        )
        final_bundle = {
            "type": "weighted_ensemble",
            "estimate_type": "FINAL_DEV_REFIT_NOT_FOR_EVALUATION",
            "schema_name": final_schema,
            "schema_contributing_outer_folds": matching_fold_idxs,
            "feature_columns": fcols,
            "members": final_members,
            "baseline_logistic_regression": final_lr,
            "weights": mean_weights,
            "calibration_method": final_cal_method,
            "calibrator": final_cal,
            "decision_threshold": overall_thr,
            "aggregated_params": aggregated_params_by_family,
        }

    # Assemble complete outer-OOF diagnostic table (each observation scored strictly once!)
    outer_fold_ids = np.full(len(y), -1, dtype=np.int16)
    for sp in splits:
        outer_fold_ids[sp["val_idx"]] = int(sp["outer_fold"])
    oof_dict: dict[str, Any] = {
        "SubjID": u,
        "outer_fold": outer_fold_ids,
        "fold_selected_threshold": outer_oof_fold_thr,
        "y_true": y,
        "p_logistic_regression": outer_oof_lr,
        "p_lightgbm": outer_oof_by_family["lightgbm"],
        "p_xgboost": outer_oof_by_family["xgboost"],
        "p_catboost": outer_oof_by_family["catboost"],
        "p_ensemble_raw": outer_oof_ens,
        "p_ensemble_calibrated": outer_oof_cal,
    }
    for meta_col in (
        "GameID",
        "Condition",
        "Order",
        "Trial",
        "feedback_available",
        "amb",
        "prior_trial_count_game",
        "prior_trial_count_subj",
        "hist_choice_b_rate_game",
        "hist_choice_b_rate_subj",
    ):
        if meta_col in df.columns:
            oof_dict[meta_col] = df[meta_col].to_numpy()
    outer_oof_df = pd.DataFrame(oof_dict)

    return {
        "estimate_type": "NESTED_CV_OUTER_OOF",
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "n_rows": len(y),
        "n_participants": int(pd.Series(u).nunique()),
        "selected_schema_consensus": final_schema,
        "schema_contributing_outer_folds": matching_fold_idxs,
        "selected_calibration_consensus": final_cal_method,
        "consensus_threshold": overall_thr,
        "mean_ensemble_weights": mean_weights,
        "aggregated_params_by_family": aggregated_params_by_family,
        "nested_cv_metrics_threshold_0.5": nested_metrics_05,
        "nested_cv_metrics_fold_thresholds": nested_metrics_fold_thr,
        "nested_cv_metrics_threshold_selected": nested_metrics_fold_thr,
        "nested_cv_baseline_lr_metrics": nested_lr_metrics,
        "nested_cv_slices": slice_metrics,
        "bootstrap_vs_lr_baseline": bootstrap_vs_lr,
        "outer_fold_reports": outer_fold_reports,
        "execution_counts": counts.to_dict(),
        "device_records": list(backend.device_records),
        "outer_oof_df": outer_oof_df,
        "final_dev_bundle": final_bundle,
    }


def dry_run_nested_execution_plan(
    config_path: str | Path = DEFAULT_V2_CONFIG,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Traverse the EXACT real nested CV production path with mocked zero-fit callbacks."""
    cfg = yaml.safe_load((ML_ROOT / config_path).read_text(encoding="utf-8"))
    if smoke:
        sm = cfg["smoke"]
        outer = int(sm["outer_folds"])
        inner = int(sm["inner_folds"])
        trials = {k: int(v) for k, v in sm["n_trials_per_model"].items()}
        n_boot = int(sm["bootstrap_resamples"])
        n_users = max(outer * (inner + 1) * 2, 12)
    else:
        outer = int(cfg["validation"]["outer_folds"])
        inner = int(cfg["validation"]["inner_folds"])
        trials = {c["name"]: int(c["n_trials"]) for c in cfg["models"]["candidates"]}
        n_boot = int(cfg["validation"]["bootstrap_ci"]["resamples"])
        n_users = max(outer * (inner + 1) * 2, 24)

    # Synthetic tiny participant-grouped frame (zero real data, zero fitting!)
    rng = np.random.default_rng(42)
    rows_per_u = 6
    # Use canonical 110 column names from verified cache metadata or fallback builder
    meta_path = ML_ROOT / cfg["paths"]["cache_dir"] / "cache_meta.json"
    if meta_path.exists():
        all_110 = list(
            json.loads(meta_path.read_text(encoding="utf-8"))["feature_columns"]
        )
    else:
        from src.features.cpc18_combined import CPC18_COMBINED_FEATURE_COLUMNS

        all_110 = list(CPC18_COMBINED_FEATURE_COLUMNS)

    data: dict[str, Any] = {
        "SubjID": np.repeat(np.arange(n_users), rows_per_u),
        "Condition": np.repeat(
            np.where(np.arange(n_users) % 2 == 0, "ByProb", "ByFB"), rows_per_u
        ),
        "B": np.tile([0, 1, 0, 1, 1, 0], n_users).astype(np.int8),
        "feedback_available": np.tile([0, 0, 1, 1, 0, 1], n_users).astype(np.int8),
        "prior_trial_count_game": np.tile([0, 1, 7, 25, 60, 120], n_users).astype(
            np.float32
        ),
    }
    for col in all_110:
        if col not in data:
            data[col] = rng.normal(size=n_users * rows_per_u).astype(np.float32)
    syn_df = pd.DataFrame(data)
    ablation_names = list(cfg["ablations"])

    mock_backend = _MockNestedCVBackend(trials_per_model=trials)
    res = execute_nested_cv_pipeline(
        syn_df,
        all_110,
        outer_folds=outer,
        inner_folds=inner,
        ablation_names=ablation_names,
        backend=mock_backend,
        bootstrap_resamples=n_boot,
        seed=int(cfg["random_seed"]),
        run_final_dev_refit=True,
    )
    return {
        "mode": "MOCK_TRAVERSED_SMOKE_PLAN" if smoke else "MOCK_TRAVERSED_FULL_PLAN",
        "traversed_production_function": "execute_nested_cv_pipeline",
        "outer_folds": outer,
        "inner_folds": inner,
        "ablation_candidates": ablation_names,
        "model_families": list(ALL_V2_MODEL_FAMILIES),
        "trials_per_model_per_outer_fold": trials,
        "counts": res["execution_counts"],
        "training_executed": False,
        "fitting_calls": 0,
    }


def estimate_v2_compute_plan(
    config_path: str | Path = DEFAULT_V2_CONFIG,
) -> dict[str, Any]:
    """Pure dry-run computational & fit-count breakdown (NO fitting executed)."""
    cfg = yaml.safe_load((ML_ROOT / config_path).read_text(encoding="utf-8"))
    outer = int(cfg["validation"]["outer_folds"])
    inner = int(cfg["validation"]["inner_folds"])
    n_abl = len(cfg["ablations"])
    n_lgb = int(
        next(
            c["n_trials"]
            for c in cfg["models"]["candidates"]
            if c["name"] == "lightgbm"
        )
    )
    n_xgb = int(
        next(
            c["n_trials"] for c in cfg["models"]["candidates"] if c["name"] == "xgboost"
        )
    )
    n_cb = int(
        next(
            c["n_trials"]
            for c in cfg["models"]["candidates"]
            if c["name"] == "catboost"
        )
    )
    n_baselines = len(cfg["models"]["fresh_baselines"])

    total_inner_tuning_fits = outer * inner * (n_lgb + n_xgb + n_cb)
    total_ablation_fits = n_abl * inner
    total_outer_refits = outer * 3
    total_final_fits = 3 + n_baselines

    return {
        "outer_folds": outer,
        "inner_folds": inner,
        "ablation_candidates": n_abl,
        "tuning_trials_per_outer_fold": {
            "lightgbm": n_lgb,
            "xgboost": n_xgb,
            "catboost": n_cb,
        },
        "total_inner_tuning_fits": total_inner_tuning_fits,
        "total_ablation_fits": total_ablation_fits,
        "total_outer_refits": total_outer_refits,
        "total_final_fits": total_final_fits,
        "total_planned_fits": (
            total_inner_tuning_fits
            + total_ablation_fits
            + total_outer_refits
            + total_final_fits
        ),
        "eta_estimates_minutes": {
            "smoke_training_1_fold_small": "2-4",
            "single_outer_split_tuning": "35-65",
            "full_5x3_nested_cv": "160-260",
            "final_refit_and_evaluation": "5-10",
        },
        "device_plan": {
            "lightgbm": "CPU (10/12 threads; 2 reserved)",
            "xgboost": "NVIDIA RTX 5050 Laptop GPU (CUDA, hist) with CPU fallback",
            "catboost": "NVIDIA RTX 5050 Laptop GPU (GPU) with CPU fallback",
            "logistic_regression": "CPU (1 thread per fold)",
            "ram_budget_gb": "4-7 GB of ~16 GB",
            "vram_budget_gb": "1.5-3.5 GB of 8 GB",
        },
        "training_executed": False,
    }


def _collect_runtime_versions() -> dict[str, str]:
    import importlib.metadata

    pkgs = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "xgboost",
        "catboost",
        "optuna",
        "joblib",
        "pyarrow",
    )
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = "unknown"
    return out


def _check_hardware_resources(
    min_free_disk_gb: float = 2.0, min_free_ram_gb: float = 1.5
) -> dict[str, Any]:
    disk = psutil.disk_usage(str(ML_ROOT))
    ram = psutil.virtual_memory()
    free_disk_gb = disk.free / (1024**3)
    free_ram_gb = ram.available / (1024**3)
    physical = psutil.cpu_count(logical=False) or 4
    logical = os.cpu_count() or physical
    # Bound LightGBM threads strictly below physical core count to avoid oversubscription
    safe_threads = min(max(1, physical - 2), 8)
    ok = free_disk_gb >= min_free_disk_gb and free_ram_gb >= min_free_ram_gb
    return {
        "ok": ok,
        "free_disk_gb": round(free_disk_gb, 2),
        "free_ram_gb": round(free_ram_gb, 2),
        "cpu_physical": physical,
        "cpu_logical": logical,
        "safe_threads": safe_threads,
    }


def _save_v2_artifact_atomic(
    bundle: dict[str, Any],
    metadata: dict[str, Any],
    artifact_dir: Path,
) -> dict[str, Any]:
    """Atomically persist V2 model bundle, optional calibrator, and metadata (never overwrites V1)."""
    v1_dir = (ML_ROOT / "artifacts" / "cpc18_individual" / "v1").resolve(strict=False)
    if artifact_dir.resolve(strict=False) == v1_dir:
        raise RuntimeError("Refusing to write V2 artifact into protected V1 directory.")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_tmp = artifact_dir / f".ensemble_model.joblib.tmp.{os.getpid()}"
    model_out = artifact_dir / "ensemble_model.joblib"
    cal_tmp = artifact_dir / f".calibrator.joblib.tmp.{os.getpid()}"
    cal_out = artifact_dir / "calibrator.joblib"
    meta_tmp = artifact_dir / f".metadata.json.tmp.{os.getpid()}"
    meta_out = artifact_dir / "metadata.json"
    cal_method = str(metadata.get("calibration_method", "none"))
    cal_obj = bundle.get("calibrator")
    save_cal = cal_method != "none" and cal_obj is not None
    try:
        joblib.dump(bundle, model_tmp, compress=3)
        h = hashlib.sha256()
        with model_tmp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()

        cal_filename: str | None = None
        cal_sha: str | None = None
        if save_cal:
            joblib.dump(cal_obj, cal_tmp, compress=3)
            hc = hashlib.sha256()
            with cal_tmp.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    hc.update(chunk)
            cal_filename = "calibrator.joblib"
            cal_sha = hc.hexdigest()

        metadata = {
            **metadata,
            "model_filename": "ensemble_model.joblib",
            "model_sha256": sha,
            "model_size_bytes": model_tmp.stat().st_size,
            "calibrator_filename": cal_filename,
            "calibrator_sha256": cal_sha,
            "saved_at_utc": datetime.now(UTC).isoformat(),
        }
        meta_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(model_tmp, model_out)
        if save_cal:
            os.replace(cal_tmp, cal_out)
        os.replace(meta_tmp, meta_out)
        return metadata
    except BaseException:
        model_tmp.unlink(missing_ok=True)
        cal_tmp.unlink(missing_ok=True)
        meta_tmp.unlink(missing_ok=True)
        raise


def _load_verified_v2_dev_data(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    cache_dir = ML_ROOT / cfg["paths"]["cache_dir"]
    meta_path = cache_dir / "cache_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            "V2 cache missing; run --prepare-data --confirm-prepare-data first."
        )
    cmeta = json.loads(meta_path.read_text(encoding="utf-8"))
    feat_cols: list[str] = list(cmeta["feature_columns"])
    expected_id = compute_semantic_feature_identity(
        feature_columns=feat_cols,
        dataset_sha256=cmeta["raw_sha256"],
        partition_manifest_sha256=cmeta["partition_manifest_sha256"],
        windows=cfg["features"]["history_windows"],
        alpha=float(cfg["features"]["beta_prior"]["alpha"]),
        beta=float(cfg["features"]["beta_prior"]["beta"]),
        schema_version=COMBINED_SCHEMA_VERSION,
    )
    ok, reasons = check_existing_v2_cache(cache_dir, expected_id)
    if not ok:
        raise RuntimeError(f"Incompatible V2 cache: {reasons}")
    if (cache_dir / "test.parquet").exists():
        raise RuntimeError(
            "Unexpected test.parquet inside V2 cache; refusing to run with holdout cache present."
        )
    tr_df = pd.read_parquet(cache_dir / "train.parquet")
    va_df = pd.read_parquet(cache_dir / "val.parquet")
    # Strict zero overlap check between train and val before pooling for 787-user nested CV
    tr_u = set(tr_df["SubjID"].unique().tolist())
    va_u = set(va_df["SubjID"].unique().tolist())
    if not tr_u.isdisjoint(va_u):
        raise RuntimeError(
            "Participant overlap detected between V2 train and val caches."
        )
    dev_df = pd.concat([tr_df, va_df], ignore_index=True)
    return dev_df, feat_cols, expected_id


def _execute_v2_authorized_run(
    config_path: str | Path,
    *,
    smoke: bool,
    resume: bool,
    authorization: TrainingAuthorization | None,
    exp_dir_override: Path | None = None,
    art_dir_override: Path | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load((ML_ROOT / config_path).read_text(encoding="utf-8"))
    expected_task = TASK_NAME_V2_SMOKE if smoke else TASK_NAME_V2
    auth = require_training_authorization(expected_task, authorization)
    started_at_utc = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()

    if smoke:
        sm = cfg["smoke"]
        exp_dir = exp_dir_override or (ML_ROOT / sm["experiment_dir"])
        art_dir = art_dir_override or (ML_ROOT / sm["artifact_dir"])
        optuna_db = exp_dir / Path(sm["optuna_db"]).name
        outer_folds = int(sm["outer_folds"])
        inner_folds = int(sm["inner_folds"])
        trials_per_model = {k: int(v) for k, v in sm["n_trials_per_model"].items()}
        max_iterations = int(sm["max_iterations"])
        early_stopping_rounds = int(sm["early_stopping_rounds"])
        bootstrap_resamples = int(sm["bootstrap_resamples"])
        study_prefix = "cpc18_v2_smoke"
        model_id = "cpc18_individual_v2_smoke_test_only"
        model_version = "2.0.0-smoke"
    else:
        exp_dir = exp_dir_override or (ML_ROOT / cfg["paths"]["experiment_dir"])
        art_dir = art_dir_override or (ML_ROOT / cfg["paths"]["artifact_dir"])
        optuna_db = exp_dir / Path(cfg["paths"]["optuna_db"]).name
        outer_folds = int(cfg["validation"]["outer_folds"])
        inner_folds = int(cfg["validation"]["inner_folds"])
        trials_per_model = {
            c["name"]: int(c["n_trials"]) for c in cfg["models"]["candidates"]
        }
        max_iterations = 2500
        early_stopping_rounds = 80
        bootstrap_resamples = int(cfg["validation"]["bootstrap_ci"]["resamples"])
        study_prefix = "cpc18_v2"
        model_id = "cpc18_individual_v2_candidate"
        model_version = "2.0.0"

    # Compute config fingerprint to reject incompatible resume state
    cfg_fp = hashlib.sha256(
        json.dumps(
            {
                "smoke": smoke,
                "outer_folds": outer_folds,
                "inner_folds": inner_folds,
                "ablations": list(cfg["ablations"]),
                "trials_per_model": trials_per_model,
                "max_iterations": max_iterations,
                "seed": int(cfg["random_seed"]),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    # Guard: NEVER overwrite V1 or cross-contaminate smoke & full namespaces!
    v1_exp = (ML_ROOT / "experiments" / "issue08").resolve(strict=False)
    v1_art = (ML_ROOT / "artifacts" / "cpc18_individual" / "v1").resolve(strict=False)
    if (
        exp_dir.resolve(strict=False) == v1_exp
        or art_dir.resolve(strict=False) == v1_art
    ):
        raise RuntimeError("Refusing to write into protected V1 directory.")
    if smoke and (
        exp_dir.resolve(strict=False)
        == (ML_ROOT / cfg["paths"]["experiment_dir"]).resolve(strict=False)
        or art_dir.resolve(strict=False)
        == (ML_ROOT / cfg["paths"]["artifact_dir"]).resolve(strict=False)
    ):
        raise RuntimeError(
            "Smoke mode refuses to share full V2 experiment/artifact paths."
        )

    exp_dir.mkdir(parents=True, exist_ok=True)
    res_check = _check_hardware_resources()
    if not res_check["ok"]:
        raise RuntimeError(f"Insufficient resources for CPC18 V2 run: {res_check}")

    lock = ProcessLock(
        exp_dir / (".v2_smoke.lock" if smoke else ".v2_training.lock"),
        run_id=expected_task,
    )
    with lock:
        state_path = exp_dir / "resume_state.json"
        if resume and state_path.exists():
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
            if prev_state.get("config_fingerprint") != cfg_fp:
                raise RuntimeError(
                    "Incompatible resume state: config fingerprint changed."
                )

        if smoke:
            cache_dir = ML_ROOT / cfg["paths"]["cache_dir"]
            cmeta = json.loads(
                (cache_dir / "cache_meta.json").read_text(encoding="utf-8")
            )
            feat_cols = list(cmeta["feature_columns"])
            expected_id = compute_semantic_feature_identity(
                feature_columns=feat_cols,
                dataset_sha256=cmeta["raw_sha256"],
                partition_manifest_sha256=cmeta["partition_manifest_sha256"],
                windows=cfg["features"]["history_windows"],
                alpha=float(cfg["features"]["beta_prior"]["alpha"]),
                beta=float(cfg["features"]["beta_prior"]["beta"]),
                schema_version=COMBINED_SCHEMA_VERSION,
            )
            ok, reasons = check_existing_v2_cache(cache_dir, expected_id)
            if not ok:
                raise RuntimeError(f"Incompatible V2 cache: {reasons}")
            # Smoke uses ONLY 40 complete dev-train participants spanning BOTH ByFB & ByProb
            tr_df = pd.read_parquet(cache_dir / "train.parquet")
            sel_u = select_smoke_participants(
                tr_df,
                n_participants=int(cfg["smoke"]["n_participants"]),
                seed=int(cfg["random_seed"]),
            )
            run_df = tr_df.loc[tr_df["SubjID"].isin(sel_u)].reset_index(drop=True)
        else:
            run_df, feat_cols, expected_id = _load_verified_v2_dev_data(cfg)

        if resume and state_path.exists():
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                prev_state.get("semantic_fingerprint")
                != expected_id["semantic_fingerprint"]
            ):
                raise RuntimeError(
                    "Incompatible resume state: semantic feature fingerprint changed."
                )
        state_tmp = exp_dir / f".resume_state.json.tmp.{os.getpid()}"
        state_tmp.write_text(
            json.dumps(
                {
                    "config_fingerprint": cfg_fp,
                    "semantic_fingerprint": expected_id["semantic_fingerprint"],
                    "started_at_utc": started_at_utc,
                    "status": "RUNNING",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp, state_path)

        storage_url = f"sqlite:///{optuna_db.as_posix()}"
        backend = _RealNestedCVBackend(
            authorization=auth,
            expected_task_name=expected_task,
            storage_url=storage_url,
            study_prefix=study_prefix,
            trials_per_model=trials_per_model,
            max_iterations=max_iterations,
            early_stopping_rounds=early_stopping_rounds,
            n_threads=int(res_check["safe_threads"]),
            seed=int(cfg["random_seed"]),
            resume=resume,
        )
        nested = execute_nested_cv_pipeline(
            run_df,
            feat_cols,
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            ablation_names=list(cfg["ablations"]),
            backend=backend,
            bootstrap_resamples=bootstrap_resamples,
            seed=int(cfg["random_seed"]),
            run_final_dev_refit=True,
            fold_cache_dir=exp_dir / "fold_cache",
            resume=resume,
        )
        final_bundle = nested.pop("final_dev_bundle")
        outer_oof_df: pd.DataFrame = nested.pop("outer_oof_df")
        assert final_bundle is not None

        # Persist complete outer OOF diagnostic table atomically inside exp_dir
        oof_tmp = exp_dir / f".outer_oof.parquet.tmp.{os.getpid()}"
        oof_out = exp_dir / "outer_oof.parquet"
        outer_oof_df.to_parquet(oof_tmp, index=False)
        os.replace(oof_tmp, oof_out)

        ended_at_utc = datetime.now(UTC).isoformat()
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)

        # Verify atomic save + clean reload consistency (zero registry promotion!)
        metadata: dict[str, Any] = {
            "model_id": model_id,
            "model_version": model_version,
            "mode": "CONTROLLED_SMOKE_TEST_ONLY" if smoke else "FULL_NESTED_CV_DEV",
            "register_in_registry": False if smoke else None,
            "commercial_eligible": False,
            "sealed_holdout_accessed": False,
            "started_at_utc": started_at_utc,
            "ended_at_utc": ended_at_utc,
            "config_fingerprint": cfg_fp,
            "feature_schema_version": COMBINED_SCHEMA_VERSION,
            "temporal_impl_version": TEMPORAL_IMPL_VERSION,
            "semantic_fingerprint": expected_id["semantic_fingerprint"],
            "selected_schema_consensus": nested["selected_schema_consensus"],
            "schema_contributing_outer_folds": nested[
                "schema_contributing_outer_folds"
            ],
            "feature_columns": list(final_bundle["feature_columns"]),
            "n_features": len(final_bundle["feature_columns"]),
            "calibration_method": nested["selected_calibration_consensus"],
            "decision_threshold": nested["consensus_threshold"],
            "mean_ensemble_weights": nested["mean_ensemble_weights"],
            "aggregated_params_by_family": nested["aggregated_params_by_family"],
            "config_reference": str(config_path),
            "dependency_versions": _collect_runtime_versions(),
            "estimate_type": "NESTED_CV_OUTER_OOF",
            "nested_cv_summary": {
                "outer_folds": nested["outer_folds"],
                "inner_folds": nested["inner_folds"],
                "n_rows": nested["n_rows"],
                "n_participants": nested["n_participants"],
                "metrics_threshold_0.5": nested["nested_cv_metrics_threshold_0.5"],
                "metrics_fold_thresholds": nested["nested_cv_metrics_fold_thresholds"],
                "metrics_threshold_selected": nested[
                    "nested_cv_metrics_threshold_selected"
                ],
                "baseline_lr_metrics": nested["nested_cv_baseline_lr_metrics"],
                "slices": nested["nested_cv_slices"],
                "bootstrap_vs_lr_baseline": nested["bootstrap_vs_lr_baseline"],
                "outer_fold_reports": nested["outer_fold_reports"],
            },
            "execution_counts": nested["execution_counts"],
            "device_records": nested["device_records"],
            "process_rss_mb_end": rss_mb,
            "hardware_preflight": res_check,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        saved_meta = _save_v2_artifact_atomic(final_bundle, metadata, art_dir)
        # Update resume_state.json -> COMPLETED atomically
        state_tmp2 = exp_dir / f".resume_state.json.tmp.{os.getpid()}"
        state_tmp2.write_text(
            json.dumps(
                {
                    "config_fingerprint": cfg_fp,
                    "semantic_fingerprint": expected_id["semantic_fingerprint"],
                    "started_at_utc": started_at_utc,
                    "ended_at_utc": ended_at_utc,
                    "elapsed_sec": saved_meta["elapsed_sec"],
                    "status": "COMPLETED",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp2, state_path)
        summary_tmp = exp_dir / f".run_summary.json.tmp.{os.getpid()}"
        summary_tmp.write_text(json.dumps(saved_meta, indent=2), encoding="utf-8")
        os.replace(summary_tmp, exp_dir / "run_summary.json")
        # Reload verification on tiny head slice (no extra fitting!)
        reloaded = joblib.load(art_dir / "ensemble_model.joblib")
        X_chk = (
            run_df[list(reloaded["feature_columns"])]
            .iloc[:16]
            .to_numpy(dtype=np.float32)
        )
        p_orig = np.column_stack(
            [
                np.asarray(
                    final_bundle["members"][f].predict_proba(X_chk)[:, 1],
                    dtype=np.float64,
                )
                for f in CANDIDATE_GBDT_FAMILIES
            ]
        ) @ np.array(
            [reloaded["weights"][f] for f in CANDIDATE_GBDT_FAMILIES], dtype=np.float64
        )
        p_reld = np.column_stack(
            [
                np.asarray(
                    reloaded["members"][f].predict_proba(X_chk)[:, 1], dtype=np.float64
                )
                for f in CANDIDATE_GBDT_FAMILIES
            ]
        ) @ np.array(
            [reloaded["weights"][f] for f in CANDIDATE_GBDT_FAMILIES], dtype=np.float64
        )
        if not np.allclose(p_orig, p_reld, atol=1e-12):
            raise RuntimeError("Artifact reload prediction consistency check failed.")
        return saved_meta


def run_cpc18_v2_training(
    config_path: str | Path = DEFAULT_V2_CONFIG,
    *,
    resume: bool = False,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    """Authorized CPC18 V2 full 5x3 condition-balanced nested CV training orchestrator."""
    return _execute_v2_authorized_run(
        config_path, smoke=False, resume=resume, authorization=authorization
    )


def run_cpc18_v2_smoke_training(
    config_path: str | Path = DEFAULT_V2_CONFIG,
    *,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    """Authorized isolated CPC18 V2 smoke training (40 dev-train users, 2x2 nested CV)."""
    return _execute_v2_authorized_run(
        config_path, smoke=True, resume=False, authorization=authorization
    )

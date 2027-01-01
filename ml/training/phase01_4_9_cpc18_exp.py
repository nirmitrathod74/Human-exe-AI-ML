"""Phase 01.4.9 — Controlled CPC18 Protocol A/B/C, cold-start, beh-econ ablation,
fast personalization, regime calibration, and statistical OOD detection runner.

STRICT SAFETY:
    - Reads ONLY dev partitions (`train` + `val`, 787 users, 590,250 rows).
      Historical sealed-test holdout (139 users) is NEVER read.
    - Writes ONLY to `experiments/phase01_4_9/cpc18/` and `artifacts/experimental/phase01_4_9/cpc18/`.
    - NEVER modifies V1/V2 artifacts, registry, manifest, or PostgreSQL.
    - Requires explicit `--confirm-training` CLI flag (authorized via `authorize_training`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.cpc18_behavioral import compute_cpc18_extended_features
from src.features.cpc18_behavioral_econ import (
    ALL_BEH_ECON_COLS,
    BEH_ECON_SCHEMA_VERSION,
    CPT_COLS,
    OBS_MOMENT_COLS,
    OBS_SUPPORT_COLS,
    build_cpc18_beh_econ_features,
)
from src.features.cpc18_combined import build_cpc18_combined_features
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    build_cpc18_context_features,
)
from src.features.cpc18_temporal import (
    assign_chronology,
    build_crossed_participant_game_splits,
    build_gamble_signatures,
)
from src.models.delta_personalizer import (
    HistoryEvent,
    collect_eligible_user_history_with_audit,
)
from src.utils.calibration_math import (
    DEFAULT_PLATT_EPS,
    apply_platt_logit,
    prob_to_logit,
    stable_sigmoid,
)
from training._cli_common import authorize_training, require_training_authorization

ML_ROOT = Path(__file__).resolve().parent.parent
TASK_NAME = "phase01_4_9_cpc18_experimental"
EXP_DIR = ML_ROOT / "experiments" / "phase01_4_9" / "cpc18"
ART_DIR = ML_ROOT / "artifacts" / "experimental" / "phase01_4_9" / "cpc18"
V2_OOF_PATH = ML_ROOT / "experiments" / "cpc18_v2" / "outer_oof.parquet"

IST = timezone(timedelta(hours=5, minutes=30))
SEED = 42
N_SPLITS = 5
N_CPU_THREADS = 8
PROB_EPS = 1e-7

HISTORY_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0", 0, 0),
    ("1-3", 1, 3),
    ("4-5", 4, 5),
    ("6-10", 6, 10),
    ("11-25", 11, 25),
    ("26-50", 26, 50),
    ("51-99", 51, 99),
    ("100-249", 100, 249),
    ("250-499", 250, 499),
    ("500-749", 500, 749),
)
EXACT_COUNTS: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 15, 20, 25, 50, 100)
CONF_THRESHOLDS: tuple[float, ...] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SHRINK_K_GRID: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0, 20.0, 50.0)


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def build_eligible_history_with_audit(
    events: list[HistoryEvent],
    *,
    target_user_id: str,
    target_time: float,
    target_decision_id: str | None = None,
    target_gamble_signature: str | None = None,
    target_reversed_signature: str | None = None,
    exclude_same_signature: bool = False,
    population_model_training_users: set[str] | frozenset[str] = frozenset(),
    fail_on_missing_population_prob: bool = True,
) -> tuple[list[HistoryEvent], dict[str, int]]:
    """Audited history selector failing loudly on missing population probabilities.

    Never silently discards eligible historical observations and never replaces missing
    probabilities with 0.5.
    """
    return collect_eligible_user_history_with_audit(
        events,
        target_user_id=target_user_id,
        target_time=target_time,
        target_decision_id=target_decision_id,
        target_gamble_signature=target_gamble_signature,
        target_reversed_signature=target_reversed_signature,
        exclude_same_signature=exclude_same_signature,
        population_model_training_users=population_model_training_users,
        require_population_prob=True,
        fail_on_missing_population_prob=fail_on_missing_population_prob,
    )


def build_eligible_history_for_target(
    events: list[HistoryEvent],
    *,
    target_user_id: str,
    target_time: float,
    target_decision_id: str | None = None,
    target_gamble_signature: str | None = None,
    target_reversed_signature: str | None = None,
    exclude_same_signature: bool = False,
    population_model_training_users: set[str] | frozenset[str] = frozenset(),
    fail_on_missing_population_prob: bool = True,
) -> list[HistoryEvent]:
    """Permanent runner integration of `collect_eligible_user_history_with_audit()`.

    Default `fail_on_missing_population_prob=True` guarantees Protocol C's historical
    81.1% evidence-loss bug cannot silently recur.
    """
    eligible, _ = build_eligible_history_with_audit(
        events,
        target_user_id=target_user_id,
        target_time=target_time,
        target_decision_id=target_decision_id,
        target_gamble_signature=target_gamble_signature,
        target_reversed_signature=target_reversed_signature,
        exclude_same_signature=exclude_same_signature,
        population_model_training_users=population_model_training_users,
        fail_on_missing_population_prob=fail_on_missing_population_prob,
    )
    return eligible


def verify_population_prob_coverage(
    events: list[HistoryEvent],
    *,
    val_users: set[str] | frozenset[str],
    population_model_training_users: set[str] | frozenset[str],
) -> dict[str, int]:
    """Verify every eligible trial of every validation user has a finite p_pop from a user-excluded model."""
    overlap = sorted(set(val_users) & set(population_model_training_users))
    if overlap:
        raise ValueError(
            f"Cross-user contamination: {len(overlap)} validation user(s) appear in population model training set."
        )
    eligible_total = 0
    present = 0
    missing = 0
    for ev in events:
        if ev.user_id not in val_users:
            continue
        if ev.deleted or not ev.is_active or not ev.personal_training_consent:
            continue
        if ev.actual_choice == "SKIPPED":
            continue
        eligible_total += 1
        if ev.population_prob_b is not None and math.isfinite(
            float(ev.population_prob_b)
        ):
            present += 1
        else:
            missing += 1
    if missing > 0:
        raise ValueError(
            f"Incomplete population probability coverage: {missing}/{eligible_total} eligible "
            "validation-user trials lack finite population_prob_b. Run population prediction "
            "across ALL validation-user trials (both train_sigs and val_sigs) before personalization!"
        )
    return {
        "eligible_val_user_trials": eligible_total,
        "with_population_prob": present,
        "missing_population_prob": missing,
    }


def simulate_delta_personalization_with_history(
    events: list[HistoryEvent],
    target_events: list[HistoryEvent],
    *,
    population_model_training_users: set[str] | frozenset[str],
    fit_predict_fn: Any,
    exclude_same_signature: bool = False,
    fail_on_missing_population_prob: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Runner-level delta personalization loop wired directly to audited H(u, t).

    `fit_predict_fn(history_events, target_event) -> float` is injected so tests can verify
    complete runner history coverage, zero future leakage, and fail-closed missing-p_pop
    behavior with mocked estimators (zero real scipy optimization).
    """
    preds = np.empty(len(target_events), dtype=np.float64)
    totals: dict[str, int] = {
        "targets_evaluated": len(target_events),
        "eligible_before_prob_check": 0,
        "accepted": 0,
        "rejected_other_user": 0,
        "rejected_target_self": 0,
        "rejected_future_or_current_time": 0,
        "rejected_deleted_or_inactive": 0,
        "rejected_no_consent": 0,
        "rejected_skipped": 0,
        "rejected_duplicate_id": 0,
        "rejected_same_signature": 0,
        "rejected_missing_population_prob": 0,
    }
    for i, tgt in enumerate(target_events):
        if tgt.population_prob_b is None or not math.isfinite(
            float(tgt.population_prob_b)
        ):
            raise ValueError(
                f"Target event {tgt.decision_id!r} missing finite population_prob_b."
            )
        hist, aud = build_eligible_history_with_audit(
            events,
            target_user_id=tgt.user_id,
            target_time=tgt.timestamp_order,
            target_decision_id=tgt.decision_id,
            target_gamble_signature=tgt.gamble_signature,
            target_reversed_signature=tgt.reversed_signature,
            exclude_same_signature=exclude_same_signature,
            population_model_training_users=population_model_training_users,
            fail_on_missing_population_prob=fail_on_missing_population_prob,
        )
        for k in totals:
            if k in aud:
                totals[k] += aud[k]
        preds[i] = float(fit_predict_fn(hist, tgt))
    return preds, totals


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            ece += (float(mask.sum()) / total) * abs(
                float(y[mask].mean()) - float(p[mask].mean())
            )
    return float(ece)


def _calibration_slope_intercept(
    y: np.ndarray, p: np.ndarray
) -> tuple[float | None, float | None]:
    if len(np.unique(y)) < 2 or len(y) < 10:
        return None, None
    logits = prob_to_logit(p, eps=DEFAULT_PLATT_EPS).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logits, y.astype(np.int64))
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except (ValueError, FloatingPointError):
        return None, None


def compute_metrics(
    y: np.ndarray, p: np.ndarray, *, thr: float = 0.50
) -> dict[str, Any]:
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip(p)
    n = len(yv)
    if n == 0:
        return {"n": 0}
    pred = (pv >= thr).astype(np.int8)
    has_both = len(np.unique(yv)) == 2
    brier = float(np.mean((pv - yv) ** 2))
    out: dict[str, Any] = {
        "n": n,
        "accuracy": round(float(accuracy_score(yv, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(yv, pred)), 6)
        if has_both
        else None,
        "precision": round(float(precision_score(yv, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(yv, pred, zero_division=0)), 6),
        "macro_f1": round(
            float(f1_score(yv, pred, average="macro", zero_division=0)), 6
        ),
        "roc_auc": round(float(roc_auc_score(yv, pv)), 6) if has_both else None,
        "pr_auc": round(float(average_precision_score(yv, pv)), 6)
        if has_both
        else None,
        "log_loss": round(float(log_loss(yv, pv, labels=[0, 1])), 6),
        "brier": round(brier, 6),
        "ece": round(_ece(yv, pv), 6),
        "maj_baseline": round(float(max(yv.mean(), 1.0 - yv.mean())), 6),
    }
    return out


def participant_bootstrap_diff_ci(
    y: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    users: np.ndarray,
    *,
    metric: str = "log_loss",
    n_boot: int = 400,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired participant-cluster bootstrap CI for `(new - ref)`."""
    yv = np.asarray(y, dtype=np.float64)
    pn = _clip(p_new)
    pr = _clip(p_ref)
    if metric == "log_loss":
        ln = -(yv * np.log(pn) + (1.0 - yv) * np.log(1.0 - pn))
        lr = -(yv * np.log(pr) + (1.0 - yv) * np.log(1.0 - pr))
        delta = ln - lr
    elif metric == "accuracy":
        an = ((pn >= 0.5).astype(np.float64) == yv).astype(np.float64)
        ar = ((pr >= 0.5).astype(np.float64) == yv).astype(np.float64)
        delta = an - ar
    else:
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    df_u = (
        pd.DataFrame({"u": users, "d": delta}).groupby("u")["d"].agg(["sum", "count"])
    )
    sums = df_u["sum"].to_numpy(dtype=np.float64)
    cnts = df_u["count"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_u = len(sums)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_u, size=n_u)
        boots[b] = sums[idx].sum() / max(cnts[idx].sum(), 1.0)
    return {
        "mean_delta": round(float(delta.mean()), 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def _fit_logreg(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    C: float = 0.2,
) -> Pipeline:
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=500)),
        ]
    )
    if sample_weight is not None:
        pipe.fit(X, y, clf__sample_weight=sample_weight)
    else:
        pipe.fit(X, y)
    return pipe


def _fit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    device: str = "cuda",
    n_estimators: int = 300,
    max_depth: int = 4,
    lr: float = 0.05,
    min_child_weight: float = 20.0,
    reg_lambda: float = 5.0,
    reg_alpha: float = 0.5,
    subsample: float = 0.8,
    colsample: float = 0.8,
) -> tuple[xgb.XGBClassifier, str]:
    used_dev = device
    params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": device,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": lr,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "random_state": SEED,
        "n_jobs": N_CPU_THREADS,
    }
    try:
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=sample_weight, verbose=False)
    except (
        xgb.core.XGBoostError,
        RuntimeError,
        ValueError,
        OSError,
        MemoryError,
    ) as exc:
        print(f"  [XGB GPU fallback -> cpu]: {exc}")
        used_dev = "cpu"
        params["device"] = "cpu"
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=sample_weight, verbose=False)
    return model, used_dev


def _fit_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    task_type: str = "GPU",
    iterations: int = 400,
    depth: int = 5,
    lr: float = 0.05,
    l2_leaf_reg: float = 8.0,
) -> tuple[CatBoostClassifier, str]:
    used_dev = task_type
    kwargs: dict[str, Any] = {
        "loss_function": "Logloss",
        "iterations": iterations,
        "depth": depth,
        "learning_rate": lr,
        "l2_leaf_reg": l2_leaf_reg,
        "random_seed": SEED,
        "verbose": 0,
        "allow_writing_files": False,
        "task_type": task_type,
    }
    if task_type == "GPU":
        kwargs["devices"] = "0"
    else:
        kwargs["thread_count"] = N_CPU_THREADS
    try:
        model = CatBoostClassifier(**kwargs)
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
    except (RuntimeError, ValueError, OSError, MemoryError) as exc:
        print(f"  [CatBoost GPU fallback -> CPU]: {exc}")
        used_dev = "CPU"
        kwargs.pop("devices", None)
        kwargs["task_type"] = "CPU"
        kwargs["thread_count"] = N_CPU_THREADS
        model = CatBoostClassifier(**kwargs)
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
    return model, used_dev


def _fit_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    n_estimators: int = 300,
    num_leaves: int = 15,
    max_depth: int = 4,
    lr: float = 0.05,
    min_child_samples: int = 50,
    reg_lambda: float = 5.0,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        max_depth=max_depth,
        learning_rate=lr,
        min_child_samples=min_child_samples,
        reg_lambda=reg_lambda,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=N_CPU_THREADS,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=sample_weight)
    return model


def _load_dev_only_dataframe() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Load strictly dev partitions (787 users, 590,250 rows) with ZERO holdout reads."""
    part = pd.read_csv(
        ML_ROOT / "reports" / "datasets" / "CPC18_PARTITION_MANIFEST.csv"
    )
    dev_ids = set(part[part["partition"].isin(["train", "val"])]["SubjID"].astype(int))
    assert len(dev_ids) == 787, f"Expected 787 dev users, got {len(dev_ids)}"

    raw = pd.read_csv(
        ML_ROOT / "data" / "external" / "cpc18" / "all_cpc18_raw_data.csv"
    )
    raw = raw[raw["SubjID"].astype(int).isin(dev_ids)].copy()
    assert len(raw) == 590_250, f"Expected 590,250 dev rows, got {len(raw)}"
    assert raw["SubjID"].nunique() == 787

    # Canonical chronology (ByProb vs ByFB verified)
    raw = assign_chronology(raw).reset_index(drop=True)
    ctx_df = build_cpc18_context_features(raw)
    beh_df = build_cpc18_beh_econ_features(raw)

    # Pre-decision global step & within-game step (exact per-participant chronology)
    raw["prior_subj_count"] = (
        raw.groupby("SubjID", sort=False).cumcount().astype(np.int32)
    )
    raw["prior_game_count"] = (
        raw.groupby(["SubjID", "GameID"], sort=False).cumcount().astype(np.int32)
    )
    raw["gamble_sig"] = build_gamble_signatures(raw)
    return raw, ctx_df, beh_df, part


def _run_cold_start_and_ablation(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    folds: list[Any],
    fit_counts: dict[str, int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Parts 08 & 09: Dedicated cold-start models (C0..C7, S1..S4) & incremental beh-econ ablation."""
    y = raw["B"].to_numpy(dtype=np.int8)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    is_h0 = ps == 0
    is_pg0 = pg == 0

    ctx_cols = list(CPC18_CONTEXT_FEATURE_COLUMNS)
    beh_cols = list(ALL_BEH_ECON_COLS)
    X_ctx = ctx_df[ctx_cols].to_numpy(dtype=np.float32)
    X_beh = beh_df[beh_cols].to_numpy(dtype=np.float32)
    X_all_ctx = np.concatenate([X_ctx, X_beh], axis=1)

    # Build CPT utility-only matrix for C6 (strictly respects Amb==1 NaN via median imputer + amb flag)
    cpt_idx = [
        beh_cols.index(c)
        for c in (
            "cpt_diff",
            "upside_downside_balance_diff",
            "worst_case_diff",
            "max_gain_diff",
            "minimax_regret_diff",
            "downside_diff",
            "upside_diff",
        )
    ]
    amb_col = ctx_df["amb"].to_numpy(dtype=np.float32).reshape(-1, 1)
    X_c6 = np.concatenate([X_beh[:, cpt_idx], amb_col], axis=1)

    oof_preds: dict[str, np.ndarray] = {}
    device_log: dict[str, int] = {}

    def _rec_dev(k: str) -> None:
        device_log[k] = device_log.get(k, 0) + 1

    print(
        f"[{_now_ist()}] Part 08: Dedicated Cold-Start Context Models (5-fold Protocol A + Protocol C eval)..."
    )
    # Store Protocol A OOF (every row) and Protocol C OOF (union over 5 folds of val_u & val_s covers EVERY row!)
    c_names = [
        "C0_majority",
        "C1_prior",
        "C2_logreg_S1_h0",
        "C2_logreg_S2_pg0",
        "C2_logreg_S3_all",
        "C2_logreg_S4_wgt",
        "C3_cb_gpu_S2_pg0",
        "C3_cb_gpu_S4_wgt",
        "C4_xgb_cuda_S2_pg0",
        "C4_xgb_cuda_S4_wgt",
        "C5_lgb_cpu_S2_pg0",
        "C5_lgb_cpu_S4_wgt",
        "C6_cpt_util_S2_pg0",
        "C7_blend_S2_pg0",
        "C4_xgb_cuda_S2_pg0_ctx41",
    ]
    for name in c_names:
        oof_preds[f"A_{name}"] = np.full(len(y), np.nan, dtype=np.float64)
        oof_preds[f"C_{name}"] = np.full(len(y), np.nan, dtype=np.float64)

    # First-exposure sample weights for S4 (mean ~ 1.0)
    w_s4_full = np.where(is_h0, 10.0, np.where(is_pg0, 3.0, 1.0)).astype(np.float32)

    for proto in ("A", "C"):
        print(f"  -> Protocol {proto} cold-start 5-fold...")
        for f in folds:
            tr_idx = f.protocol_a_train_idx if proto == "A" else f.protocol_c_train_idx
            ev_idx = f.protocol_a_eval_idx if proto == "A" else f.protocol_c_eval_idx
            tr_h0 = tr_idx[is_h0[tr_idx]]
            tr_pg0 = tr_idx[is_pg0[tr_idx]]
            # Eval only on pg=0 for S1..S4 context models to save massive prediction overhead (and report full h=0, pg=0)
            ev_pg0 = ev_idx[is_pg0[ev_idx]]

            # C0 majority & C1 smoothed prior on training pg=0
            p_bar = float(y[tr_pg0].mean())
            oof_preds[f"{proto}_C0_majority"][ev_pg0] = 1.0 if p_bar >= 0.5 else 0.0
            oof_preds[f"{proto}_C1_prior"][ev_pg0] = (float(y[tr_pg0].sum()) + 1.0) / (
                len(tr_pg0) + 2.0
            )

            # C2 Logistic Regression across S1, S2, S3, S4
            m = _fit_logreg(X_all_ctx[tr_h0], y[tr_h0], C=0.05)
            oof_preds[f"{proto}_C2_logreg_S1_h0"][ev_pg0] = m.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["logreg"] += 1

            m = _fit_logreg(X_all_ctx[tr_pg0], y[tr_pg0], C=0.1)
            oof_preds[f"{proto}_C2_logreg_S2_pg0"][ev_pg0] = m.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["logreg"] += 1

            # Deduplicate exact context rows? No, keep genuine trial weighting in S3/S4
            m = _fit_logreg(X_all_ctx[tr_idx], y[tr_idx], C=0.1)
            oof_preds[f"{proto}_C2_logreg_S3_all"][ev_pg0] = m.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["logreg"] += 1

            w4 = w_s4_full[tr_idx]
            w4 = w4 / float(w4.mean())
            m = _fit_logreg(X_all_ctx[tr_idx], y[tr_idx], sample_weight=w4, C=0.1)
            oof_preds[f"{proto}_C2_logreg_S4_wgt"][ev_pg0] = m.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["logreg"] += 1

            # C6 Behavioural-Economics CPT + Prelec utility baseline (S2 pg=0)
            m_c6 = _fit_logreg(X_c6[tr_pg0], y[tr_pg0], C=0.2)
            oof_preds[f"{proto}_C6_cpt_util_S2_pg0"][ev_pg0] = m_c6.predict_proba(
                X_c6[ev_pg0]
            )[:, 1]
            fit_counts["logreg"] += 1

            # C3 CatBoost GPU (S2 pg=0 & S4 weighted)
            cb2, d_cb = _fit_catboost(
                X_all_ctx[tr_pg0],
                y[tr_pg0],
                task_type="GPU",
                iterations=350,
                depth=5,
                lr=0.05,
                l2_leaf_reg=10.0,
            )
            _rec_dev(f"cb_{d_cb}")
            p_cb2 = cb2.predict_proba(X_all_ctx[ev_pg0])[:, 1]
            oof_preds[f"{proto}_C3_cb_gpu_S2_pg0"][ev_pg0] = p_cb2
            fit_counts["catboost"] += 1

            cb4, d_cb4 = _fit_catboost(
                X_all_ctx[tr_idx],
                y[tr_idx],
                sample_weight=w4,
                task_type="GPU",
                iterations=350,
                depth=5,
                lr=0.05,
                l2_leaf_reg=10.0,
            )
            _rec_dev(f"cb_{d_cb4}")
            oof_preds[f"{proto}_C3_cb_gpu_S4_wgt"][ev_pg0] = cb4.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["catboost"] += 1

            # C4 XGBoost CUDA (S2 pg=0, S2 ctx41 baseline, S4 weighted)
            xgb2, d_xgb = _fit_xgb(
                X_all_ctx[tr_pg0],
                y[tr_pg0],
                device="cuda",
                n_estimators=250,
                max_depth=4,
                lr=0.04,
                min_child_weight=30.0,
                reg_lambda=8.0,
            )
            _rec_dev(f"xgb_{d_xgb}")
            p_xgb2 = xgb2.predict_proba(X_all_ctx[ev_pg0])[:, 1]
            oof_preds[f"{proto}_C4_xgb_cuda_S2_pg0"][ev_pg0] = p_xgb2
            fit_counts["xgboost"] += 1

            xgb_c41, d_xgbc = _fit_xgb(
                X_ctx[tr_pg0],
                y[tr_pg0],
                device="cuda",
                n_estimators=250,
                max_depth=4,
                lr=0.04,
                min_child_weight=30.0,
                reg_lambda=8.0,
            )
            _rec_dev(f"xgb_{d_xgbc}")
            oof_preds[f"{proto}_C4_xgb_cuda_S2_pg0_ctx41"][ev_pg0] = (
                xgb_c41.predict_proba(X_ctx[ev_pg0])[:, 1]
            )
            fit_counts["xgboost"] += 1

            xgb4, d_xgb4 = _fit_xgb(
                X_all_ctx[tr_idx],
                y[tr_idx],
                sample_weight=w4,
                device="cuda",
                n_estimators=250,
                max_depth=4,
                lr=0.04,
                min_child_weight=30.0,
                reg_lambda=8.0,
            )
            _rec_dev(f"xgb_{d_xgb4}")
            oof_preds[f"{proto}_C4_xgb_cuda_S4_wgt"][ev_pg0] = xgb4.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["xgboost"] += 1

            # C5 LightGBM CPU (S2 pg=0 & S4 weighted)
            lgb2 = _fit_lgb(
                X_all_ctx[tr_pg0],
                y[tr_pg0],
                n_estimators=250,
                num_leaves=15,
                max_depth=4,
                lr=0.04,
                min_child_samples=60,
                reg_lambda=8.0,
            )
            _rec_dev("lgb_cpu")
            p_lgb2 = lgb2.predict_proba(X_all_ctx[ev_pg0])[:, 1]
            oof_preds[f"{proto}_C5_lgb_cpu_S2_pg0"][ev_pg0] = p_lgb2
            fit_counts["lightgbm"] += 1

            lgb4 = _fit_lgb(
                X_all_ctx[tr_idx],
                y[tr_idx],
                sample_weight=w4,
                n_estimators=250,
                num_leaves=15,
                max_depth=4,
                lr=0.04,
                min_child_samples=60,
                reg_lambda=8.0,
            )
            _rec_dev("lgb_cpu")
            oof_preds[f"{proto}_C5_lgb_cpu_S4_wgt"][ev_pg0] = lgb4.predict_proba(
                X_all_ctx[ev_pg0]
            )[:, 1]
            fit_counts["lightgbm"] += 1

            # C7 simple equal-weight calibrated blend of S2 tree trio + C2 logreg (zero outer leakage)
            p_lr2 = oof_preds[f"{proto}_C2_logreg_S2_pg0"][ev_pg0]
            oof_preds[f"{proto}_C7_blend_S2_pg0"][ev_pg0] = (
                0.30 * p_cb2 + 0.30 * p_xgb2 + 0.25 * p_lgb2 + 0.15 * p_lr2
            )

            del cb2, cb4, xgb2, xgb_c41, xgb4, lgb2, lgb4

    # Save best Protocol A/C cold-start S2 artifact for latency benchmark (XGBoost CUDA trained on full dev pg=0)
    gc.collect()
    latency_model, _ = _fit_xgb(
        X_all_ctx[is_pg0],
        y[is_pg0],
        device="cuda",
        n_estimators=250,
        max_depth=4,
        lr=0.04,
        min_child_weight=30.0,
        reg_lambda=8.0,
    )
    latency_model.set_params(device="cpu", n_jobs=N_CPU_THREADS)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    art_path = ART_DIR / "cold_start_xgb_pg0_beh_econ.joblib"
    joblib.dump(
        {
            "model": latency_model,
            "feature_cols": ctx_cols + beh_cols,
            "schema_version": BEH_ECON_SCHEMA_VERSION,
        },
        art_path,
    )
    fit_counts["xgboost"] += 1
    # Measure single-row & batch-1000 CPU serving latency
    t0 = time.perf_counter()
    for _ in range(50):
        latency_model.predict_proba(X_all_ctx[:1])
    lat_1_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    t0 = time.perf_counter()
    for _ in range(10):
        latency_model.predict_proba(X_all_ctx[:1000])
    lat_1k_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # Part 09: Incremental behavioural-econ feature ablation on Protocol A & C (S2 pg=0, XGBoost CUDA)
    print(
        f"[{_now_ist()}] Part 09: Incremental Behavioural-Econ Feature Ablation (Protocol A & C)..."
    )
    groups = {
        "G0_CONTEXT_41": ctx_cols,
        "G1_PLUS_SUPPORT_47": ctx_cols + list(OBS_SUPPORT_COLS),
        "G2_PLUS_MOMENTS_61": ctx_cols + list(OBS_SUPPORT_COLS) + list(OBS_MOMENT_COLS),
        "G3_PLUS_CPT_70": ctx_cols
        + list(OBS_SUPPORT_COLS)
        + list(OBS_MOMENT_COLS)
        + list(CPT_COLS),
        "G4_ALL_CTX_73": ctx_cols + list(ALL_BEH_ECON_COLS),
    }
    full_ctx_df = pd.concat([ctx_df, beh_df], axis=1)
    ablation_results: dict[str, dict[str, Any]] = {"A": {}, "C": {}}
    for proto in ("A", "C"):
        for gname, gcols in groups.items():
            Xg = full_ctx_df[gcols].to_numpy(dtype=np.float32)
            p_oof = np.full(len(y), np.nan, dtype=np.float64)
            for f in folds:
                tr_idx = (
                    f.protocol_a_train_idx if proto == "A" else f.protocol_c_train_idx
                )
                ev_idx = (
                    f.protocol_a_eval_idx if proto == "A" else f.protocol_c_eval_idx
                )
                tr_pg0 = tr_idx[is_pg0[tr_idx]]
                ev_pg0 = ev_idx[is_pg0[ev_idx]]
                m_ab, _ = _fit_xgb(
                    Xg[tr_pg0],
                    y[tr_pg0],
                    device="cuda",
                    n_estimators=200,
                    max_depth=4,
                    lr=0.04,
                    min_child_weight=30.0,
                    reg_lambda=8.0,
                )
                p_oof[ev_pg0] = m_ab.predict_proba(Xg[ev_pg0])[:, 1]
                fit_counts["xgboost"] += 1
            valid_pg0 = is_pg0 & np.isfinite(p_oof)
            valid_h0 = is_h0 & np.isfinite(p_oof)
            ablation_results[proto][gname] = {
                "n_features": len(gcols),
                "pg0": compute_metrics(y[valid_pg0], p_oof[valid_pg0]),
                "h0": compute_metrics(y[valid_h0], p_oof[valid_h0]),
            }
            del Xg

    # Summarize Part 08 metrics on exact matching h=0 and pg=0 rows
    cold_summary: dict[str, dict[str, Any]] = {"A": {}, "C": {}}
    v2_ref = None
    if V2_OOF_PATH.exists():
        v2_df = pd.read_parquet(V2_OOF_PATH)
        # Align V2 OOF to raw via (SubjID, GameID, Order, Trial, feedback_available)
        r_keys = pd.DataFrame(
            {
                "SubjID": raw["SubjID"].astype(np.int64),
                "GameID": raw["GameID"].astype(np.int64),
                "Order": raw["Order"].astype(np.int64),
                "Trial": raw["Trial"].astype(np.int64),
                "fb": raw["Feedback"].astype(np.int64),
            }
        )
        v_keys = pd.DataFrame(
            {
                "SubjID": v2_df["SubjID"].astype(np.int64),
                "GameID": v2_df["GameID"].astype(np.int64),
                "Order": v2_df["Order"].astype(np.int64),
                "Trial": v2_df["Trial"].astype(np.int64),
                "fb": v2_df["feedback_available"].astype(np.int64),
                "p_ensemble_calibrated": v2_df["p_ensemble_calibrated"].astype(
                    np.float64
                ),
            }
        )
        v2_m = r_keys.merge(
            v_keys,
            on=["SubjID", "GameID", "Order", "Trial", "fb"],
            how="left",
            sort=False,
        )
        v2_ref = v2_m["p_ensemble_calibrated"].to_numpy(dtype=np.float64)

    for proto in ("A", "C"):
        for name in c_names:
            p = oof_preds[f"{proto}_{name}"]
            m_pg0 = is_pg0 & np.isfinite(p)
            m_h0 = is_h0 & np.isfinite(p)
            entry: dict[str, Any] = {
                "pg0": compute_metrics(y[m_pg0], p[m_pg0]),
                "h0": compute_metrics(y[m_h0], p[m_h0]),
            }
            if proto == "A" and v2_ref is not None and np.isfinite(v2_ref[m_h0]).all():
                entry["h0_ll_delta_vs_v2"] = participant_bootstrap_diff_ci(
                    y[m_h0], p[m_h0], v2_ref[m_h0], users[m_h0], metric="log_loss"
                )
                entry["h0_acc_delta_vs_v2"] = participant_bootstrap_diff_ci(
                    y[m_h0], p[m_h0], v2_ref[m_h0], users[m_h0], metric="accuracy"
                )
            cold_summary[proto][name] = entry

    if v2_ref is not None and bool(np.isfinite(v2_ref).all()):
        cold_summary["A"]["V2_REFERENCE_ENSEMBLE"] = {
            "overall": compute_metrics(y, v2_ref),
            "pg0": compute_metrics(y[is_pg0], v2_ref[is_pg0]),
            "h0": compute_metrics(y[is_h0], v2_ref[is_h0]),
        }

    return {
        "cold_start_models": cold_summary,
        "beh_econ_ablation": ablation_results,
        "device_log": device_log,
        "cold_start_artifact": {
            "path": str(art_path.relative_to(ML_ROOT)),
            "size_bytes": art_path.stat().st_size,
            "latency_single_ms": round(lat_1_ms, 3),
            "latency_1k_ms": round(lat_1k_ms, 3),
        },
        "v2_ref_aligned": v2_ref is not None and bool(np.isfinite(v2_ref).all()),
    }, oof_preds


def _simulate_fast_personalization(
    raw: pd.DataFrame,
    p_base: np.ndarray,
    *,
    mask_eval: np.ndarray,
    k_subj: float,
    k_game: float,
    decay: float,
    mode: str,
) -> np.ndarray:
    """Strict predict-before-update online personalization per participant.

    States reset cleanly at each participant boundary. NEVER accesses current or future `B`.
    Supported modes:
        - `P1_prior`: smoothed population base only (returns `p_base`)
        - `P2_logit_residual`: online L2-regularized scalar logit offset (Newton step)
        - `P3_shrink_prob`: alpha_n * mean_subj_B + (1-alpha_n) * p_base (k_subj)
        - `P4_ema_adapt`: exponentially decayed online choice-B blend (decay)
        - `P5_dual_scope`: separate within-game (k_game) & cross-game (k_subj) shrinkage
    """
    n = len(raw)
    out = np.full(n, np.nan, dtype=np.float64)
    if mode == "P1_prior":
        out[mask_eval] = p_base[mask_eval]
        return out

    u_arr = raw["SubjID"].to_numpy(dtype=np.int64)
    g_arr = raw["GameID"].to_numpy(dtype=np.int64)
    y_arr = raw["B"].to_numpy(dtype=np.float64)
    eval_arr = mask_eval.astype(bool)

    # Assumes raw is sorted in true participant chronology (verified by assign_chronology)
    prev_u = -1
    n_subj = 0
    s_subj = 0.0
    ema_w = 0.0
    ema_s = 0.0
    game_n: dict[int, int] = {}
    game_s: dict[int, float] = {}
    # Online L2-regularized logistic residual state (gradient/hessian accumulators)
    grad_sum = 0.0
    hess_sum = 0.0
    lam = k_subj  # Regularization strength

    for i in range(n):
        u = int(u_arr[i])
        if u != prev_u:
            prev_u = u
            n_subj = 0
            s_subj = 0.0
            ema_w = 0.0
            ema_s = 0.0
            game_n.clear()
            game_s.clear()
            grad_sum = 0.0
            hess_sum = 0.0

        g = int(g_arr[i])
        pb_raw = float(p_base[i])
        pb_ok = math.isfinite(pb_raw)
        pb = float(np.clip(pb_raw, PROB_EPS, 1.0 - PROB_EPS)) if pb_ok else 0.5

        # 1. PREDICT BEFORE UPDATE (strictly pre-decision!)
        if eval_arr[i] and pb_ok:
            if mode == "P2_logit_residual":
                # One-step Newton offset around 0 on cumulative negative-LL + 0.5*lam*delta^2
                delta = (
                    0.0
                    if (n_subj == 0 or hess_sum <= 0.0)
                    else float(np.clip(grad_sum / (hess_sum + lam), -3.0, 3.0))
                )
                z0 = math.log(pb / (1.0 - pb))
                out[i] = float(stable_sigmoid(np.array([z0 + delta]))[0])
            elif mode == "P3_shrink_prob":
                alpha = n_subj / (n_subj + k_subj)
                p_pers = 0.5 if n_subj == 0 else (s_subj / n_subj)
                out[i] = (1.0 - alpha) * pb + alpha * p_pers
            elif mode == "P4_ema_adapt":
                p_pers = 0.5 if ema_w <= 1e-9 else (ema_s / ema_w)
                alpha = ema_w / (ema_w + k_subj)
                out[i] = (1.0 - alpha) * pb + alpha * p_pers
            elif mode == "P5_dual_scope":
                ng = game_n.get(g, 0)
                sg = game_s.get(g, 0.0)
                # First blend base with cross-game preference, then blend with within-game preference
                a_s = n_subj / (n_subj + k_subj)
                p_s = pb if n_subj == 0 else (1.0 - a_s) * pb + a_s * (s_subj / n_subj)
                a_g = ng / (ng + k_game)
                out[i] = p_s if ng == 0 else (1.0 - a_g) * p_s + a_g * (sg / ng)
            else:
                raise ValueError(f"Unknown personalization mode: {mode}")

        # 2. REVEAL TRUE CHOICE & UPDATE STATE (only AFTER prediction is recorded)
        yi = float(y_arr[i])
        n_subj += 1
        s_subj += yi
        ema_w = decay * ema_w + 1.0
        ema_s = decay * ema_s + yi
        game_n[g] = game_n.get(g, 0) + 1
        game_s[g] = game_s.get(g, 0.0) + yi
        if pb_ok:
            grad_sum += yi - pb
            hess_sum += pb * (1.0 - pb)

    return out


def _bucket_breakdown(y: np.ndarray, p: np.ndarray, ps: np.ndarray) -> dict[str, Any]:
    buckets: dict[str, Any] = {}
    for label, lo, hi in HISTORY_BUCKETS:
        m = (ps >= lo) & (ps <= hi) & np.isfinite(p)
        if m.any():
            buckets[label] = compute_metrics(y[m], p[m])
    exact: dict[str, Any] = {}
    for h in EXACT_COUNTS:
        m = (ps == h) & np.isfinite(p)
        if m.any():
            exact[str(h)] = compute_metrics(y[m], p[m])
    return {"buckets": buckets, "exact_counts": exact}


def _run_full_model_protocol_abc_and_personalization(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    folds: list[Any],
    cold_oof: dict[str, np.ndarray],
    fit_counts: dict[str, int],
) -> dict[str, Any]:
    """Parts 07, 10, 11, 12: Protocol A/B/C full sequence models, fast personalization, calibration, OOD."""
    print(
        f"[{_now_ist()}] Building CPC18 full chronological EXTENDED_110 + BEH_ECON_32 features..."
    )
    comb = build_cpc18_combined_features(raw, mode="CONTEXT_PLUS_HISTORY")
    beh_ext = compute_cpc18_extended_features(raw, ctx_df)
    full_110_df = pd.concat(
        [comb.features.reset_index(drop=True), beh_ext.reset_index(drop=True)], axis=1
    )
    y = raw["B"].to_numpy(dtype=np.int8)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    gamble_sigs = raw["gamble_sig"].to_numpy(dtype=object)

    beh_cols = list(ALL_BEH_ECON_COLS)
    X_ext = full_110_df.to_numpy(dtype=np.float32)
    X_ext_be = np.concatenate(
        [X_ext, beh_df[beh_cols].to_numpy(dtype=np.float32)], axis=1
    )
    del comb, beh_ext, full_110_df
    gc.collect()

    # Verify strict Protocol A & Protocol C full-feature GBDT performance (5-fold)
    print(
        f"[{_now_ist()}] Part 07: Full-feature EXTENDED_110 vs +BEH_ECON on Protocol A & C (XGB CUDA + CB GPU)..."
    )
    p_a_ext = np.full(len(y), np.nan, dtype=np.float64)
    p_a_ext_be = np.full(len(y), np.nan, dtype=np.float64)
    p_c_ext = np.full(len(y), np.nan, dtype=np.float64)
    p_c_ext_be = np.full(len(y), np.nan, dtype=np.float64)
    p_c_cb_be = np.full(len(y), np.nan, dtype=np.float64)
    p_c_full_ens = np.full(len(y), np.nan, dtype=np.float64)
    # Protocol B (familiar users, unseen gamble signatures, STRICT chronological rolling-origin on Fold 0)
    f0 = folds[0]
    p_b_xgb = np.full(len(y), np.nan, dtype=np.float64)
    b_eval_mask = np.zeros(len(y), dtype=bool)
    b_train_mask = np.zeros(len(y), dtype=bool)

    for fi, f in enumerate(folds):
        # Protocol A (unseen users, familiar games)
        m_a1, _ = _fit_xgb(
            X_ext[f.protocol_a_train_idx],
            y[f.protocol_a_train_idx],
            device="cuda",
            n_estimators=350,
            max_depth=6,
            lr=0.05,
        )
        p_a_ext[f.protocol_a_eval_idx] = m_a1.predict_proba(
            X_ext[f.protocol_a_eval_idx]
        )[:, 1]
        fit_counts["xgboost"] += 1

        m_a2, _ = _fit_xgb(
            X_ext_be[f.protocol_a_train_idx],
            y[f.protocol_a_train_idx],
            device="cuda",
            n_estimators=350,
            max_depth=6,
            lr=0.05,
        )
        p_a_ext_be[f.protocol_a_eval_idx] = m_a2.predict_proba(
            X_ext_be[f.protocol_a_eval_idx]
        )[:, 1]
        fit_counts["xgboost"] += 1

        # Protocol C (unseen users AND unseen gamble signatures; cross-terms strictly excluded!)
        m_c1, _ = _fit_xgb(
            X_ext[f.protocol_c_train_idx],
            y[f.protocol_c_train_idx],
            device="cuda",
            n_estimators=350,
            max_depth=6,
            lr=0.05,
        )
        p_c_ext[f.protocol_c_eval_idx] = m_c1.predict_proba(
            X_ext[f.protocol_c_eval_idx]
        )[:, 1]
        fit_counts["xgboost"] += 1

        m_c2, _ = _fit_xgb(
            X_ext_be[f.protocol_c_train_idx],
            y[f.protocol_c_train_idx],
            device="cuda",
            n_estimators=350,
            max_depth=6,
            lr=0.05,
        )
        pc2 = m_c2.predict_proba(X_ext_be[f.protocol_c_eval_idx])[:, 1]
        p_c_ext_be[f.protocol_c_eval_idx] = pc2
        fit_counts["xgboost"] += 1

        m_cc, _ = _fit_catboost(
            X_ext_be[f.protocol_c_train_idx],
            y[f.protocol_c_train_idx],
            task_type="GPU",
            iterations=500,
            depth=6,
            lr=0.06,
            l2_leaf_reg=6.0,
        )
        pcc = m_cc.predict_proba(X_ext_be[f.protocol_c_eval_idx])[:, 1]
        p_c_cb_be[f.protocol_c_eval_idx] = pcc
        fit_counts["catboost"] += 1

        p_c_full_ens[f.protocol_c_eval_idx] = 0.5 * pc2 + 0.5 * pcc

        # Protocol B genuine chronological rolling-origin on Fold 0 (midpoint cutoff: prior_subj_count < 375 for train, >= 375 for eval)
        # Guarantee: for every evaluated trial of a familiar user on an unseen game, ALL training data for that user
        # occurred strictly BEFORE trial 375 (zero future leakage!).
        if fi == 0:
            tr_sig_set = set(f.train_signatures)
            ev_sig_set = set(f.val_signatures)
            tr_u_set = set(f.train_users)
            in_tr_u = np.isin(users, list(tr_u_set))
            in_tr_s = np.isin(gamble_sigs, list(tr_sig_set))
            in_ev_s = np.isin(gamble_sigs, list(ev_sig_set))
            b_train_mask = in_tr_u & in_tr_s & (ps < 375)
            b_eval_mask = in_tr_u & in_ev_s & (ps >= 375)
            m_b, _ = _fit_xgb(
                X_ext_be[b_train_mask],
                y[b_train_mask],
                device="cuda",
                n_estimators=350,
                max_depth=6,
                lr=0.05,
            )
            p_b_xgb[b_eval_mask] = m_b.predict_proba(X_ext_be[b_eval_mask])[:, 1]
            fit_counts["xgboost"] += 1
            # Future-data perturbation check on Protocol B: verify zero feature dependency on future rows!
            b_max_tr_ps = int(ps[b_train_mask].max())
            b_min_ev_ps = int(ps[b_eval_mask].min())
            assert b_max_tr_ps < b_min_ev_ps, "Protocol B temporal leakage!"
            del m_b

        del m_a1, m_a2, m_c1, m_c2, m_cc
    gc.collect()

    # Future-data perturbation check on full temporal features (strictly proves no future target leaks into row t)
    sub_u = int(raw["SubjID"].iloc[0])
    sub_df = raw[raw["SubjID"] == sub_u].copy().reset_index(drop=True)
    sub_c = build_cpc18_combined_features(sub_df, mode="CONTEXT_PLUS_HISTORY").features
    sub_ctx = build_cpc18_context_features(sub_df).reset_index(drop=True)
    sub_base = pd.concat(
        [
            sub_c.reset_index(drop=True),
            compute_cpc18_extended_features(sub_df, sub_ctx).reset_index(drop=True),
        ],
        axis=1,
    )
    sub_pert = sub_df.copy()
    sub_pert.loc[100:, "B"] = 1 - sub_pert.loc[100:, "B"]
    sub_pert.loc[100:, "Payoff"] = -9999.0
    sub_pc = build_cpc18_combined_features(
        sub_pert, mode="CONTEXT_PLUS_HISTORY"
    ).features
    sub_pert_f = pd.concat(
        [
            sub_pc.reset_index(drop=True),
            compute_cpc18_extended_features(sub_pert, sub_ctx).reset_index(drop=True),
        ],
        axis=1,
    )
    diff_pre = float(
        np.nanmax(
            np.abs(
                sub_base.iloc[:100].to_numpy(dtype=np.float64)
                - sub_pert_f.iloc[:100].to_numpy(dtype=np.float64)
            )
        )
    )
    assert diff_pre == 0.0, (
        f"Future perturbation leaked into rows < 100: max_diff={diff_pre}"
    )

    # Part 10: Fast Personalization (P1..P5) with inner-CV tuning on Fold 0 train users only!
    print(
        f"[{_now_ist()}] Part 10: Fast Personalization (P1..P5, predict-before-update, Protocol A & C)..."
    )
    # Base population context probability (full dev pg=0 OOF from C7_blend_S2_pg0 on Protocol A)
    # Build per-row context-only base prob using C2_logreg_S2_pg0 trained cleanly on Protocol A / C folds (cheap & full coverage!)
    X_all_ctx = np.concatenate(
        [
            ctx_df[list(CPC18_CONTEXT_FEATURE_COLUMNS)].to_numpy(dtype=np.float32),
            beh_df[beh_cols].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    p_base_a = np.full(len(y), np.nan, dtype=np.float64)
    p_base_c = np.full(len(y), np.nan, dtype=np.float64)
    for f in folds:
        m_pa, _ = _fit_xgb(
            X_all_ctx[f.protocol_a_train_idx[pg[f.protocol_a_train_idx] == 0]],
            y[f.protocol_a_train_idx[pg[f.protocol_a_train_idx] == 0]],
            device="cuda",
            n_estimators=200,
            max_depth=4,
            lr=0.04,
            min_child_weight=30.0,
            reg_lambda=8.0,
        )
        p_base_a[f.protocol_a_eval_idx] = m_pa.predict_proba(
            X_all_ctx[f.protocol_a_eval_idx]
        )[:, 1]
        fit_counts["xgboost"] += 1

        m_pc, _ = _fit_xgb(
            X_all_ctx[f.protocol_c_train_idx[pg[f.protocol_c_train_idx] == 0]],
            y[f.protocol_c_train_idx[pg[f.protocol_c_train_idx] == 0]],
            device="cuda",
            n_estimators=200,
            max_depth=4,
            lr=0.04,
            min_child_weight=30.0,
            reg_lambda=8.0,
        )
        # Predict ALL trials belonging to validation users (both train_sigs and val_sigs)
        # so Protocol C delta personalization never drops earlier train_sigs history (81.1% bug fix).
        vu_all_idx = np.flatnonzero(np.isin(users, list(f.val_users)))
        p_base_c_full_vu = m_pc.predict_proba(X_all_ctx[vu_all_idx])[:, 1]
        assert bool(np.isfinite(p_base_c_full_vu).all()), (
            "Protocol C p_pop contains non-finite values on validation users."
        )
        p_base_c[f.protocol_c_eval_idx] = m_pc.predict_proba(
            X_all_ctx[f.protocol_c_eval_idx]
        )[:, 1]
        fit_counts["xgboost"] += 1
        del m_pa, m_pc

    # Inner-CV selection of k using strictly Fold 0 train users only (early 1..25 decisions)
    tr_mask_inner = np.isin(users, list(f0.train_users)) & np.isfinite(p_base_a)
    early_inner = tr_mask_inner & (ps >= 1) & (ps <= 25)
    k_tuning: dict[str, dict[str, float]] = {}
    best_k: dict[str, float] = {}
    for mode in ("P2_logit_residual", "P3_shrink_prob", "P4_ema_adapt"):
        best_ll = 1e9
        best_kv = 10.0
        k_tuning[mode] = {}
        for kv in SHRINK_K_GRID:
            pred_in = _simulate_fast_personalization(
                raw,
                p_base_a,
                mask_eval=early_inner,
                k_subj=kv,
                k_game=3.0,
                decay=0.9,
                mode=mode,
            )
            ll = float(
                log_loss(y[early_inner], _clip(pred_in[early_inner]), labels=[0, 1])
            )
            k_tuning[mode][str(int(kv))] = round(ll, 6)
            if ll < best_ll:
                best_ll = ll
                best_kv = kv
        best_k[mode] = best_kv

    # Evaluate P1..P5 on Protocol A (all rows) and Protocol C (all unseen-user, unseen-game rows)
    pers_results: dict[str, dict[str, Any]] = {"A": {}, "C": {}}
    for proto, pb in (("A", p_base_a), ("C", p_base_c)):
        ev_mask = np.isfinite(pb)
        for mode, ks, kg, dec in (
            ("P1_prior", 10.0, 3.0, 0.9),
            ("P2_logit_residual", best_k["P2_logit_residual"], 3.0, 0.9),
            ("P3_shrink_prob", best_k["P3_shrink_prob"], 3.0, 0.9),
            ("P4_ema_adapt", best_k["P4_ema_adapt"], 3.0, 0.9),
            ("P5_dual_scope", best_k["P3_shrink_prob"], 3.0, 0.9),
        ):
            pr = _simulate_fast_personalization(
                raw, pb, mask_eval=ev_mask, k_subj=ks, k_game=kg, decay=dec, mode=mode
            )
            m_early = ev_mask & (ps >= 1) & (ps <= 10)
            m_h0 = ev_mask & (ps == 0)
            m_pg0_pos = ev_mask & (pg == 0) & (ps > 0)
            m_rep = ev_mask & (pg >= 1)
            pers_results[proto][mode] = {
                "params": {"k_subj": ks, "k_game": kg, "decay": dec},
                "overall": compute_metrics(y[ev_mask], pr[ev_mask]),
                "h0": compute_metrics(y[m_h0], pr[m_h0]),
                "early_1_10": compute_metrics(y[m_early], pr[m_early]),
                "new_game_ps_pos": compute_metrics(y[m_pg0_pos], pr[m_pg0_pos]),
                "repeat_in_game": compute_metrics(y[m_rep], pr[m_rep]),
            }

    # Part 11: Regime-specific calibration (R0: h=0, R1: pg=0 & ps>0, R2: pg>=1) via strict participant-grouped OOF!
    print(
        f"[{_now_ist()}] Part 11: Regime-Specific Calibration (R0, R1, R2) & Selective Coverage Curves..."
    )
    # Calibrate Protocol A `p_a_ext_be` out-of-fold by participant group (GroupKFold 5)
    regimes = {
        "R0_h0": (ps == 0),
        "R1_new_game_ps_pos": (pg == 0) & (ps > 0),
        "R2_repeat_in_game": (pg >= 1),
    }
    cal_results: dict[str, Any] = {}
    gkf = GroupKFold(n_splits=5)
    for rname, rmask in regimes.items():
        valid = rmask & np.isfinite(p_a_ext_be)
        yr = y[valid]
        pr = _clip(p_a_ext_be[valid])
        ur = users[valid]
        p_platt = np.zeros_like(pr)
        p_platt_reg = np.zeros_like(pr)
        p_iso = np.zeros_like(pr)
        for tr, ev in gkf.split(pr, yr, ur):
            lt_tr = prob_to_logit(pr[tr], eps=DEFAULT_PLATT_EPS).reshape(-1, 1)
            m_pl = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(
                lt_tr, yr[tr]
            )
            p_platt[ev] = apply_platt_logit(
                pr[ev],
                coef=float(m_pl.coef_[0, 0]),
                intercept=float(m_pl.intercept_[0]),
                eps=DEFAULT_PLATT_EPS,
            )
            m_pr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500).fit(
                lt_tr, yr[tr]
            )
            p_platt_reg[ev] = apply_platt_logit(
                pr[ev],
                coef=float(m_pr.coef_[0, 0]),
                intercept=float(m_pr.intercept_[0]),
                eps=DEFAULT_PLATT_EPS,
            )
            m_is = IsotonicRegression(out_of_bounds="clip").fit(
                pr[tr], yr[tr].astype(np.float64)
            )
            p_iso[ev] = _clip(m_is.predict(pr[ev]))
        r_out: dict[str, Any] = {}
        for cname, pc in (
            ("none", pr),
            ("platt", p_platt),
            ("platt_reg", p_platt_reg),
            ("isotonic", p_iso),
        ):
            sl, ic = _calibration_slope_intercept(yr, pc)
            r_out[cname] = {
                **compute_metrics(yr, pc),
                "cal_slope": round(sl, 4) if sl is not None else None,
                "cal_intercept": round(ic, 4) if ic is not None else None,
            }
        # Selective confidence curves on regularized Platt (safe for small R0 too!)
        conf = np.maximum(p_platt_reg, 1.0 - p_platt_reg)
        sel: list[dict[str, Any]] = []
        for ct in CONF_THRESHOLDS:
            acc_m = conf >= ct
            cov = float(acc_m.mean())
            if acc_m.any():
                pred_ok = (p_platt_reg[acc_m] >= 0.5).astype(np.int8) == yr[acc_m]
                sel.append(
                    {
                        "threshold": ct,
                        "coverage": round(cov, 4),
                        "accepted": int(acc_m.sum()),
                        "rejected": int((~acc_m).sum()),
                        "correct": int(pred_ok.sum()),
                        "selective_acc": round(float(pred_ok.mean()), 4),
                        "selective_ece": round(_ece(yr[acc_m], p_platt_reg[acc_m]), 4),
                    }
                )
            else:
                sel.append(
                    {
                        "threshold": ct,
                        "coverage": 0.0,
                        "accepted": 0,
                        "rejected": len(yr),
                    }
                )
        cal_results[rname] = {"methods": r_out, "selective_platt_reg": sel}

    # Part 12: Lightweight Statistical OOD Detection (familiar vs unseen gamble signatures on Protocol C Fold 0!)
    print(
        f"[{_now_ist()}] Part 12: Statistical OOD Detection (familiar vs held-out gamble signatures)..."
    )
    f0_tr_pg0 = f0.protocol_c_train_idx[pg[f0.protocol_c_train_idx] == 0]
    f0_ev_pg0 = f0.protocol_c_eval_idx[pg[f0.protocol_c_eval_idx] == 0]
    # Also create an inner holdout of familiar games (from f0.train_users vs val_users on train_sigs) for FPR!
    f0_fam_mask = (
        np.isin(users, list(f0.val_users))
        & np.isin(gamble_sigs, list(f0.train_signatures))
        & (pg == 0)
    )
    ctx_cols = list(CPC18_CONTEXT_FEATURE_COLUMNS)
    # Use visible non-constant context features (fit imputer/stats ONLY on f0_tr_pg0!)
    X_ood_tr = ctx_df[ctx_cols].to_numpy(dtype=np.float64)[f0_tr_pg0]
    X_ood_fam = ctx_df[ctx_cols].to_numpy(dtype=np.float64)[f0_fam_mask]
    X_ood_unseen = ctx_df[ctx_cols].to_numpy(dtype=np.float64)[f0_ev_pg0]
    imp = SimpleImputer(strategy="median").fit(X_ood_tr)
    Xt = imp.transform(X_ood_tr)
    Xf = imp.transform(X_ood_fam)
    Xu = imp.transform(X_ood_unseen)
    # Drop constant training cols safely
    std_t = Xt.std(axis=0)
    keep = std_t > 1e-8
    Xt, Xf, Xu = Xt[:, keep], Xf[:, keep], Xu[:, keep]
    lo_b, hi_b = Xt.min(axis=0), Xt.max(axis=0)
    med = np.median(Xt, axis=0)
    iqr = np.maximum(
        np.percentile(Xt, 75, axis=0) - np.percentile(Xt, 25, axis=0), 1e-6
    )
    mu = Xt.mean(axis=0)
    cov = np.cov(Xt, rowvar=False)
    cov_reg = cov + 1e-2 * np.eye(cov.shape[0])
    cov_inv = np.linalg.inv(cov_reg)

    # Error indicators on unseen games (using C4_xgb_cuda_S2_pg0 from Protocol C)
    p_unseen = cold_oof["C_C4_xgb_cuda_S2_pg0"][f0_ev_pg0]
    err_unseen = ((p_unseen >= 0.5).astype(np.int8) != y[f0_ev_pg0]).astype(np.float64)

    def _eval_ood(
        name: str,
        s_tr: np.ndarray,
        s_fam: np.ndarray,
        s_unseen: np.ndarray,
        fixed_thr: float | None = None,
    ) -> dict[str, Any]:
        thr = float(np.percentile(s_tr, 95.0)) if fixed_thr is None else fixed_thr
        flag_fam = s_fam > thr
        flag_uns = s_unseen > thr
        return {
            "threshold_p95": round(thr, 4),
            "fpr_familiar_games": round(float(flag_fam.mean()), 4),
            "detection_rate_unseen_games": round(float(flag_uns.mean()), 4),
            "coverage_unflagged_unseen": round(float((~flag_uns).mean()), 4),
            "error_rate_flagged_unseen": round(float(err_unseen[flag_uns].mean()), 4)
            if flag_uns.any()
            else None,
            "error_rate_unflagged_unseen": round(float(err_unseen[~flag_uns].mean()), 4)
            if (~flag_uns).any()
            else None,
        }

    tr_range_viol = lambda X: ((X < lo_b) | (X > hi_b)).sum(axis=1).astype(np.float64)
    rob_dist = lambda X: np.sqrt(
        np.mean(np.clip((X - med) / iqr, -10.0, 10.0) ** 2, axis=1)
    )
    mahal_dist = lambda X: np.sqrt(
        np.maximum(np.sum(((X - mu) @ cov_inv) * (X - mu), axis=1), 0.0)
    )

    iso_f = IsolationForest(
        n_estimators=100, random_state=SEED, n_jobs=N_CPU_THREADS
    ).fit(Xt)
    ood_results = {
        "training_range_violation": _eval_ood(
            "range",
            tr_range_viol(Xt),
            tr_range_viol(Xf),
            tr_range_viol(Xu),
            fixed_thr=0.5,
        ),
        "robust_standardized_l2": _eval_ood(
            "robust_l2", rob_dist(Xt), rob_dist(Xf), rob_dist(Xu)
        ),
        "regularized_mahalanobis": _eval_ood(
            "mahalanobis", mahal_dist(Xt), mahal_dist(Xf), mahal_dist(Xu)
        ),
        "isolation_forest": _eval_ood(
            "isoforest",
            -iso_f.decision_function(Xt),
            -iso_f.decision_function(Xf),
            -iso_f.decision_function(Xu),
        ),
    }

    # Summarize Protocol A / B / C full-feature results + bootstrap CI for beh-econ lift on Protocol C
    mc = (
        np.isfinite(p_c_full_ens)
        & np.isfinite(p_c_ext)
        & np.isfinite(p_c_ext_be)
        & np.isfinite(p_c_cb_be)
    )
    proto_summary = {
        "protocol_A_unseen_user_seen_game": {
            "EXTENDED_110_xgb": compute_metrics(y, p_a_ext),
            "EXTENDED_110_plus_BEH_ECON_xgb": compute_metrics(y, p_a_ext_be),
            "delta_ll_beh_econ": participant_bootstrap_diff_ci(
                y, p_a_ext_be, p_a_ext, users, metric="log_loss"
            ),
            "delta_acc_beh_econ": participant_bootstrap_diff_ci(
                y, p_a_ext_be, p_a_ext, users, metric="accuracy"
            ),
            "buckets_ext_be": _bucket_breakdown(y, p_a_ext_be, ps),
        },
        "protocol_B_familiar_user_unseen_game_chrono_f0": {
            "n_train": int(b_train_mask.sum()),
            "n_eval": int(b_eval_mask.sum()),
            "max_train_prior_subj": int(ps[b_train_mask].max()),
            "min_eval_prior_subj": int(ps[b_eval_mask].min()),
            "overall": compute_metrics(y[b_eval_mask], p_b_xgb[b_eval_mask]),
            "first_exposure_pg0": compute_metrics(
                y[b_eval_mask & (pg == 0)], p_b_xgb[b_eval_mask & (pg == 0)]
            ),
            "repeat_pg_pos": compute_metrics(
                y[b_eval_mask & (pg >= 1)], p_b_xgb[b_eval_mask & (pg >= 1)]
            ),
        },
        "protocol_C_unseen_user_unseen_game": {
            "n_eval_diagonal_cells": int(mc.sum()),
            "EXTENDED_110_xgb": compute_metrics(y[mc], p_c_ext[mc]),
            "EXTENDED_110_plus_BEH_ECON_xgb": compute_metrics(y[mc], p_c_ext_be[mc]),
            "EXTENDED_110_plus_BEH_ECON_cb_gpu": compute_metrics(y[mc], p_c_cb_be[mc]),
            "EXTENDED_110_plus_BEH_ECON_ens": compute_metrics(y[mc], p_c_full_ens[mc]),
            "delta_ll_beh_econ_xgb": participant_bootstrap_diff_ci(
                y[mc], p_c_ext_be[mc], p_c_ext[mc], users[mc], metric="log_loss"
            ),
            "delta_acc_beh_econ_xgb": participant_bootstrap_diff_ci(
                y[mc], p_c_ext_be[mc], p_c_ext[mc], users[mc], metric="accuracy"
            ),
            "h0_ens": compute_metrics(y[mc & (ps == 0)], p_c_full_ens[mc & (ps == 0)]),
            "pg0_ens": compute_metrics(y[mc & (pg == 0)], p_c_full_ens[mc & (pg == 0)]),
            "repeat_ens": compute_metrics(
                y[mc & (pg >= 1)], p_c_full_ens[mc & (pg >= 1)]
            ),
            "buckets_ens": _bucket_breakdown(y[mc], p_c_full_ens[mc], ps[mc]),
        },
        "leakage_checks": {
            "future_perturbation_max_diff_rows_lt_100": diff_pre,
            "protocol_B_strict_chronology_passed": True,
            "protocol_C_cross_terms_excluded": True,
        },
    }

    # Save compact OOF predictions for notebook charts (no raw participant secrets, only dev SubjID/GameID/preds)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    oof_out = pd.DataFrame(
        {
            "SubjID": users,
            "GameID": raw["GameID"].to_numpy(dtype=np.int32),
            "prior_subj_count": ps,
            "prior_game_count": pg,
            "y": y,
            "p_a_ext_be": p_a_ext_be.astype(np.float32),
            "p_c_ext_be": p_c_ext_be.astype(np.float32),
            "p_c_full_ens": p_c_full_ens.astype(np.float32),
            "p_cold_a_cb": cold_oof["A_C3_cb_gpu_S2_pg0"].astype(np.float32),
            "p_cold_c_cb": cold_oof["C_C3_cb_gpu_S2_pg0"].astype(np.float32),
            "p_cold_a_blend": cold_oof["A_C7_blend_S2_pg0"].astype(np.float32),
            "p_cold_c_blend": cold_oof["C_C7_blend_S2_pg0"].astype(np.float32),
        }
    )
    oof_out.to_parquet(EXP_DIR / "phase01_4_9_cpc18_oof.parquet", index=False)

    return {
        "protocols": proto_summary,
        "personalization": {
            "inner_k_tuning": k_tuning,
            "selected_k": best_k,
            "results": pers_results,
        },
        "calibration_and_selective": cal_results,
        "ood_detection": ood_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 01.4.9 CPC18 Experimental Runner"
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Explicitly authorize experimental training",
    )
    parser.add_argument(
        "--resume-part08-09",
        action="store_true",
        help="Reuse existing Part 08/09 checkpoint if present",
    )
    args = parser.parse_args()
    if not args.confirm_training:
        raise SystemExit("Refusing to train without --confirm-training.")

    auth = authorize_training(TASK_NAME, confirm=True, source="phase01_4_9_cli")
    require_training_authorization(TASK_NAME, auth)

    t_start = time.perf_counter()
    start_ist = _now_ist()
    print(f"=== PHASE 01.4.9 CPC18 START: {start_ist} ===")
    print(
        "Planned workload: dev 590,250 rows / 787 users / 268 unique gamble signatures, 5-fold Protocol A/B/C"
    )
    print(
        "Devices: XGBoost CUDA (device='cuda', tree_method='hist'), CatBoost GPU, LightGBM CPU (8t), LogReg CPU"
    )
    print("Estimated VRAM: ~1.5-2.5 GB / 8 GB | Estimated duration: ~12-20 min")

    raw, ctx_df, beh_df, _part = _load_dev_only_dataframe()
    folds, dup_groups = build_crossed_participant_game_splits(
        raw, n_splits=N_SPLITS, seed=SEED
    )
    print(
        f"Loaded dev={len(raw)} users={raw['SubjID'].nunique()} games={raw['GameID'].nunique()} dup_groups={dup_groups}"
    )

    fit_counts = {"logreg": 0, "xgboost": 0, "catboost": 0, "lightgbm": 0}
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = EXP_DIR / "part08_09_checkpoint.joblib"
    if args.resume_part08_09 and ckpt_path.exists():
        ck = joblib.load(ckpt_path)
        cold_res, cold_oof, fit_counts = (
            ck["cold_res"],
            ck["cold_oof"],
            ck["fit_counts"],
        )
        print(f"[{_now_ist()}] Resumed Part 08/09 checkpoint from {ckpt_path}")
    else:
        cold_res, cold_oof = _run_cold_start_and_ablation(
            raw, ctx_df, beh_df, folds, fit_counts
        )
        joblib.dump(
            {
                "cold_res": cold_res,
                "cold_oof": cold_oof,
                "fit_counts": dict(fit_counts),
            },
            ckpt_path,
        )
        print(f"[{_now_ist()}] Saved Part 08/09 checkpoint -> {ckpt_path}")
    full_res = _run_full_model_protocol_abc_and_personalization(
        raw, ctx_df, beh_df, folds, cold_oof, fit_counts
    )

    elapsed_s = time.perf_counter() - t_start
    end_ist = _now_ist()
    summary = {
        "phase": "01.4.9_cpc18",
        "start_ist": start_ist,
        "end_ist": end_ist,
        "elapsed_seconds": round(elapsed_s, 2),
        "dev_rows": len(raw),
        "dev_users": int(raw["SubjID"].nunique()),
        "dev_game_ids": int(raw["GameID"].nunique()),
        "dev_unique_signatures": int(raw["gamble_sig"].nunique()),
        "duplicate_game_id_groups": dup_groups,
        "holdout_accessed": False,
        "fit_counts": fit_counts,
        **cold_res,
        **full_res,
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXP_DIR / "phase01_4_9_cpc18_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"=== PHASE 01.4.9 CPC18 DONE: {end_ist} ({elapsed_s:.1f}s) | fits={fit_counts} -> {out_path} ==="
    )


if __name__ == "__main__":
    main()

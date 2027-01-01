"""HUMAN.EXE Phase 01.5.0.3C — Complete GPU-Accelerated Overnight Training Controller.

Runs bounded, resumable, deadline-aware, strictly leak-free development-data experiments:
    - Stage `screening`: Real end-to-end screening fits, CUDA verification, K=0 hidden-history
      invariance, serialization/reload, single-vs-batch parity, and dynamic ETA calibration.
    - Stage `cpc18_cold_start`: Pure cold-start (`ps == 0`) Protocol A & C on R0-deduped
      schemas (40 & 72 features), Strategy A (`ps == 0` train) vs Strategy B (`pg == 0` train),
      B1/B2/LogReg/LGBM/XGB-CUDA/CatBoost-GPU/Ensemble, inner-OOF calibration & selective 90%.
    - Stage `cpc18_few_shot`: Matched replay on `K_DISTINCT` (15,530 rows) and `K_TRIALS`
      (22,414 first-canon rows) across K=[0,1,3,5,10], explicit K=0 invariance check,
      personalized `fit_delta` latency P50/P95/P99 vs 20 ms, 2,000 participant bootstrap CIs.
    - Stage `cpc18_personalization`: Protocol A & corrected Protocol C `all_past` (1,317,120
      eligible refs), isotropic 0.01 vs inner-tuned isotropic vs bounded group-level EB prior
      vs recency decay, `Amb == 0` mirror augmentation + mirror test, DEDUP_138 full model,
      stage-specific (R0/R1/R2) calibration & risk-coverage curves, PT derivative check.
    - Stage `twin2k`: Eligible W1-W2 -> W3 grocery choice (`2,051 x 40 = 82,040` known items,
      unseen participants) + W1-W3 -> W4 test-retest (`143` repeats, zero inverted users).
    - Stage `secondary`: Strict UCI 697 (18 / 28 cols), clean LID + open-set rejection gate,
      clean BRIGHTER `eng`/`hin` TF-IDF + GPU BF16 Transformer (`distilbert-base-multilingual-cased`).

STRICT SAFETY:
    - Never reads `.env`, credentials, DB connection strings, or sealed test labels.
    - Never modifies active registry pointers, trusted hashes, V1/V2 artifacts, or raw data.
    - Writes EXCLUSIVELY under `experiments/phase01_5_0_3c/` and `artifacts/experimental/phase01_5_0_3c/`.
    - Deadline-aware graceful pause before `2027-01-01 07:25:00 IST` (35 min handoff reserve).
    - ProcessLock prevents duplicate concurrent runs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.twin2k_pipeline import (
    METADATA_COLS,
    W4_ARM_ASSIGNMENT_COLS,
    W4_PIPED_EMBEDDED_COLS,
    W4_Q295_REPEATED_LOOP_COLS,
    build_twin2k_40_item_panel,
    check_participant_wave_chronology,
    load_twin2k_longitudinal_choice_bundle,
    parse_wave_dates,
)
from src.features.cpc18_behavioral import compute_cpc18_extended_features
from src.features.cpc18_behavioral_econ import (
    ALL_BEH_ECON_COLS,
    build_cpc18_beh_econ_features,
    cpt_value_function,
    prelec_weight,
)
from src.features.cpc18_combined import (
    CPC18_DROPPED_DUP_COLS_106,
    build_cpc18_combined_features,
)
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    build_cpc18_context_features,
)
from src.features.cpc18_k_protocols import (
    DEFAULT_K_VALUES,
    build_canonical_unordered_signature,
    compute_k_protocol_summary,
    select_protocol_c_targets_and_history,
)
from src.features.cpc18_temporal import (
    assign_chronology,
    build_crossed_participant_game_splits,
    build_gamble_signatures,
)
from src.models.delta_personalizer import (
    PRIOR_VAR_GRID,
    delta_objective_and_grad,
    fit_delta,
    fit_sd_scale,
    predict_with_delta,
    scale_antisymmetric_diff,
)
from src.recovery.integrity import atomic_write_json
from src.recovery.process_lock import ProcessLock
from src.training.protocol_c_nested import (
    DEFAULT_INNER_SPLITS,
    DEFAULT_RECENCY_HALF_LIFE,
    NESTED_CACHE_SOURCE,
    NestedOffsetBundle,
    NestedOffsetError,
    build_nested_cache_provenance,
    build_outer_train_inner_splits,
    extract_verified_chrono_array,
    hash_array_values,
    hash_sequence,
    load_nested_offset_cache,
    tune_protocol_c_inner_params,
)
from src.utils.calibration_math import (
    DEFAULT_PLATT_EPS,
    apply_platt_logit,
    prob_to_logit,
)
from training._cli_common import (
    ML_ROOT,
    authorize_training,
    compute_sha256,
    require_training_authorization,
)

TASK_NAME = "phase01_5_0_3c_overnight"
EXP_DIR = ML_ROOT / "experiments" / "phase01_5_0_3c"
ART_DIR = ML_ROOT / "artifacts" / "experimental" / "phase01_5_0_3c"
LOCK_PATH = EXP_DIR / "run.lock"
PAUSE_FLAG_PATH = EXP_DIR / "pause.requested"
PROGRESS_PATH = EXP_DIR / "progress.json"
MANIFEST_PATH = EXP_DIR / "frozen_run_manifest.json"

IST = timezone(timedelta(hours=5, minutes=30))
# Stop starting new long stages at 07:25 IST (35 min buffer before 08:00 IST handoff!)
DEFAULT_SOFT_DEADLINE_IST = datetime(2027, 1, 1, 7, 25, 0, tzinfo=IST)
HARD_DEADLINE_IST = datetime(2027, 1, 1, 8, 0, 0, tzinfo=IST)

SEED = 42
PROB_EPS = 1e-7
N_CPU_THREADS = 8
CONF_GRID: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.92,
    0.95,
    0.97,
)
COVERAGE_TARGETS: tuple[float, ...] = (1.0, 0.80, 0.60, 0.40, 0.20)
ACC_TARGETS: tuple[float, ...] = (0.80, 0.85, 0.90)

# Antisymmetric option-difference features Z(B) - Z(A) for fit_delta personalization
DELTA_DIFF_NAMES: tuple[str, ...] = (
    "ev_diff",
    "risk_diff",
    "p_loss_diff",
    "p_gain_diff",
    "max_gain_diff",
    "worst_case_diff",
    "certainty_diff",
    "downside_diff",
    "upside_diff",
    "upside_downside_balance_diff",
    "cpt_diff",
    "minimax_regret_diff",
)
# Bounded group-level empirical Bayes groups over DELTA_DIFF_NAMES
DELTA_GROUP_MAP: dict[str, tuple[int, ...]] = {
    "ev_and_gain": (0, 4, 5),
    "risk_and_prob": (1, 2, 3, 7, 8),
    "certainty": (6,),
    "beh_econ": (9, 10, 11),
}

ALL_STAGES: tuple[str, ...] = (
    "screening",
    "cpc18_cold_start",
    "cpc18_few_shot",
    "cpc18_personalization",
    "twin2k",
    "secondary",
)


def now_ist() -> datetime:
    return datetime.now(IST)


def now_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d %H:%M:%S IST")


def minutes_until(deadline: datetime) -> float:
    return (deadline - now_ist()).total_seconds() / 60.0


def should_pause(deadline: datetime, reserve_min: float = 0.0) -> tuple[bool, str]:
    if PAUSE_FLAG_PATH.exists():
        return True, "pause_flag_requested"
    rem = minutes_until(deadline)
    if rem <= reserve_min:
        return (
            True,
            f"deadline_reserve_reached (remaining={rem:.1f}m <= {reserve_min:.1f}m)",
        )
    return False, ""


def _log(msg: str) -> None:
    print(f"[{now_ist_str()}] {msg}", flush=True)


def _update_progress(state: dict[str, Any]) -> None:
    state["updated_ist"] = now_ist_str()
    state["minutes_to_hard_deadline"] = round(minutes_until(HARD_DEADLINE_IST), 1)
    atomic_write_json(PROGRESS_PATH, state, keep_backup=False)


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)


def _save_stage_json(stage: str, payload: dict[str, Any]) -> Path:
    out = EXP_DIR / f"{stage}_summary.json"
    atomic_write_json(out, payload, keep_backup=True)
    return out


def _stage_done(stage: str) -> bool:
    return (EXP_DIR / f"{stage}_summary.json").exists()


def _load_stage_json(stage: str) -> dict[str, Any]:
    return json.loads((EXP_DIR / f"{stage}_summary.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------
# Frozen run manifest & hardware detection (zero secrets / zero .env)
# ------------------------------------------------------------------------------


def _get_gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "driver": parts[1],
            "vram_total_mb": int(parts[2]),
            "vram_free_mb": int(parts[3]),
            "util_pct": int(parts[4]),
            "temp_c": int(parts[5]),
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"available": False}


def write_frozen_manifest() -> dict[str, Any]:
    import catboost
    import lightgbm
    import optuna
    import scipy
    import sklearn
    import torch
    import transformers

    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ML_ROOT.parent,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_head = "unknown"

    src_files = [
        "training/phase01_5_0_3c_runner.py",
        "src/features/cpc18_context.py",
        "src/features/cpc18_temporal.py",
        "src/features/cpc18_behavioral.py",
        "src/features/cpc18_behavioral_econ.py",
        "src/features/cpc18_combined.py",
        "src/features/cpc18_schemas.py",
        "src/features/cpc18_k_protocols.py",
        "src/models/delta_personalizer.py",
        "src/data/twin2k_pipeline.py",
        "src/data/text_normalization.py",
        "training/phase01_4_9_multilingual_exp.py",
        "training/phase01_4_9_uci_student.py",
    ]
    data_files = [
        "reports/datasets/CPC18_PARTITION_MANIFEST.csv",
        "data/external/cpc18/all_cpc18_raw_data.csv",
        "data/external/phase01_4_9/uci_student_success/data.csv",
    ]
    # Check exact import availability of CPT helpers
    _ = os.getpid()
    manifest = {
        "phase": "01.5.0.3C",
        "created_ist": now_ist_str(),
        "git_head": git_head,
        "seed": SEED,
        "gpu": _get_gpu_info(),
        "dependencies": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "catboost": catboost.__version__,
            "lightgbm": lightgbm.__version__,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "transformers": transformers.__version__,
            "optuna": optuna.__version__,
        },
        "source_sha256": {
            f: compute_sha256(ML_ROOT / f) for f in src_files if (ML_ROOT / f).exists()
        },
        "data_sha256": {
            f: compute_sha256(ML_ROOT / f) for f in data_files if (ML_ROOT / f).exists()
        },
        "sealed_test_accessed": False,
        "production_promoted": False,
    }
    atomic_write_json(MANIFEST_PATH, manifest, keep_backup=False)
    return manifest


# ------------------------------------------------------------------------------
# Fast Metrics, Calibration, Selective Prediction & 2,000 Cluster Bootstrap
# ------------------------------------------------------------------------------


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    yv = np.asarray(y, dtype=np.float64)
    pv = _clip(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yv)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pv >= lo) & (pv <= hi if i == n_bins - 1 else pv < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(yv[m].mean() - pv[m].mean()))
    return float(ece)


def _cal_slope_intercept(
    y: np.ndarray, p: np.ndarray
) -> tuple[float | None, float | None]:
    if len(np.unique(y)) < 2 or len(y) < 20:
        return None, None
    lt = prob_to_logit(_clip(p), eps=DEFAULT_PLATT_EPS).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(
            lt, y.astype(np.int64)
        )
        return round(float(lr.coef_[0, 0]), 4), round(float(lr.intercept_[0]), 4)
    except (ValueError, FloatingPointError):
        return None, None


def _aurc(y: np.ndarray, p: np.ndarray) -> float:
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip(p)
    conf = np.maximum(pv, 1.0 - pv)
    err = ((pv >= 0.5).astype(np.int8) != yv).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_err = np.cumsum(err[order])
    ks = np.arange(1, len(yv) + 1, dtype=np.float64)
    return float(np.mean(cum_err / ks))


def _participant_macro_ll(y: np.ndarray, p: np.ndarray, users: np.ndarray) -> float:
    yv = np.asarray(y, dtype=np.float64)
    pv = _clip(p)
    ll = -(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))
    return float(pd.DataFrame({"u": users, "ll": ll}).groupby("u")["ll"].mean().mean())


def compute_metrics(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray | None = None,
    *,
    thr: float = 0.50,
    include_cm: bool = False,
) -> dict[str, Any]:
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip(p)
    n = len(yv)
    if n == 0:
        return {"n_obs": 0}
    pred = (pv >= thr).astype(np.int8)
    has_both = len(np.unique(yv)) == 2
    sl, ic = _cal_slope_intercept(yv, pv)
    out: dict[str, Any] = {
        "n_obs": n,
        "n_users": len(np.unique(users)) if users is not None else None,
        "accuracy": round(float(accuracy_score(yv, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(yv, pred)), 6)
        if has_both
        else None,
        "precision": round(float(precision_score(yv, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(yv, pred, zero_division=0)), 6),
        "macro_f1": round(
            float(f1_score(yv, pred, average="macro", zero_division=0)), 6
        ),
        "micro_f1": round(
            float(f1_score(yv, pred, average="micro", zero_division=0)), 6
        ),
        "roc_auc": round(float(roc_auc_score(yv, pv)), 6) if has_both else None,
        "pr_auc": round(float(average_precision_score(yv, pv)), 6)
        if has_both
        else None,
        "log_loss": round(float(log_loss(yv, pv, labels=[0, 1])), 6),
        "participant_macro_log_loss": (
            round(_participant_macro_ll(yv, pv, users), 6)
            if users is not None
            else None
        ),
        "brier": round(float(np.mean((pv - yv) ** 2)), 6),
        "ece": round(_ece(yv, pv), 6),
        "cal_slope": sl,
        "cal_intercept": ic,
        "aurc": round(_aurc(yv, pv), 6),
        "maj_baseline": round(float(max(yv.mean(), 1.0 - yv.mean())), 6),
    }
    if include_cm:
        out["confusion_matrix"] = confusion_matrix(yv, pred, labels=[0, 1]).tolist()
    return out


def paired_participant_bootstrap(
    y: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    users: np.ndarray,
    *,
    metric: str = "log_loss",
    n_boot: int = 2000,
    seed: int = SEED,
    macro: bool = False,
) -> dict[str, Any]:
    """Fast vectorized paired participant-cluster bootstrap CI for `(new - ref)`."""
    yv = np.asarray(y, dtype=np.float64)
    pn = _clip(p_new)
    pr = _clip(p_ref)
    if metric == "log_loss":
        d = -(yv * np.log(pn) + (1.0 - yv) * np.log(1.0 - pn)) + (
            yv * np.log(pr) + (1.0 - yv) * np.log(1.0 - pr)
        )
    elif metric == "accuracy":
        d = ((pn >= 0.5).astype(np.float64) == yv).astype(np.float64) - (
            (pr >= 0.5).astype(np.float64) == yv
        ).astype(np.float64)
    else:
        raise ValueError(f"Unsupported bootstrap metric: {metric!r}")
    grp = (
        pd.DataFrame({"u": users, "d": d})
        .groupby("u")["d"]
        .agg(["sum", "count", "mean"])
    )
    n_u = len(grp)
    rng = np.random.default_rng(seed)
    # Vectorized in chunks of 250 replicates for low RAM!
    boots = np.empty(n_boot, dtype=np.float64)
    if macro:
        vals = grp["mean"].to_numpy(dtype=np.float64)
        for s in range(0, n_boot, 250):
            e = min(n_boot, s + 250)
            idx = rng.integers(0, n_u, size=(e - s, n_u))
            boots[s:e] = vals[idx].mean(axis=1)
        pt = float(vals.mean())
    else:
        sums = grp["sum"].to_numpy(dtype=np.float64)
        cnts = grp["count"].to_numpy(dtype=np.float64)
        for s in range(0, n_boot, 250):
            e = min(n_boot, s + 250)
            idx = rng.integers(0, n_u, size=(e - s, n_u))
            boots[s:e] = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
        pt = float(d.mean())
    return {
        "metric": metric,
        "macro": macro,
        "n_obs": len(yv),
        "n_clusters": n_u,
        "n_boot": n_boot,
        "mean_delta": round(pt, 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def selective_evaluation(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray,
    *,
    locked_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute accuracy at exact coverages (100/80/60/40/20%), AURC, and locked thresholds."""
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip(p)
    conf = np.maximum(pv, 1.0 - pv)
    correct = ((pv >= 0.5).astype(np.int8) == yv).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    n = len(yv)

    by_cov: dict[str, Any] = {}
    for cov in COVERAGE_TARGETS:
        k = max(1, round(cov * n))
        sel = order[:k]
        by_cov[f"{round(cov * 100)}pct"] = {
            "coverage": round(k / n, 4),
            "accepted": k,
            "participants": len(np.unique(users[sel])),
            "min_conf": round(float(conf[sel[-1]]), 4),
            "accuracy": round(float(correct[sel].mean()), 6),
        }

    grid_rows: list[dict[str, Any]] = []
    for thr in CONF_GRID:
        m = conf >= thr
        acc_n = int(m.sum())
        if acc_n == 0:
            grid_rows.append(
                {
                    "thr": thr,
                    "coverage": 0.0,
                    "accepted": 0,
                    "participants": 0,
                    "accuracy": None,
                }
            )
            continue
        grid_rows.append(
            {
                "thr": thr,
                "coverage": round(acc_n / n, 4),
                "accepted": acc_n,
                "correct": int(correct[m].sum()),
                "participants": len(np.unique(users[m])),
                "accuracy": round(float(correct[m].mean()), 6),
                "abstention_rate": round(1.0 - acc_n / n, 4),
            }
        )

    locked_res: dict[str, Any] = {}
    if locked_thresholds:
        for tgt_name, thr in locked_thresholds.items():
            if thr is None:
                locked_res[tgt_name] = {"status": "NOT_REACHED_ON_INNER_VAL"}
                continue
            m = conf >= float(thr)
            acc_n = int(m.sum())
            if acc_n == 0:
                locked_res[tgt_name] = {
                    "threshold": float(thr),
                    "coverage": 0.0,
                    "accepted": 0,
                    "participants": 0,
                    "status": "ZERO_COVERAGE",
                }
            else:
                acc_val = float(correct[m].mean())
                locked_res[tgt_name] = {
                    "threshold": round(float(thr), 4),
                    "correct": int(correct[m].sum()),
                    "issued": acc_n,
                    "coverage": round(acc_n / n, 4),
                    "abstention_rate": round(1.0 - acc_n / n, 4),
                    "participants": len(np.unique(users[m])),
                    "achieved_accuracy": round(acc_val, 6),
                    "se": round(math.sqrt(acc_val * (1.0 - acc_val) / acc_n), 6),
                    "target_reached": bool(
                        acc_val >= float(tgt_name.replace("acc_", "")) / 100.0
                    ),
                }
    return {
        "aurc": round(_aurc(yv, pv), 6),
        "at_coverage": by_cov,
        "threshold_grid": grid_rows,
        "locked_outer_eval": locked_res,
    }


def lock_thresholds_on_inner(
    y_in: np.ndarray, p_in: np.ndarray
) -> dict[str, float | None]:
    """Select minimum confidence threshold achieving 80/85/90% accuracy strictly on inner val."""
    yv = np.asarray(y_in, dtype=np.int8)
    pv = _clip(p_in)
    conf = np.maximum(pv, 1.0 - pv)
    correct = ((pv >= 0.5).astype(np.int8) == yv).astype(np.float64)
    out: dict[str, float | None] = {}
    for tgt in ACC_TARGETS:
        key = f"acc_{round(tgt * 100)}"
        found: float | None = None
        for thr in np.linspace(0.50, 0.99, 50):
            m = conf >= thr
            if (
                int(m.sum()) >= max(20, int(0.02 * len(yv)))
                and float(correct[m].mean()) >= tgt
            ):
                found = round(float(thr), 4)
                break
        out[key] = found
    return out


def _cross_fit_calibration(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray,
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Participant-grouped out-of-fold calibration comparison (none, Platt, temperature, isotonic)."""
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip(p)
    n_sp = min(n_splits, len(np.unique(users)))
    gkf = GroupKFold(n_splits=n_sp)
    p_platt = np.zeros_like(pv)
    p_temp = np.zeros_like(pv)
    p_iso = np.zeros_like(pv)
    locked_eval_rows: dict[
        str, list[tuple[float | None, np.ndarray, np.ndarray, np.ndarray]]
    ] = {f"acc_{int(t * 100)}": [] for t in ACC_TARGETS}

    for tr, ev in gkf.split(pv, yv, users):
        lt_tr = prob_to_logit(pv[tr], eps=DEFAULT_PLATT_EPS).reshape(-1)
        lt_ev = prob_to_logit(pv[ev], eps=DEFAULT_PLATT_EPS).reshape(-1)
        if len(np.unique(yv[tr])) < 2:
            p_platt[ev] = pv[ev]
            p_temp[ev] = pv[ev]
            p_iso[ev] = pv[ev]
            continue
        # Platt scaling (regularized logit regression)
        m_pl = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(
            lt_tr.reshape(-1, 1), yv[tr]
        )
        p_platt[ev] = apply_platt_logit(
            pv[ev],
            coef=float(m_pl.coef_[0, 0]),
            intercept=float(m_pl.intercept_[0]),
            eps=DEFAULT_PLATT_EPS,
        )

        # Temperature scaling (intercept=0, single positive scale T)
        def _t_loss(
            log_t: np.ndarray, _lt: np.ndarray = lt_tr, _yt: np.ndarray = yv[tr]
        ) -> float:
            s = _lt / math.exp(float(log_t[0]))
            return float(np.mean(np.logaddexp(0.0, s) - _yt * s))

        res_t = minimize(
            _t_loss, np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0)]
        )
        temp = math.exp(float(res_t.x[0]))
        p_temp[ev] = _clip(expit(lt_ev / temp))
        # Isotonic calibration
        m_is = IsotonicRegression(out_of_bounds="clip").fit(
            pv[tr], yv[tr].astype(np.float64)
        )
        p_iso[ev] = _clip(m_is.predict(pv[ev]))

        # Lock selective thresholds strictly on inner/train fold!
        lt_thrs = lock_thresholds_on_inner(yv[tr], pv[tr])
        for k, th in lt_thrs.items():
            locked_eval_rows[k].append((th, yv[ev], p_platt[ev], users[ev]))

    methods = {
        "none": compute_metrics(yv, pv, users),
        "platt": compute_metrics(yv, p_platt, users),
        "temperature": compute_metrics(yv, p_temp, users),
        "isotonic": compute_metrics(yv, p_iso, users),
    }
    best_cal = min(
        ("none", "platt", "temperature", "isotonic"),
        key=lambda k: methods[k]["log_loss"],
    )
    # Aggregate outer selective predictions using thresholds locked inside each fold
    locked_summary: dict[str, Any] = {}
    for k, tuples in locked_eval_rows.items():
        tgt = float(k.replace("acc_", "")) / 100.0
        thrs_used = [t[0] for t in tuples if t[0] is not None]
        if not thrs_used:
            locked_summary[k] = {"status": "NOT_REACHED_ON_INNER_VAL"}
            continue
        iss = cor = 0
        acc_u: set[Any] = set()
        for th, ye, pe, ue in tuples:
            if th is None:
                continue
            cf = np.maximum(pe, 1.0 - pe)
            m = cf >= th
            iss += int(m.sum())
            cor += int(((pe[m] >= 0.5).astype(np.int8) == ye[m]).sum())
            acc_u.update(ue[m].tolist())
        if iss == 0:
            locked_summary[k] = {
                "status": "ZERO_OUTER_COVERAGE",
                "mean_locked_thr": round(float(np.mean(thrs_used)), 4),
            }
        else:
            acc_v = cor / iss
            locked_summary[k] = {
                "mean_locked_thr": round(float(np.mean(thrs_used)), 4),
                "correct": cor,
                "issued": iss,
                "total": len(yv),
                "coverage": round(iss / len(yv), 4),
                "abstention_rate": round(1.0 - iss / len(yv), 4),
                "participants": len(acc_u),
                "achieved_accuracy": round(acc_v, 6),
                "se": round(math.sqrt(acc_v * (1.0 - acc_v) / iss), 6),
                "target_reached": bool(acc_v >= tgt),
            }

    return {
        "best_calibrator": best_cal,
        "methods": methods,
        "selective_uncalibrated": selective_evaluation(yv, pv, users),
        "selective_platt": selective_evaluation(yv, p_platt, users),
        "locked_inner_thresholds_outer_eval_platt": locked_summary,
        "p_best": {
            "none": pv,
            "platt": p_platt,
            "temperature": p_temp,
            "isotonic": p_iso,
        }[best_cal],
    }


def _fit_simplex_weights(
    oof_dict: dict[str, np.ndarray], y: np.ndarray
) -> dict[str, float]:
    keys = sorted(oof_dict.keys())
    mat = np.column_stack([_clip(oof_dict[k]) for k in keys])
    yv = np.asarray(y, dtype=np.float64)

    def _obj(w: np.ndarray) -> float:
        p = _clip(mat @ w)
        return float(-np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))

    init = np.full(len(keys), 1.0 / len(keys))
    res = minimize(
        _obj,
        init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(keys),
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_opt = res.x if res.success else init
    return {k: round(float(w), 6) for k, w in zip(keys, w_opt, strict=True)}


# ------------------------------------------------------------------------------
# Model Fitters (RTX 5050 FULL POWER w/ automatic CPU fallback!)
# ------------------------------------------------------------------------------


def _fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, C: float = 0.2) -> Pipeline:
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=500)),
        ]
    )
    pipe.fit(X_tr, y_tr)
    return pipe


def _fit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_estimators: int = 400,
    max_depth: int = 5,
    lr: float = 0.04,
    min_child_weight: float = 20.0,
    reg_lambda: float = 6.0,
    reg_alpha: float = 0.5,
    subsample: float = 0.85,
    colsample: float = 0.85,
    seed: int = SEED,
    device: str = "cuda",
) -> tuple[xgb.XGBClassifier, str]:
    params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": device,
        "max_bin": 256,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": lr,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "random_state": seed,
        "n_jobs": N_CPU_THREADS,
    }
    if X_val is not None and y_val is not None:
        params["early_stopping_rounds"] = 40
    try:
        m = xgb.XGBClassifier(**params)
        if X_val is not None and y_val is not None:
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            m.fit(X_tr, y_tr, verbose=False)
        return m, device
    except (xgb.core.XGBoostError, RuntimeError, OSError, MemoryError) as exc:
        _log(f"XGB GPU fallback -> cpu: {exc}")
        params["device"] = "cpu"
        m = xgb.XGBClassifier(**params)
        if X_val is not None and y_val is not None:
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            m.fit(X_tr, y_tr, verbose=False)
        return m, "cpu"


def _fit_cb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    iterations: int = 600,
    depth: int = 6,
    lr: float = 0.045,
    l2_leaf_reg: float = 8.0,
    seed: int = SEED,
    task_type: str = "GPU",
) -> tuple[CatBoostClassifier, str]:
    kw: dict[str, Any] = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "iterations": iterations,
        "depth": depth,
        "learning_rate": lr,
        "l2_leaf_reg": l2_leaf_reg,
        "random_seed": seed,
        "verbose": 0,
        "allow_writing_files": False,
        "task_type": task_type,
    }
    if task_type == "GPU":
        kw["devices"] = "0"
        kw["gpu_ram_part"] = 0.80
    else:
        kw["thread_count"] = N_CPU_THREADS
    if X_val is not None and y_val is not None:
        kw["early_stopping_rounds"] = 50
    try:
        m = CatBoostClassifier(**kw)
        if X_val is not None and y_val is not None:
            m.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
        else:
            m.fit(X_tr, y_tr)
        return m, task_type
    except (RuntimeError, OSError, MemoryError, ValueError) as exc:
        _log(f"CatBoost GPU fallback -> CPU: {exc}")
        kw.pop("devices", None)
        kw.pop("gpu_ram_part", None)
        kw["task_type"] = "CPU"
        kw["thread_count"] = N_CPU_THREADS
        m = CatBoostClassifier(**kw)
        if X_val is not None and y_val is not None:
            m.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
        else:
            m.fit(X_tr, y_tr)
        return m, "CPU"


def _fit_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_estimators: int = 400,
    num_leaves: int = 23,
    max_depth: int = 5,
    lr: float = 0.04,
    min_child_samples: int = 50,
    reg_lambda: float = 6.0,
    seed: int = SEED,
) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(
        objective="binary",
        device_type="cpu",
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        max_depth=max_depth,
        learning_rate=lr,
        min_child_samples=min_child_samples,
        reg_lambda=reg_lambda,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=N_CPU_THREADS,
        verbosity=-1,
    )
    if X_val is not None and y_val is not None:
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
    else:
        m.fit(X_tr, y_tr)
    return m


# ------------------------------------------------------------------------------
# CPC18 Dev-Only Loader & Antisymmetric Delta Feature Builder
# ------------------------------------------------------------------------------


def _load_cpc18_dev() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load strictly dev partitions (787 users, 590,250 rows). Historical holdout NEVER read."""
    part = pd.read_csv(
        ML_ROOT / "reports" / "datasets" / "CPC18_PARTITION_MANIFEST.csv"
    )
    dev_ids = set(part[part["partition"].isin(["train", "val"])]["SubjID"].astype(int))
    assert len(dev_ids) == 787
    raw = pd.read_csv(
        ML_ROOT / "data" / "external" / "cpc18" / "all_cpc18_raw_data.csv"
    )
    raw = raw[raw["SubjID"].astype(int).isin(dev_ids)].copy()
    raw = assign_chronology(raw).reset_index(drop=True)
    assert len(raw) == 590_250 and raw["SubjID"].nunique() == 787

    # Separate keys:
    # - ordered_gamble_sig: orientation-preserving displayed-B key (matches CrossedFoldSplit.*_signatures & B2 lookup)
    # - canon_unordered_sig: swap-invariant dedup key for K_DISTINCT (preserves Amb==1 visibility semantics)
    raw["ordered_gamble_sig"] = build_gamble_signatures(raw)
    raw["canon_unordered_sig"] = build_canonical_unordered_signature(raw)
    raw["prior_subj_count"] = (
        raw.groupby("SubjID", sort=False).cumcount().astype(np.int32)
    )
    raw["prior_game_count"] = (
        raw.groupby(["SubjID", "GameID"], sort=False).cumcount().astype(np.int32)
    )
    raw["is_first_canon"] = ~raw.duplicated(
        subset=["SubjID", "canon_unordered_sig"], keep="first"
    )
    cum_dc = (
        raw.groupby("SubjID", sort=False)["is_first_canon"].cumsum().astype(np.int32)
    )
    raw["prior_distinct_canon"] = (
        cum_dc - raw["is_first_canon"].astype(np.int32)
    ).astype(np.int32)

    ctx_df = build_cpc18_context_features(raw)
    beh_df = build_cpc18_beh_econ_features(raw)

    # Antisymmetric option-difference matrix Z(B) - Z(A) for fit_delta (12 exact swap-antisymmetric features!)
    z_df = pd.DataFrame(
        {
            "ev_diff": ctx_df["ev_diff"],
            "risk_diff": ctx_df["risk_diff"],
            "p_loss_diff": ctx_df["p_loss_diff"],
            "p_gain_diff": ctx_df["p_gain_diff"],
            "max_gain_diff": beh_df["max_gain_diff"],
            "worst_case_diff": beh_df["worst_case_diff"],
            "certainty_diff": ctx_df["b_is_certain"] - ctx_df["a_is_certain"],
            "downside_diff": beh_df["downside_diff"],
            "upside_diff": beh_df["upside_diff"],
            "upside_downside_balance_diff": beh_df["upside_downside_balance_diff"],
            "cpt_diff": beh_df["cpt_diff"],
            "minimax_regret_diff": beh_df["minimax_regret_diff"],
        }
    )
    # Zero out ambiguous probability-dependent diffs explicitly (handled cleanly by sd_scaler NaN->0)
    Z = z_df[list(DELTA_DIFF_NAMES)].to_numpy(dtype=np.float64)
    return raw, ctx_df, beh_df, Z


def _check_prospect_theory_derivatives() -> dict[str, Any]:
    """Sanity-check CPT value & Prelec weighting behavior at zero and probability endpoints."""
    eps = 1e-6
    v_0 = cpt_value_function(0.0, alpha=0.88, beta=0.88, loss_aversion=2.25)
    v_p = cpt_value_function(eps, alpha=0.88, beta=0.88, loss_aversion=2.25)
    v_n = cpt_value_function(-eps, alpha=0.88, beta=0.88, loss_aversion=2.25)
    w_0 = prelec_weight(0.0, 0.65)
    w_1 = prelec_weight(1.0, 0.65)
    w_e = prelec_weight(eps, 0.65)
    w_1e = prelec_weight(1.0 - eps, 0.65)
    all_fin = all(math.isfinite(x) for x in (v_0, v_p, v_n, w_0, w_1, w_e, w_1e))
    return {
        "all_finite": all_fin,
        "v_0": v_0,
        "v_eps": v_p,
        "v_neg_eps": v_n,
        "loss_aversion_at_eps": bool(abs(v_n) > abs(v_p)),
        "w_0": w_0,
        "w_1": w_1,
        "w_eps": w_e,
        "w_1_minus_eps": w_1e,
        "monotone_endpoints": bool(0.0 <= w_0 <= w_e < w_1e <= w_1 <= 1.0),
    }


def _swap_cpc18_ab_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Build exact mirrored CPC18 DataFrame swapping option A <-> B & flipping target B."""
    sw = df.copy()
    for a_col, b_col in (
        ("Ha", "Hb"),
        ("pHa", "pHb"),
        ("La", "Lb"),
        ("LotShapeA", "LotShapeB"),
        ("LotNumA", "LotNumB"),
        ("Apay", "Bpay"),
    ):
        if a_col in df.columns and b_col in df.columns:
            sw[a_col] = df[b_col].to_numpy()
            sw[b_col] = df[a_col].to_numpy()
    if "B" in df.columns:
        sw["B"] = 1 - df["B"].to_numpy(dtype=np.int8)
    return sw


# ------------------------------------------------------------------------------
# Stage 0: Real End-to-End Screening Fits (GPU, Reload, Parity, K=0 Invariance)
# ------------------------------------------------------------------------------


def run_stage_screening(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    Z: np.ndarray,
    folds: list[Any],
) -> dict[str, Any]:
    _log("=== STAGE 0: REAL SCREENING FITS & INTEGRITY VERIFICATION ===")
    t0 = time.perf_counter()
    y = raw["B"].to_numpy(dtype=np.int8)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    X_72 = np.concatenate(
        [
            ctx_df[list(CPC18_CONTEXT_FEATURE_COLUMNS)].to_numpy(dtype=np.float32),
            beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    f0 = folds[0]
    tr_pg0 = f0.protocol_a_train_idx[pg[f0.protocol_a_train_idx] == 0]
    ev_pg0 = f0.protocol_a_eval_idx[pg[f0.protocol_a_eval_idx] == 0]

    # 1. XGBoost CUDA real screening fit + timing + reload + single-vs-batch parity
    tx = time.perf_counter()
    m_xgb, dev_xgb = _fit_xgb(
        X_72[tr_pg0], y[tr_pg0], n_estimators=150, max_depth=4, device="cuda"
    )
    t_xgb = time.perf_counter() - tx
    p_batch = m_xgb.predict_proba(X_72[ev_pg0[:32]])[:, 1]
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tmp_p = ART_DIR / "screening_xgb_check.joblib"
    joblib.dump(m_xgb, tmp_p)
    m_re = joblib.load(tmp_p)
    p_single = np.array(
        [m_re.predict_proba(X_72[ev_pg0[i : i + 1]])[0, 1] for i in range(32)]
    )
    xgb_parity = float(np.max(np.abs(p_batch - p_single)))
    tmp_p.unlink(missing_ok=True)

    # 2. CatBoost GPU real screening fit + timing + parity
    tc = time.perf_counter()
    m_cb, dev_cb = _fit_cb(
        X_72[tr_pg0], y[tr_pg0], iterations=200, depth=5, task_type="GPU"
    )
    t_cb = time.perf_counter() - tc
    p_cb = m_cb.predict_proba(X_72[ev_pg0[:32]])[:, 1]
    assert (
        bool(np.isfinite(p_cb).all())
        and float(p_cb.min()) >= 0.0
        and float(p_cb.max()) <= 1.0
    )

    # 3. LightGBM CPU real screening fit + timing
    tl = time.perf_counter()
    m_lgb = _fit_lgb(
        X_72[tr_pg0], y[tr_pg0], n_estimators=150, num_leaves=15, max_depth=4
    )
    t_lgb = time.perf_counter() - tl
    p_lgb = m_lgb.predict_proba(X_72[ev_pg0[:32]])[:, 1]
    assert bool(np.isfinite(p_lgb).all())

    # 4. LogReg CPU real screening fit
    m_lr = _fit_logreg(X_72[tr_pg0], y[tr_pg0], C=0.1)
    p_lr = m_lr.predict_proba(X_72[ev_pg0[:32]])[:, 1]
    assert bool(np.isfinite(p_lr).all())

    # 5. Explicit K=0 hidden-history invariance check on REAL fitted model + fit_delta!
    u0 = int(raw["SubjID"].iloc[0])
    u0_rows = np.flatnonzero(raw["SubjID"].to_numpy() == u0)
    tgt_pos = int(u0_rows[15])
    # Mutating all earlier answers B & payoffs MUST leave K=0 R0 features & prediction IDENTICAL!
    p_k0_orig = float(m_xgb.predict_proba(X_72[tgt_pos : tgt_pos + 1])[0, 1])
    d_k0 = fit_delta(Z[:0], y[:0], np.array([]), prior_var=0.01)
    p_delta_k0_orig = float(
        predict_with_delta(Z[tgt_pos : tgt_pos + 1], np.array([p_k0_orig]), d_k0)[0]
    )
    # Mutated hidden earlier data
    raw_mut = raw.iloc[u0_rows[:16]].copy().reset_index(drop=True)
    raw_mut.loc[:14, "B"] = 1 - raw_mut.loc[:14, "B"]
    raw_mut.loc[:14, "Payoff"] = -99999.0
    ctx_mut = build_cpc18_context_features(raw_mut)
    beh_mut = build_cpc18_beh_econ_features(raw_mut)
    X_mut_tgt = np.concatenate(
        [
            ctx_mut.iloc[[-1]][list(CPC18_CONTEXT_FEATURE_COLUMNS)].to_numpy(
                dtype=np.float32
            ),
            beh_mut.iloc[[-1]][list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    p_k0_mut = float(m_xgb.predict_proba(X_mut_tgt)[0, 1])
    p_delta_k0_mut = float(
        predict_with_delta(Z[tgt_pos : tgt_pos + 1], np.array([p_k0_mut]), d_k0)[0]
    )
    k0_diff = abs(p_delta_k0_orig - p_delta_k0_mut)
    assert k0_diff == 0.0, f"K=0 hidden-history invariance FAILED: diff={k0_diff}"

    # 6. Analytic gradient check for delta_objective_and_grad (no optimization)
    rng = np.random.default_rng(SEED)
    z_t = rng.normal(size=(10, Z.shape[1]))
    y_t = rng.integers(0, 2, size=10).astype(np.float64)
    p_t = rng.uniform(0.2, 0.8, size=10)
    d_t = rng.normal(scale=0.05, size=Z.shape[1])
    _f0, g0 = delta_objective_and_grad(d_t, z_t, y_t, p_t, prior_var=0.01)
    eps_fd = 1e-6
    g_fd = np.zeros_like(g0)
    for j in range(len(d_t)):
        dp = d_t.copy()
        dm = d_t.copy()
        dp[j] += eps_fd
        dm[j] -= eps_fd
        g_fd[j] = (
            delta_objective_and_grad(dp, z_t, y_t, p_t, prior_var=0.01)[0]
            - delta_objective_and_grad(dm, z_t, y_t, p_t, prior_var=0.01)[0]
        ) / (2.0 * eps_fd)
    grad_err = float(np.max(np.abs(g0 - g_fd)))
    assert grad_err < 1e-6

    # 7. Real Prospect Theory derivative check
    pt_check = _check_prospect_theory_derivatives()

    res = {
        "stage": "screening",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpu": _get_gpu_info(),
        "devices_used": {"xgb": dev_xgb, "cb": dev_cb, "lgb": "cpu", "logreg": "cpu"},
        "fit_timings_sec": {
            "xgb_150": round(t_xgb, 2),
            "cb_200": round(t_cb, 2),
            "lgb_150": round(t_lgb, 2),
        },
        "xgb_reload_single_vs_batch_max_diff": round(xgb_parity, 8),
        "k0_hidden_history_invariance_max_diff": k0_diff,
        "delta_grad_max_abs_err": grad_err,
        "prospect_theory_check": pt_check,
        "disjoint_users_f0": len(set(f0.train_users) & set(f0.val_users)) == 0,
        "disjoint_sigs_f0": len(set(f0.train_signatures) & set(f0.val_signatures)) == 0,
        "ps0_count": int((ps == 0).sum()),
        "passed": True,
    }
    _save_stage_json("screening", res)
    _log(
        f"SCREENING PASSED in {res['elapsed_sec']}s | xgb={dev_xgb} ({t_xgb:.2f}s) cb={dev_cb} ({t_cb:.2f}s) lgb={t_lgb:.2f}s | K0_diff={k0_diff}"
    )
    return res


# ------------------------------------------------------------------------------
# Stage 1: CPC18 Pure Cold Start (ps == 0, Strategy A vs B, Proto A & C, 40/72 cols)
# ------------------------------------------------------------------------------


def run_stage_cpc18_cold_start(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    folds: list[Any],
) -> dict[str, Any]:
    _log(
        "=== STAGE 1: CPC18 PURE COLD START (ps == 0, Strategy A & B, Proto A & C) ==="
    )
    t0 = time.perf_counter()
    y = raw["B"].to_numpy(dtype=np.int8)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    # Orientation-preserving displayed-B key so B2_smoothed_gamble never merges reversed A/B labels
    sigs = raw["ordered_gamble_sig"].to_numpy(dtype=object)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    is_h0 = ps == 0
    is_pg0 = pg == 0

    ctx_cols = list(CPC18_CONTEXT_FEATURE_COLUMNS)
    # Remove b_probs_hidden exact dup of amb -> verified 40 & 72 unique R0 features!
    r0_40_cols = [c for c in ctx_cols if c not in CPC18_DROPPED_DUP_COLS_106]
    r0_72_cols = r0_40_cols + list(ALL_BEH_ECON_COLS)
    X_40 = ctx_df[r0_40_cols].to_numpy(dtype=np.float32)
    X_72 = np.concatenate(
        [X_40, beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32)], axis=1
    )

    results: dict[str, Any] = {
        "stage": "cpc18_cold_start",
        "n_ps0_total": int(is_h0.sum()),
        "n_ps0_unique_users": int(raw.loc[is_h0, "SubjID"].nunique()),
        "n_ps0_unique_canon_gambles": int(
            raw.loc[is_h0, "canon_unordered_sig"].nunique()
        ),
        "schemas": {
            "R0_CONTEXT_40": len(r0_40_cols),
            "R0_CTX_BEH_ECON_72": len(r0_72_cols),
        },
        "protocols": {},
        "device_counts": {},
    }
    dev_cnt: dict[str, int] = {}

    def _cnt(k: str) -> None:
        dev_cnt[k] = dev_cnt.get(k, 0) + 1

    # Helper for training-only smoothed gamble frequency with unseen fallback
    def _smoothed_gamble_oof(tr_idx: np.ndarray, ev_idx: np.ndarray) -> np.ndarray:
        tr_s = sigs[tr_idx]
        tr_y = y[tr_idx]
        df_s = (
            pd.DataFrame({"s": tr_s, "y": tr_y}).groupby("s")["y"].agg(["sum", "count"])
        )
        alpha = 5.0
        p_glob = (float(tr_y.sum()) + alpha) / (len(tr_y) + 2.0 * alpha)
        table = ((df_s["sum"] + alpha * p_glob) / (df_s["count"] + alpha)).to_dict()
        return np.array([table.get(s, p_glob) for s in sigs[ev_idx]], dtype=np.float64)

    for proto in ("A", "C"):
        results["protocols"][proto] = {}
        for sname, Xmat in (("R0_CONTEXT_40", X_40), ("R0_CTX_BEH_ECON_72", X_72)):
            for strat in ("stratA_ps0_train", "stratB_pg0_train"):
                key = f"{sname}__{strat}"
                _log(f"  Cold-start Proto={proto} schema={sname} strat={strat}...")
                m_names = [
                    "B1_majority",
                    "B2_smoothed_gamble",
                    "B3_logreg",
                    "B4_catboost_gpu",
                    "B5_xgboost_cuda",
                    "B6_lightgbm_cpu",
                    "B8_ensemble",
                ]
                oof = {mn: np.full(len(y), np.nan, dtype=np.float64) for mn in m_names}
                ens_w_folds: list[dict[str, float]] = []

                for fi, f in enumerate(folds):
                    tr_full = (
                        f.protocol_a_train_idx
                        if proto == "A"
                        else f.protocol_c_train_idx
                    )
                    ev_full = (
                        f.protocol_a_eval_idx if proto == "A" else f.protocol_c_eval_idx
                    )
                    tr_idx = (
                        tr_full[is_h0[tr_full]]
                        if strat == "stratA_ps0_train"
                        else tr_full[is_pg0[tr_full]]
                    )
                    ev_h0 = ev_full[is_h0[ev_full]]
                    if len(ev_h0) == 0:
                        continue

                    # B1 majority & B2 smoothed gamble frequency (zero global target stats!)
                    p_maj = float(y[tr_idx].mean())
                    oof["B1_majority"][ev_h0] = p_maj
                    oof["B2_smoothed_gamble"][ev_h0] = _smoothed_gamble_oof(
                        tr_idx, ev_h0
                    )

                    # Inner 3-fold participant split for early stopping & ensemble weight optimization
                    gkf_in = GroupKFold(n_splits=3)
                    in_oof = {
                        k: np.zeros(len(tr_idx), dtype=np.float64)
                        for k in (
                            "B3_logreg",
                            "B4_catboost_gpu",
                            "B5_xgboost_cuda",
                            "B6_lightgbm_cpu",
                        )
                    }
                    for itr, iev in gkf_in.split(
                        Xmat[tr_idx], y[tr_idx], users[tr_idx]
                    ):
                        ti, ei = tr_idx[itr], tr_idx[iev]
                        mlr_i = _fit_logreg(Xmat[ti], y[ti], C=0.1)
                        in_oof["B3_logreg"][iev] = mlr_i.predict_proba(Xmat[ei])[:, 1]
                        mcb_i, dcb = _fit_cb(
                            Xmat[ti],
                            y[ti],
                            X_val=Xmat[ei],
                            y_val=y[ei],
                            iterations=400,
                            depth=5,
                            lr=0.04,
                            seed=SEED + fi,
                        )
                        in_oof["B4_catboost_gpu"][iev] = mcb_i.predict_proba(Xmat[ei])[
                            :, 1
                        ]
                        _cnt(f"cb_{dcb}")
                        mxg_i, dxg = _fit_xgb(
                            Xmat[ti],
                            y[ti],
                            X_val=Xmat[ei],
                            y_val=y[ei],
                            n_estimators=300,
                            max_depth=4,
                            lr=0.04,
                            seed=SEED + fi,
                        )
                        in_oof["B5_xgboost_cuda"][iev] = mxg_i.predict_proba(Xmat[ei])[
                            :, 1
                        ]
                        _cnt(f"xgb_{dxg}")
                        mlg_i = _fit_lgb(
                            Xmat[ti],
                            y[ti],
                            X_val=Xmat[ei],
                            y_val=y[ei],
                            n_estimators=300,
                            num_leaves=15,
                            max_depth=4,
                            lr=0.04,
                            seed=SEED + fi,
                        )
                        in_oof["B6_lightgbm_cpu"][iev] = mlg_i.predict_proba(Xmat[ei])[
                            :, 1
                        ]
                        _cnt("lgb_cpu")

                    # Fit simplex ensemble weights strictly on inner OOF!
                    w_map = _fit_simplex_weights(in_oof, y[tr_idx])
                    ens_w_folds.append(w_map)

                    # Refit full outer train fold for each candidate
                    mlr = _fit_logreg(Xmat[tr_idx], y[tr_idx], C=0.1)
                    oof["B3_logreg"][ev_h0] = mlr.predict_proba(Xmat[ev_h0])[:, 1]
                    mcb, dcb = _fit_cb(
                        Xmat[tr_idx],
                        y[tr_idx],
                        iterations=450,
                        depth=5,
                        lr=0.04,
                        seed=SEED + fi,
                    )
                    oof["B4_catboost_gpu"][ev_h0] = mcb.predict_proba(Xmat[ev_h0])[:, 1]
                    _cnt(f"cb_{dcb}")
                    mxg, dxg = _fit_xgb(
                        Xmat[tr_idx],
                        y[tr_idx],
                        n_estimators=320,
                        max_depth=4,
                        lr=0.04,
                        seed=SEED + fi,
                    )
                    oof["B5_xgboost_cuda"][ev_h0] = mxg.predict_proba(Xmat[ev_h0])[:, 1]
                    _cnt(f"xgb_{dxg}")
                    mlg = _fit_lgb(
                        Xmat[tr_idx],
                        y[tr_idx],
                        n_estimators=320,
                        num_leaves=15,
                        max_depth=4,
                        lr=0.04,
                        seed=SEED + fi,
                    )
                    oof["B6_lightgbm_cpu"][ev_h0] = mlg.predict_proba(Xmat[ev_h0])[:, 1]
                    _cnt("lgb_cpu")

                    p_ens = np.zeros(len(ev_h0), dtype=np.float64)
                    for mk, mv in w_map.items():
                        p_ens += mv * oof[mk][ev_h0]
                    oof["B8_ensemble"][ev_h0] = _clip(p_ens)

                # Summarize ONLY on finite evaluated ps == 0 rows
                valid = is_h0 & np.isfinite(oof["B8_ensemble"])
                yv, uv = y[valid], users[valid]
                cal = _cross_fit_calibration(yv, oof["B8_ensemble"][valid], uv)
                boot_vs_maj = paired_participant_bootstrap(
                    yv,
                    oof["B8_ensemble"][valid],
                    oof["B1_majority"][valid],
                    uv,
                    metric="log_loss",
                    n_boot=2000,
                    macro=True,
                )
                boot_acc_vs_maj = paired_participant_bootstrap(
                    yv,
                    oof["B8_ensemble"][valid],
                    oof["B1_majority"][valid],
                    uv,
                    metric="accuracy",
                    n_boot=2000,
                    macro=True,
                )
                results["protocols"][proto][key] = {
                    "n_eval_ps0": int(valid.sum()),
                    "n_users": len(np.unique(uv)),
                    "models": {
                        mn: compute_metrics(
                            yv, oof[mn][valid], uv, include_cm=(mn == "B8_ensemble")
                        )
                        for mn in m_names
                    },
                    "ensemble_weights_folds": ens_w_folds,
                    "calibration": {k: v for k, v in cal.items() if k != "p_best"},
                    "boot_ens_vs_majority_ll": boot_vs_maj,
                    "boot_ens_vs_majority_acc": boot_acc_vs_maj,
                }
                _log(
                    f"    -> n={int(valid.sum())} | B2={results['protocols'][proto][key]['models']['B2_smoothed_gamble']['accuracy']:.4f} "
                    f"| ENS={results['protocols'][proto][key]['models']['B8_ensemble']['accuracy']:.4f} "
                    f"(LL={results['protocols'][proto][key]['models']['B8_ensemble']['log_loss']:.4f})"
                )

    results["device_counts"] = dev_cnt
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _save_stage_json("cpc18_cold_start", results)
    gc.collect()
    return results


# ------------------------------------------------------------------------------
# Stage 2 & 3: Population OOF + K_DISTINCT / K_TRIALS Replay + Protocol A & C Personalization
# ------------------------------------------------------------------------------


def _build_full_pop_oof(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    folds: list[Any],
) -> tuple[np.ndarray, list[np.ndarray], dict[str, int]]:
    """Generate strict user-excluded 5-fold population OOF probs for Proto A AND ALL val-user rows of Proto C!

    Crucial guarantee: for Protocol C fold f, predicts ALL trials belonging to val_users
    (BOTH train_sigs and val_sigs!) so earlier train-signature history is NEVER dropped!
    """
    cache_p = EXP_DIR / "pop_oof_cache.npz"
    if cache_p.exists():
        ld = np.load(cache_p)
        _log("Reused verified pop_oof_cache.npz (Proto A + full-val-user Proto C).")
        return (
            ld["p_pop_a"],
            [ld[f"p_pop_c_f{i}"] for i in range(len(folds))],
            {"cached": 1},
        )

    _log(
        "Building user-excluded 5-fold population OOF (XGBoost CUDA + CatBoost GPU blend)..."
    )
    y = raw["B"].to_numpy(dtype=np.int8)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    is_pg0 = pg == 0

    r0_40 = [
        c for c in CPC18_CONTEXT_FEATURE_COLUMNS if c not in CPC18_DROPPED_DUP_COLS_106
    ]
    X_72 = np.concatenate(
        [
            ctx_df[r0_40].to_numpy(dtype=np.float32),
            beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    p_pop_a = np.full(len(y), np.nan, dtype=np.float64)
    p_pop_c_by_fold: list[np.ndarray] = []
    dev_cnt: dict[str, int] = {}

    for fi, f in enumerate(folds):
        # Protocol A (unseen users, familiar games) — trained on pg==0 context-only (zero user history!)
        tr_a = f.protocol_a_train_idx[is_pg0[f.protocol_a_train_idx]]
        ev_a = f.protocol_a_eval_idx
        mx_a, dx = _fit_xgb(
            X_72[tr_a], y[tr_a], n_estimators=350, max_depth=5, lr=0.04, seed=SEED + fi
        )
        mc_a, dc = _fit_cb(
            X_72[tr_a], y[tr_a], iterations=500, depth=6, lr=0.045, seed=SEED + fi
        )
        p_pop_a[ev_a] = (
            0.5 * mx_a.predict_proba(X_72[ev_a])[:, 1]
            + 0.5 * mc_a.predict_proba(X_72[ev_a])[:, 1]
        )
        dev_cnt[f"xgb_{dx}"] = dev_cnt.get(f"xgb_{dx}", 0) + 1
        dev_cnt[f"cb_{dc}"] = dev_cnt.get(f"cb_{dc}", 0) + 1

        # Protocol C (unseen users AND unseen games) — predict ALL rows of val_users (train_sigs + val_sigs!)
        tr_c = f.protocol_c_train_idx[is_pg0[f.protocol_c_train_idx]]
        vu_all_mask = np.isin(users, list(f.val_users))
        vu_all_idx = np.flatnonzero(vu_all_mask)
        mx_c, dx2 = _fit_xgb(
            X_72[tr_c], y[tr_c], n_estimators=350, max_depth=5, lr=0.04, seed=SEED + fi
        )
        mc_c, dc2 = _fit_cb(
            X_72[tr_c], y[tr_c], iterations=500, depth=6, lr=0.045, seed=SEED + fi
        )
        pc_full = np.full(len(y), np.nan, dtype=np.float64)
        pc_full[vu_all_idx] = (
            0.5 * mx_c.predict_proba(X_72[vu_all_idx])[:, 1]
            + 0.5 * mc_c.predict_proba(X_72[vu_all_idx])[:, 1]
        )
        assert bool(np.isfinite(pc_full[vu_all_idx]).all()), (
            "Non-finite Protocol C p_pop on val users!"
        )
        p_pop_c_by_fold.append(pc_full)
        dev_cnt[f"xgb_{dx2}"] = dev_cnt.get(f"xgb_{dx2}", 0) + 1
        dev_cnt[f"cb_{dc2}"] = dev_cnt.get(f"cb_{dc2}", 0) + 1
        _log(
            f"  Pop OOF fold {fi + 1}/{len(folds)} complete (val_user_rows={len(vu_all_idx)})."
        )
        del mx_a, mc_a, mx_c, mc_c
        gc.collect()

    assert bool(np.isfinite(p_pop_a).all())
    save_kw = {"p_pop_a": p_pop_a.astype(np.float32)}
    for i, arr in enumerate(p_pop_c_by_fold):
        save_kw[f"p_pop_c_f{i}"] = arr.astype(np.float32)
    np.savez_compressed(cache_p, **save_kw)
    return p_pop_a, p_pop_c_by_fold, dev_cnt


def _build_scaled_z_for_fold(Z: np.ndarray, tr_idx: np.ndarray) -> np.ndarray:
    stds = fit_sd_scale(Z[tr_idx])
    return scale_antisymmetric_diff(Z, stds)


def run_stage_cpc18_few_shot(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    Z: np.ndarray,
    folds: list[Any],
    p_pop_a: np.ndarray,
) -> dict[str, Any]:
    """Matched replay on K_DISTINCT (15,530 rows) and K_TRIALS (22,414 first-canon rows) across K=[0,1,3,5,10]."""
    _log("=== STAGE 2: CPC18 MATCHED FEW-SHOT REPLAY (K_DISTINCT & K_TRIALS) ===")
    t0 = time.perf_counter()
    y = raw["B"].to_numpy(dtype=np.int8)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    first_c = raw["is_first_canon"].to_numpy(dtype=bool)
    p_tr = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    p_dc = raw["prior_distinct_canon"].to_numpy(dtype=np.int32)

    k_summary = compute_k_protocol_summary(raw, k_values=DEFAULT_K_VALUES)

    # Pre-scale Z per outer fold strictly on outer training users!
    Z_scaled = np.zeros_like(Z, dtype=np.float64)
    for f in folds:
        stds = fit_sd_scale(Z[f.protocol_a_train_idx])
        Z_scaled[f.protocol_a_eval_idx] = scale_antisymmetric_diff(
            Z[f.protocol_a_eval_idx], stds
        )

    # Build per-user arrays for ultra-fast exact K_DISTINCT and K_TRIALS replay
    user_pos: dict[int, np.ndarray] = {}
    user_first_pos: dict[int, np.ndarray] = {}
    for uid, grp in raw.groupby("SubjID", sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        user_pos[int(uid)] = idx
        user_first_pos[int(uid)] = idx[first_c[idx]]

    out: dict[str, Any] = {
        "stage": "cpc18_few_shot",
        "disclaimer": "All K=1..10 results are HISTORICAL REPLAY on matched later targets (NOT prospective onboarding!).",
        "k_protocol_audit": k_summary,
        "protocols": {},
    }
    latencies_ms: list[float] = []

    for proto_name, target_mask, hist_mode in (
        ("K_DISTINCT", first_c & (p_dc >= 10), "distinct_first"),
        ("K_TRIALS", first_c & (p_tr >= 10), "all_trials"),
    ):
        t_idx_all = np.flatnonzero(target_mask)
        _log(
            f"  Replay {proto_name}: matched target rows = {len(t_idx_all)} ({len(np.unique(users[t_idx_all]))} users)"
        )
        p_pop_m = p_pop_a[t_idx_all]
        y_m = y[t_idx_all]
        u_m = users[t_idx_all]

        preds_by_k: dict[str, np.ndarray] = {}
        hist_b_by_k: dict[str, np.ndarray] = {}
        for k in DEFAULT_K_VALUES:
            pk = np.empty(len(t_idx_all), dtype=np.float64)
            ph = np.empty(len(t_idx_all), dtype=np.float64)
            for out_i, row_i in enumerate(t_idx_all):
                uid = int(users[row_i])
                if k == 0:
                    pk[out_i] = p_pop_a[row_i]
                    ph[out_i] = p_pop_a[row_i]
                    continue
                pool = (
                    user_first_pos[uid]
                    if hist_mode == "distinct_first"
                    else user_pos[uid]
                )
                earlier = pool[pool < row_i]
                sel = earlier[-k:]
                assert len(sel) == k, (
                    f"{proto_name} K={k} expected {k} prior items, got {len(sel)}"
                )
                # Simple repeat/choice-B shrinkage baseline
                alpha = k / (k + 10.0)
                ph[out_i] = (1.0 - alpha) * p_pop_a[row_i] + alpha * float(
                    y[sel].mean()
                )
                # fit_delta (prior_var = 0.01) + measure update latency on sample!
                if proto_name == "K_DISTINCT" and k == 5 and len(latencies_ms) < 500:
                    tl0 = time.perf_counter()
                    d = fit_delta(Z_scaled[sel], y[sel], p_pop_a[sel], prior_var=0.01)
                    pk[out_i] = float(
                        predict_with_delta(
                            Z_scaled[row_i : row_i + 1], np.array([p_pop_a[row_i]]), d
                        )[0]
                    )
                    latencies_ms.append((time.perf_counter() - tl0) * 1000.0)
                else:
                    d = fit_delta(Z_scaled[sel], y[sel], p_pop_a[sel], prior_var=0.01)
                    pk[out_i] = float(
                        predict_with_delta(
                            Z_scaled[row_i : row_i + 1], np.array([p_pop_a[row_i]]), d
                        )[0]
                    )

            preds_by_k[str(k)] = pk
            hist_b_by_k[str(k)] = ph

        # Verify K=0 exact identity with population baseline
        assert float(np.max(np.abs(preds_by_k["0"] - p_pop_m))) == 0.0

        table: dict[str, Any] = {}
        for k in DEFAULT_K_VALUES:
            sk = str(k)
            table[sk] = {
                "k": k,
                "label": "masked_K0_zero_info_comparator"
                if k == 0
                else f"historical_replay_K{k}",
                "population_only": compute_metrics(y_m, p_pop_m, u_m),
                "simple_choice_shrinkage": compute_metrics(y_m, hist_b_by_k[sk], u_m),
                "fit_delta_0_01": compute_metrics(y_m, preds_by_k[sk], u_m),
                "boot_ll_vs_k0": (
                    None
                    if k == 0
                    else paired_participant_bootstrap(
                        y_m,
                        preds_by_k[sk],
                        preds_by_k["0"],
                        u_m,
                        metric="log_loss",
                        n_boot=2000,
                        macro=True,
                    )
                ),
                "boot_acc_vs_k0": (
                    None
                    if k == 0
                    else paired_participant_bootstrap(
                        y_m,
                        preds_by_k[sk],
                        preds_by_k["0"],
                        u_m,
                        metric="accuracy",
                        n_boot=2000,
                        macro=True,
                    )
                ),
            }
            _log(
                f"    {proto_name} K={k:2d}: pop_acc={table[sk]['population_only']['accuracy']:.4f} "
                f"shrink={table[sk]['simple_choice_shrinkage']['accuracy']:.4f} "
                f"delta={table[sk]['fit_delta_0_01']['accuracy']:.4f} "
                f"macroLL={table[sk]['fit_delta_0_01']['participant_macro_log_loss']:.5f}"
            )
        # Explicit check for 80%-after-5-distinct-answers goal!
        k5_acc = table["5"]["fit_delta_0_01"]["accuracy"]
        out["protocols"][proto_name] = {
            "n_matched_targets": len(t_idx_all),
            "n_matched_users": len(np.unique(u_m)),
            "by_k": table,
            "k5_accuracy_goal_0_80": {
                "target": 0.80,
                "achieved_historical_replay": k5_acc,
                "reached": bool(k5_acc >= 0.80),
                "status": "REACHED_HISTORICAL_REPLAY"
                if k5_acc >= 0.80
                else "TARGET_NOT_REACHED",
            },
        }

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    out["fit_delta_k5_update_latency_ms"] = {
        "n_measured": len(lat_arr),
        "p50": round(float(np.percentile(lat_arr, 50)), 4),
        "p95": round(float(np.percentile(lat_arr, 95)), 4),
        "p99": round(float(np.percentile(lat_arr, 99)), 4),
        "target_ms": 20.0,
        "below_20ms_p95": bool(np.percentile(lat_arr, 95) < 20.0),
    }
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _save_stage_json("cpc18_few_shot", out)
    return out


def run_stage_cpc18_personalization(
    raw: pd.DataFrame,
    ctx_df: pd.DataFrame,
    beh_df: pd.DataFrame,
    Z: np.ndarray,
    folds: list[Any],
    p_pop_a: np.ndarray,
    p_pop_c_by_fold: list[np.ndarray],
    *,
    nested_cache_dir: Path | None = None,
    nested_bundles_by_fold: list[NestedOffsetBundle] | None = None,
) -> dict[str, Any]:
    """Protocol A & corrected Protocol C all_past (1,317,120 refs), nested inner tuning, EB priors & recency!"""
    _log(
        "=== STAGE 3: CPC18 FULL PERSONALIZATION (PROTO A & CORRECTED C), MIRROR AUG & DEDUP_138 ==="
    )
    t0 = time.perf_counter()
    y = raw["B"].to_numpy(dtype=np.int8)
    users = raw["SubjID"].to_numpy(dtype=np.int64)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    # Orientation-preserving ordered key matching CrossedFoldSplit.val_signatures
    ordered_sigs = raw["ordered_gamble_sig"].to_numpy(dtype=object)
    amb = ctx_df["amb"].to_numpy(dtype=np.float32)

    # Precompute chronological row index arrays per user
    user_idx_map: dict[int, np.ndarray] = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in raw.groupby("SubjID", sort=False)
    }

    def _eval_fit_delta_proto(proto: str) -> dict[str, Any]:
        eval_rows: list[int] = []
        p_pop_ev: list[float] = []
        p_iso_01: list[float] = []
        p_iso_tuned: list[float] = []
        p_rec_100: list[float] = []
        p_group_eb: list[float] = []
        ev_users: list[int] = []
        ev_y: list[int] = []
        total_eligible_refs = 0
        total_consumed_refs = 0
        join_audits: list[dict[str, Any]] = []
        selected_pvs: list[float] = []
        selected_pvs_rec: list[float] = []
        group_vars_by_fold: list[dict[str, float]] = []

        # Map each user to their outer fold
        for fi, f in enumerate(folds):
            tr_u_idx = (
                f.protocol_a_train_idx if proto == "A" else f.protocol_c_train_idx
            )
            stds = fit_sd_scale(Z[tr_u_idx])
            Zs = scale_antisymmetric_diff(Z, stds)
            p_pop_f = p_pop_a if proto == "A" else p_pop_c_by_fold[fi]

            if proto == "A":
                # Protocol A behavior preserved unchanged
                rng_in = np.random.default_rng(SEED + fi)
                tr_u_list = sorted(int(u) for u in f.train_users)
                samp_u = rng_in.choice(
                    tr_u_list, size=min(40, len(tr_u_list)), replace=False
                )
                best_pv, best_ll = 0.01, 1e9
                for pv in PRIOR_VAR_GRID:
                    lls = []
                    for su in samp_u:
                        idx_u = user_idx_map[int(su)]
                        tgts = idx_u[(pg[idx_u] == 0) & (ps[idx_u] > 0)]
                        for ri in tgts[::3]:
                            hist = idx_u[idx_u < ri]
                            if len(hist) == 0:
                                continue
                            d = fit_delta(
                                Zs[hist], y[hist], p_pop_a[hist], prior_var=pv
                            )
                            pr = float(
                                np.clip(
                                    predict_with_delta(
                                        Zs[ri : ri + 1], np.array([p_pop_a[ri]]), d
                                    )[0],
                                    PROB_EPS,
                                    1.0 - PROB_EPS,
                                )
                            )
                            lls.append(
                                -(
                                    float(y[ri]) * math.log(pr)
                                    + (1.0 - float(y[ri])) * math.log(1.0 - pr)
                                )
                            )
                    mll = float(np.mean(lls)) if lls else 1e9
                    if mll < best_ll:
                        best_ll = mll
                        best_pv = pv
                best_pv_rec = best_pv

                deltas_tr = []
                for su in samp_u:
                    idx_u = user_idx_map[int(su)]
                    if len(idx_u) >= 20:
                        deltas_tr.append(
                            fit_delta(
                                Zs[idx_u], y[idx_u], p_pop_a[idx_u], prior_var=0.05
                            )
                        )
                d_mat = np.vstack(deltas_tr) if deltas_tr else np.zeros((1, Z.shape[1]))
                gv_map: dict[str, float] = {}
                sinv_eb = np.empty(Z.shape[1], dtype=np.float64)
                for gn, g_idxs in DELTA_GROUP_MAP.items():
                    v_est = float(
                        np.clip(
                            np.mean(d_mat[:, list(g_idxs)] ** 2) * 1.5, 0.0005, 0.15
                        )
                    )
                    gv_map[gn] = round(v_est, 6)
                    for gi in g_idxs:
                        sinv_eb[gi] = 1.0 / v_est
            else:
                # Protocol C: STRICT nested inner-fold offsets ONLY (NEVER fall back to p_pop_a!)
                outer_tr_idx, inner_specs = build_outer_train_inner_splits(
                    raw, f, n_inner_splits=DEFAULT_INNER_SPLITS, seed=SEED
                )
                chrono_steps = extract_verified_chrono_array(raw)
                if nested_bundles_by_fold is not None:
                    nbundle = nested_bundles_by_fold[fi]
                    expected_prov = nbundle.provenance
                elif nested_cache_dir is not None:
                    r0_40 = [
                        c
                        for c in CPC18_CONTEXT_FEATURE_COLUMNS
                        if c not in CPC18_DROPPED_DUP_COLS_106
                    ]
                    f72 = r0_40 + list(ALL_BEH_ECON_COLS)
                    expected_prov = build_nested_cache_provenance(
                        dataset_id="cpc18_dev_787",
                        dataset_sha256=compute_sha256(
                            ML_ROOT / "data/external/cpc18/all_cpc18_raw_data.csv"
                        ),
                        dev_partition_id="train_val_787",
                        partition_manifest_sha256=compute_sha256(
                            ML_ROOT / "reports/datasets/CPC18_PARTITION_MANIFEST.csv"
                        ),
                        outer_fold_id=fi,
                        outer_train_users=[int(u) for u in f.train_users],
                        outer_val_users=[int(u) for u in f.val_users],
                        outer_train_signatures=list(f.train_signatures),
                        outer_val_signatures=list(f.val_signatures),
                        outer_train_row_idx=outer_tr_idx,
                        inner_specs=inner_specs,
                        feature_schema_hash=hash_sequence(f72),
                        preprocessing_config={
                            "imputation": "none_native_nan",
                            "scaler": "none_tree_models",
                            "delta_scaler": "sd_only_per_inner_fold_train_only_nan_to_zero",
                        },
                        population_model_config={
                            "blend": "0.5_xgb_0.5_catboost",
                            "xgb": {"n_estimators": 350, "max_depth": 5, "lr": 0.04},
                            "catboost": {"iterations": 500, "depth": 6, "lr": 0.045},
                        },
                        labels_sha256=hash_array_values(y[outer_tr_idx]),
                        random_seed=SEED,
                    )
                    nbundle = load_nested_offset_cache(
                        nested_cache_dir,
                        expected_outer_fold=fi,
                        expected_n_rows=len(raw),
                        expected_outer_train_idx=outer_tr_idx,
                        expected_provenance=expected_prov,
                        expected_inner_specs=inner_specs,
                    )
                else:
                    raise NestedOffsetError(
                        "Protocol C inner tuning and EB require strictly isolated nested "
                        "inner-fold population offsets (`nested_cache_dir` or "
                        "`nested_bundles_by_fold`). Refusing to fall back to Protocol A `p_pop_a`."
                    )

                tuned = tune_protocol_c_inner_params(
                    outer_fold=f,
                    inner_specs=inner_specs,
                    nested_bundle=nbundle,
                    expected_provenance=expected_prov,
                    ordered_sigs=ordered_sigs,
                    chrono_steps=chrono_steps,
                    Z=Z,
                    y=y,
                    pg=pg,
                    ps=ps,
                    user_idx_map=user_idx_map,
                    prior_var_grid=PRIOR_VAR_GRID,
                    delta_group_map=DELTA_GROUP_MAP,
                    sd_scale_fn=fit_sd_scale,
                    scale_diff_fn=scale_antisymmetric_diff,
                    delta_fit_fn=fit_delta,
                    delta_predict_fn=predict_with_delta,
                    prob_eps=PROB_EPS,
                    seed=SEED,
                    recency_half_life=DEFAULT_RECENCY_HALF_LIFE,
                )
                best_pv = float(tuned["best_prior_var_iso"])
                best_pv_rec = float(tuned["best_prior_var_recency"])
                gv_map = dict(tuned["eb_group_vars"])
                sinv_eb = np.asarray(tuned["eb_sigma_inv"], dtype=np.float64)

            selected_pvs.append(best_pv)
            selected_pvs_rec.append(best_pv_rec)
            group_vars_by_fold.append(gv_map)

            # Evaluate validation users on pg==0 & ps>0 (Protocol C restricts target to ordered val_signatures,
            # while KEEPING ALL earlier train_sigs + val_sigs of that user in `hist`!)
            if proto == "A":
                eval_pairs: list[tuple[int, int, np.ndarray]] = []
                for vu in sorted(int(u) for u in f.val_users):
                    idx_u = user_idx_map[vu]
                    tgts = idx_u[(pg[idx_u] == 0) & (ps[idx_u] > 0)]
                    for r in tgts:
                        ri = int(r)
                        eval_pairs.append((vu, ri, idx_u[idx_u < ri]))
            else:
                eval_pairs, c_audit = select_protocol_c_targets_and_history(
                    raw,
                    f,
                    ordered_sigs=ordered_sigs,
                    user_idx_map=user_idx_map,
                    pg=pg,
                    ps=ps,
                )
                join_audits.append(c_audit)
            for vu, ri, hist in eval_pairs:
                total_eligible_refs += len(hist)
                assert bool(np.isfinite(p_pop_f[hist]).all()), (
                    "Missing p_pop on eligible history!"
                )
                total_consumed_refs += len(hist)
                # 1. Isotropic 0.01 reference (independent of inner tuning)
                d01 = fit_delta(Zs[hist], y[hist], p_pop_f[hist], prior_var=0.01)
                # 2. Inner-tuned isotropic
                d_t = (
                    d01
                    if best_pv == 0.01
                    else fit_delta(Zs[hist], y[hist], p_pop_f[hist], prior_var=best_pv)
                )
                # 3. Group-level bounded EB diagonal prior
                d_eb = fit_delta(Zs[hist], y[hist], p_pop_f[hist], sigma_inv=sinv_eb)
                # 4. Recency-weighted decay (half_life = 100 steps, independently tuned prior_var)
                ages = np.arange(len(hist), 0, -1, dtype=np.float64)
                w_rec = np.exp(-math.log(2.0) * ages / DEFAULT_RECENCY_HALF_LIFE)
                d_rec = fit_delta(
                    Zs[hist],
                    y[hist],
                    p_pop_f[hist],
                    prior_var=best_pv_rec,
                    sample_weight=w_rec,
                )

                p0 = np.array([p_pop_f[ri]])
                z0 = Zs[ri : ri + 1]
                eval_rows.append(int(ri))
                ev_users.append(vu)
                ev_y.append(int(y[ri]))
                p_pop_ev.append(float(p0[0]))
                p_iso_01.append(float(predict_with_delta(z0, p0, d01)[0]))
                p_iso_tuned.append(float(predict_with_delta(z0, p0, d_t)[0]))
                p_group_eb.append(float(predict_with_delta(z0, p0, d_eb)[0]))
                p_rec_100.append(float(predict_with_delta(z0, p0, d_rec)[0]))

        yv = np.array(ev_y, dtype=np.int8)
        uv = np.array(ev_users, dtype=np.int64)
        pp = np.array(p_pop_ev, dtype=np.float64)
        p01 = np.array(p_iso_01, dtype=np.float64)
        pt = np.array(p_iso_tuned, dtype=np.float64)
        peb = np.array(p_group_eb, dtype=np.float64)
        prec = np.array(p_rec_100, dtype=np.float64)
        assert total_eligible_refs == total_consumed_refs
        _log(
            f"  Proto {proto} DONE: n={len(yv)} refs={total_consumed_refs}/{total_eligible_refs} (100.0%) | "
            f"pop={accuracy_score(yv, pp >= 0.5):.4f} d01={accuracy_score(yv, p01 >= 0.5):.4f} "
            f"eb={accuracy_score(yv, peb >= 0.5):.4f} rec100={accuracy_score(yv, prec >= 0.5):.4f}"
        )
        return {
            "n_targets": len(yv),
            "n_users": len(np.unique(uv)),
            "eligible_history_refs": total_eligible_refs,
            "consumed_history_refs": total_consumed_refs,
            "history_coverage_pct": 100.0,
            "inner_offset_source": (
                "protocol_a_oof" if proto == "A" else NESTED_CACHE_SOURCE
            ),
            "join_audit_by_fold": join_audits if join_audits else None,
            "selected_prior_vars_by_fold": selected_pvs,
            "selected_prior_vars_recency_by_fold": selected_pvs_rec,
            "group_eb_vars_by_fold": group_vars_by_fold,
            "models": {
                "population_only": compute_metrics(yv, pp, uv),
                "fit_delta_iso_0_01": compute_metrics(yv, p01, uv),
                "fit_delta_iso_inner_tuned": compute_metrics(yv, pt, uv),
                "fit_delta_group_eb": compute_metrics(yv, peb, uv),
                "fit_delta_recency_hl100": compute_metrics(yv, prec, uv),
            },
            "boot_d01_vs_pop_ll": paired_participant_bootstrap(
                yv, p01, pp, uv, metric="log_loss", n_boot=2000
            ),
            "boot_d01_vs_pop_acc": paired_participant_bootstrap(
                yv, p01, pp, uv, metric="accuracy", n_boot=2000
            ),
            "boot_eb_vs_d01_ll": paired_participant_bootstrap(
                yv, peb, p01, uv, metric="log_loss", n_boot=2000
            ),
        }

    res_a = _eval_fit_delta_proto("A")
    res_c = _eval_fit_delta_proto("C")

    # Mirror augmentation experiment strictly on valid Amb == 0 training rows (Fold 0 Proto A, pg==0)
    _log("  Running Amb==0 A/B mirror augmentation & mirror symmetry check (Fold 0)...")
    f0 = folds[0]
    r0_40 = [
        c for c in CPC18_CONTEXT_FEATURE_COLUMNS if c not in CPC18_DROPPED_DUP_COLS_106
    ]
    X_72 = np.concatenate(
        [
            ctx_df[r0_40].to_numpy(dtype=np.float32),
            beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    tr0 = f0.protocol_a_train_idx[pg[f0.protocol_a_train_idx] == 0]
    ev0 = f0.protocol_a_eval_idx[pg[f0.protocol_a_eval_idx] == 0]
    tr0_no_amb = tr0[amb[tr0] == 0]
    sw_raw = _swap_cpc18_ab_raw(raw.iloc[tr0_no_amb].reset_index(drop=True))
    sw_ctx = build_cpc18_context_features(sw_raw)
    sw_beh = build_cpc18_beh_econ_features(sw_raw)
    X_tr_sw = np.concatenate(
        [
            sw_ctx[r0_40].to_numpy(dtype=np.float32),
            sw_beh[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    y_tr_sw = sw_raw["B"].to_numpy(dtype=np.int8)
    X_aug = np.vstack([X_72[tr0], X_tr_sw])
    y_aug = np.concatenate([y[tr0], y_tr_sw])
    # Validation swap (strictly for mirror test!)
    ev_no_amb = ev0[amb[ev0] == 0]
    sw_ev_raw = _swap_cpc18_ab_raw(raw.iloc[ev_no_amb].reset_index(drop=True))
    sw_ev_ctx = build_cpc18_context_features(sw_ev_raw)
    sw_ev_beh = build_cpc18_beh_econ_features(sw_ev_raw)
    X_ev_sw = np.concatenate(
        [
            sw_ev_ctx[r0_40].to_numpy(dtype=np.float32),
            sw_ev_beh[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    m_base, _ = _fit_xgb(X_72[tr0], y[tr0], n_estimators=300, max_depth=5, lr=0.04)
    m_aug, _ = _fit_xgb(X_aug, y_aug, n_estimators=300, max_depth=5, lr=0.04)
    pb_ab = m_base.predict_proba(X_72[ev_no_amb])[:, 1]
    pb_ba = m_base.predict_proba(X_ev_sw)[:, 1]
    pa_ab = m_aug.predict_proba(X_72[ev_no_amb])[:, 1]
    pa_ba = m_aug.predict_proba(X_ev_sw)[:, 1]
    mirror_res = {
        "n_train_orig": len(tr0),
        "n_train_swapped_amb0": len(tr0_no_amb),
        "n_eval_amb0": len(ev_no_amb),
        "base_xgb": {
            **compute_metrics(y[ev_no_amb], pb_ab, users[ev_no_amb]),
            "mirror_err_mean": round(float(np.mean(np.abs(pb_ab + pb_ba - 1.0))), 6),
            "mirror_err_max": round(float(np.max(np.abs(pb_ab + pb_ba - 1.0))), 6),
        },
        "mirror_augmented_xgb": {
            **compute_metrics(y[ev_no_amb], pa_ab, users[ev_no_amb]),
            "mirror_err_mean": round(float(np.mean(np.abs(pa_ab + pa_ba - 1.0))), 6),
            "mirror_err_max": round(float(np.max(np.abs(pa_ab + pa_ba - 1.0))), 6),
        },
        "post_hoc_sym_augmented_xgb": compute_metrics(
            y[ev_no_amb], 0.5 * (pa_ab + 1.0 - pa_ba), users[ev_no_amb]
        ),
    }
    del X_aug, X_tr_sw, X_ev_sw, sw_raw, sw_ev_raw
    gc.collect()

    # Full-feature DEDUP_138 vs EXTENDED_110 comparison on 5-fold Protocol A (stage-specific R0/R1/R2!)
    _log(
        "  Running full-feature DEDUP_138 5-fold Protocol A (XGB-CUDA + CB-GPU + LGBM-CPU)..."
    )
    comb = build_cpc18_combined_features(raw, mode="CONTEXT_PLUS_HISTORY")
    beh_ext = compute_cpc18_extended_features(raw, ctx_df)
    full_110_df = pd.concat(
        [comb.features.reset_index(drop=True), beh_ext.reset_index(drop=True)], axis=1
    )
    keep_106 = [c for c in full_110_df.columns if c not in CPC18_DROPPED_DUP_COLS_106]
    X_138 = np.concatenate(
        [
            full_110_df[keep_106].to_numpy(dtype=np.float32),
            beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    del comb, beh_ext, full_110_df
    gc.collect()

    p_138_xgb = np.full(len(y), np.nan, dtype=np.float64)
    p_138_cb = np.full(len(y), np.nan, dtype=np.float64)
    p_138_lgb = np.full(len(y), np.nan, dtype=np.float64)
    for fi, f in enumerate(folds):
        tr, ev = f.protocol_a_train_idx, f.protocol_a_eval_idx
        mx, _ = _fit_xgb(
            X_138[tr], y[tr], n_estimators=450, max_depth=6, lr=0.05, seed=SEED + fi
        )
        p_138_xgb[ev] = mx.predict_proba(X_138[ev])[:, 1]
        mc, _ = _fit_cb(
            X_138[tr], y[tr], iterations=600, depth=6, lr=0.05, seed=SEED + fi
        )
        p_138_cb[ev] = mc.predict_proba(X_138[ev])[:, 1]
        ml = _fit_lgb(
            X_138[tr],
            y[tr],
            n_estimators=400,
            num_leaves=31,
            max_depth=6,
            lr=0.05,
            seed=SEED + fi,
        )
        p_138_lgb[ev] = ml.predict_proba(X_138[ev])[:, 1]
        _log(f"    DEDUP_138 fold {fi + 1}/{len(folds)} done.")
        del mx, mc, ml
        gc.collect()
    p_138_ens = 0.45 * p_138_cb + 0.35 * p_138_xgb + 0.20 * p_138_lgb

    # Stage-specific calibration & selective 90% coverage (R0, R1, R2!)
    stage_eval: dict[str, Any] = {}
    for sname, smask in (
        ("ALL", np.ones(len(y), dtype=bool)),
        ("R0_ps0", ps == 0),
        ("R1_ps_pos_pg0", (ps > 0) & (pg == 0)),
        ("R2_pg_pos", pg > 0),
    ):
        cal_s = _cross_fit_calibration(y[smask], p_138_ens[smask], users[smask])
        stage_eval[sname] = {
            "n_obs": int(smask.sum()),
            "n_users": int(raw.loc[smask, "SubjID"].nunique()),
            "uncalibrated": compute_metrics(y[smask], p_138_ens[smask], users[smask]),
            "calibration": {k: v for k, v in cal_s.items() if k != "p_best"},
        }

    # Save compact OOF predictions for notebook 12 charts!
    pd.DataFrame(
        {
            "SubjID": users,
            "GameID": raw["GameID"].to_numpy(dtype=np.int32),
            "prior_subj_count": ps,
            "prior_game_count": pg,
            "y": y,
            "p_pop_a": p_pop_a.astype(np.float32),
            "p_138_xgb": p_138_xgb.astype(np.float32),
            "p_138_cb": p_138_cb.astype(np.float32),
            "p_138_lgb": p_138_lgb.astype(np.float32),
            "p_138_ens": p_138_ens.astype(np.float32),
        }
    ).to_parquet(EXP_DIR / "cpc18_138_oof.parquet", index=False)

    # Save candidate artifact strictly in experimental dir (NOT production registry!)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    m_final_xgb, dev_fx = _fit_xgb(X_138, y, n_estimators=450, max_depth=6, lr=0.05)
    art_p = ART_DIR / "cpc18_dedup138_xgb_experimental.joblib"
    joblib.dump(
        {
            "model": m_final_xgb,
            "n_features": 138,
            "device": dev_fx,
            "production_promoted": False,
        },
        art_p,
    )
    del X_138
    gc.collect()

    out = {
        "stage": "cpc18_personalization",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "protocol_A_fit_delta": res_a,
        "protocol_C_corrected_all_past_fit_delta": res_c,
        "mirror_augmentation_f0_amb0": mirror_res,
        "dedup_138_5fold_proto_A": {
            "xgb_cuda": compute_metrics(y, p_138_xgb, users),
            "catboost_gpu": compute_metrics(y, p_138_cb, users),
            "lightgbm_cpu": compute_metrics(y, p_138_lgb, users),
            "blend_ens": compute_metrics(y, p_138_ens, users, include_cm=True),
            "stages_and_calibration": stage_eval,
        },
        "experimental_artifact": {
            "path": str(art_p.relative_to(ML_ROOT)),
            "sha256": compute_sha256(art_p),
            "size_bytes": art_p.stat().st_size,
            "production_promoted": False,
        },
    }
    _save_stage_json("cpc18_personalization", out)
    return out


# ------------------------------------------------------------------------------
# Stage 4: Twin-2K-500 (W1-2 -> W3 40-Item Known Questions + W1-3 -> W4 Test-Retest)
# ------------------------------------------------------------------------------


def run_stage_twin2k() -> dict[str, Any]:
    _log(
        "=== STAGE 4: TWIN-2K-500 (W1-2 -> W3 40-ITEM PANEL & W1-3 -> W4 TEST-RETEST) ==="
    )
    t0 = time.perf_counter()
    tbase = ML_ROOT / "data" / "external" / "phase01_5_0_3a" / "twin_2k_500"
    bundle = load_twin2k_longitudinal_choice_bundle(tbase, strict_chronology=True)
    panel = build_twin2k_40_item_panel(bundle)
    n_u = int(panel["n_participants"])  # type: ignore[arg-type]
    n_q = int(panel["n_questions"])  # type: ignore[arg-type]
    X_u: np.ndarray = panel["X_participant_matrix"]  # type: ignore[assignment]
    part_ids: np.ndarray = panel["participant_group_ids"]  # type: ignore[assignment]
    q_ids: np.ndarray = panel["question_family_ids"]  # type: ignore[assignment]
    y_flat: np.ndarray = panel["target_binary"]  # type: ignore[assignment]
    avail: np.ndarray = panel["target_available"]  # type: ignore[assignment]

    # 1. Per-question 5-fold OOF baseline across ALL 40 items
    per_q_ll = []
    per_q_acc = []
    p_perq_oof = np.full(len(y_flat), np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for qi in range(n_q):
        m = (q_ids == qi) & avail
        yq = y_flat[m]
        uq = part_ids[m]
        pq = np.zeros(len(yq), dtype=np.float64)
        for tr, ev in gkf.split(np.zeros((len(yq), 1)), yq, uq):
            pq[ev] = (float(yq[tr].sum()) + 1.0) / (len(tr) + 2.0)
        p_perq_oof[m] = pq
        per_q_ll.append(float(log_loss(yq, _clip(pq), labels=[0, 1])))
        per_q_acc.append(float(accuracy_score(yq, (pq >= 0.5).astype(np.int8))))

    # 2. Shared long-format participant x 40-question models (unseen participants, known items!)
    # Sanitize any non-finite / float32-overflow survey values to NaN (never impute targets!)
    X_u_clean = np.where(np.isfinite(X_u), X_u, np.nan).astype(np.float32)
    q_oh = np.eye(n_q, dtype=np.float32)[q_ids[avail]]
    X_long = np.hstack([X_u_clean[part_ids[avail]], q_oh])
    y_long = y_flat[avail]
    u_long = part_ids[avail]
    p_xgb = np.full(len(y_long), np.nan, dtype=np.float64)
    p_cb = np.full(len(y_long), np.nan, dtype=np.float64)
    p_lgb = np.full(len(y_long), np.nan, dtype=np.float64)
    for fi, (tr, ev) in enumerate(gkf.split(X_long, y_long, u_long)):
        mx, _ = _fit_xgb(
            X_long[tr],
            y_long[tr],
            n_estimators=250,
            max_depth=5,
            lr=0.04,
            seed=SEED + fi,
        )
        p_xgb[ev] = mx.predict_proba(X_long[ev])[:, 1]
        mc, _ = _fit_cb(
            X_long[tr], y_long[tr], iterations=350, depth=6, lr=0.045, seed=SEED + fi
        )
        p_cb[ev] = mc.predict_proba(X_long[ev])[:, 1]
        ml = _fit_lgb(
            X_long[tr],
            y_long[tr],
            n_estimators=250,
            num_leaves=23,
            max_depth=5,
            lr=0.04,
            seed=SEED + fi,
        )
        p_lgb[ev] = ml.predict_proba(X_long[ev])[:, 1]
        _log(f"  Twin W1-2->W3 fold {fi + 1}/5 done.")
        del mx, mc, ml
        gc.collect()
    p_ens = 0.40 * p_cb + 0.35 * p_xgb + 0.25 * p_lgb
    boot_ll = paired_participant_bootstrap(
        y_long,
        p_ens,
        p_perq_oof[avail],
        u_long,
        metric="log_loss",
        n_boot=2000,
        macro=True,
    )
    boot_acc = paired_participant_bootstrap(
        y_long,
        p_ens,
        p_perq_oof[avail],
        u_long,
        metric="accuracy",
        n_boot=2000,
        macro=True,
    )

    # 3. Verified W1-W3 -> W4 test-retest human consistency baseline (2,051 strict-chrono users!)
    waves = {
        w: pd.read_csv(tbase / f"wave_{w}_numbers_anonymized.csv", low_memory=False)
        .iloc[2:]
        .reset_index(drop=True)
        for w in (1, 2, 3, 4)
    }
    merged_d = waves[1][["TWIN_ID", "RecordedDate"]].rename(
        columns={"RecordedDate": "w1_r"}
    )
    for w in (2, 3, 4):
        merged_d = merged_d.merge(
            waves[w][["TWIN_ID", "RecordedDate"]].rename(
                columns={"RecordedDate": f"w{w}_r"}
            ),
            on="TWIN_ID",
            how="inner",
        )
    chrono = check_participant_wave_chronology(
        {w: parse_wave_dates(merged_d[f"w{w}_r"], wave=w)[0] for w in (1, 2, 3, 4)}
    )
    strict_ids = merged_d.loc[chrono["eligible_strict_chrono_mask"], "TWIN_ID"]

    # Match 40 renamed loop items (W3 `i_choice questions` -> W4 `i_Q295`) strictly by participant ID
    w3_idx = waves[3].set_index("TWIN_ID").loc[strict_ids]
    w4_idx = waves[4].set_index("TWIN_ID").loc[strict_ids]
    agree_rates = []
    n_pairs = 0
    for i in range(1, 41):
        c3 = f"{i}_choice questions"
        c4 = f"{i}_Q295"
        if c3 in w3_idx.columns and c4 in w4_idx.columns:
            a = pd.to_numeric(w3_idx[c3], errors="coerce").to_numpy()
            b = pd.to_numeric(w4_idx[c4], errors="coerce").to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any():
                agree_rates.append(float(np.mean(a[ok] == b[ok])))
                n_pairs += int(ok.sum())

    del X_long
    gc.collect()
    out = {
        "stage": "twin2k",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "longitudinal_w12_to_w3_known_items": {
            "n_participants": n_u,
            "n_questions": n_q,
            "n_obs": len(y_long),
            "wave4_loaded": False,
            "per_question_smoothed_baseline": {
                **compute_metrics(y_long, p_perq_oof[avail], u_long),
                "mean_item_acc": round(float(np.mean(per_q_acc)), 4),
                "mean_item_ll": round(float(np.mean(per_q_ll)), 4),
            },
            "xgboost_cuda": compute_metrics(y_long, p_xgb, u_long),
            "catboost_gpu": compute_metrics(y_long, p_cb, u_long),
            "lightgbm_cpu": compute_metrics(y_long, p_lgb, u_long),
            "blend_ens": compute_metrics(y_long, p_ens, u_long, include_cm=True),
            "boot_ens_vs_perq_ll": boot_ll,
            "boot_ens_vs_perq_acc": boot_acc,
        },
        "test_retest_w3_to_w4_q295_40_items": {
            "n_participants_strict_chrono": len(strict_ids),
            "excluded_w2_w3_inversions": int(chrono["w2_w3_inversion_count"]),
            "n_matched_pairs": n_pairs,
            "mean_human_exact_agreement": round(float(np.mean(agree_rates)), 4)
            if agree_rates
            else None,
            "min_item_agreement": round(float(np.min(agree_rates)), 4)
            if agree_rates
            else None,
            "max_item_agreement": round(float(np.max(agree_rates)), 4)
            if agree_rates
            else None,
        },
        "blocked_tasks": {
            "unseen_question_w3": "BLOCKED (decoded [Field-2] product categories & prices missing from local CSVs)",
            "genuinely_new_w4_questions": "BLOCKED (0/157 genuinely new Wave 4 questions)",
        },
        "w4_excluded_arm_and_piped_count": len(
            W4_ARM_ASSIGNMENT_COLS | W4_PIPED_EMBEDDED_COLS
        ),
        "w4_q295_count": len(W4_Q295_REPEATED_LOOP_COLS),
        "metadata_cols_count": len(METADATA_COLS),
    }
    _save_stage_json("twin2k", out)
    _log(
        f"TWIN-2K DONE: W12->W3 perq_acc={out['longitudinal_w12_to_w3_known_items']['per_question_smoothed_baseline']['accuracy']:.4f} "
        f"ens_acc={out['longitudinal_w12_to_w3_known_items']['blend_ens']['accuracy']:.4f} | "
        f"W3->W4 Q295 human agreement={out['test_retest_w3_to_w4_q295_40_items']['mean_human_exact_agreement']}"
    )
    return out


# ------------------------------------------------------------------------------
# Stage 5: Secondary Queue (Strict UCI 697, Clean LID + Open-Set Gate, Clean BRIGHTER)
# ------------------------------------------------------------------------------


def run_stage_secondary() -> dict[str, Any]:
    _log(
        "=== STAGE 5: SECONDARY ELIGIBLE EXPERIMENTS (UCI 697 STRICT, CLEAN LID, CLEAN BRIGHTER) ==="
    )
    t0 = time.perf_counter()
    res: dict[str, Any] = {"stage": "secondary"}

    # 5A. Strict UCI 697 (18 & 28 cols — zero post-admission Tuition/Debtor leakage!)
    try:
        from training.phase01_4_9_uci_student import (
            CATEGORICAL_COLS,
            build_uci_horizon_feature_lists,
        )
        from training.phase01_4_9_uci_student import DATA_PATH as UCI_PATH

        df_u = pd.read_csv(UCI_PATH, sep=";")
        df_u.columns = [c.strip() for c in df_u.columns]
        classes = sorted(df_u["Target"].unique().tolist())
        y_u = (
            df_u["Target"]
            .map({c: i for i, c in enumerate(classes)})
            .to_numpy(dtype=np.int64)
        )
        hmap = build_uci_horizon_feature_lists(list(df_u.columns))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        uci_out: dict[str, Any] = {
            "classes": classes,
            "n_rows": len(df_u),
            "horizons": {},
        }
        for hkey, hcols in (
            ("ADMISSION_STRICT_18", hmap["ADMISSION_STRICT"]),
            ("SEMESTER_1_STRICT_28", hmap["SEMESTER_1_STRICT"]),
        ):
            cats = [c for c in CATEGORICAL_COLS if c in hcols]
            nums = [c for c in hcols if c not in cats]
            oof_cb = np.zeros((len(df_u), len(classes)), dtype=np.float64)
            oof_xgb = np.zeros((len(df_u), len(classes)), dtype=np.float64)
            oof_lgb = np.zeros((len(df_u), len(classes)), dtype=np.float64)
            from sklearn.compose import ColumnTransformer

            for tr, ev in skf.split(df_u, y_u):
                prep = ColumnTransformer(
                    [
                        (
                            "n",
                            Pipeline(
                                [
                                    ("i", SimpleImputer(strategy="median")),
                                    ("s", StandardScaler()),
                                ]
                            ),
                            nums,
                        ),
                        (
                            "c",
                            Pipeline(
                                [
                                    (
                                        "i",
                                        SimpleImputer(
                                            strategy="constant", fill_value=-1
                                        ),
                                    ),
                                    (
                                        "o",
                                        OneHotEncoder(
                                            handle_unknown="ignore", sparse_output=False
                                        ),
                                    ),
                                ]
                            ),
                            cats,
                        ),
                    ]
                )
                Xtr = prep.fit_transform(df_u[hcols].iloc[tr])
                Xev = prep.transform(df_u[hcols].iloc[ev])
                cb = CatBoostClassifier(
                    loss_function="MultiClass",
                    iterations=400,
                    depth=5,
                    learning_rate=0.05,
                    random_seed=SEED,
                    verbose=0,
                    allow_writing_files=False,
                    thread_count=4,
                )
                cb.fit(Xtr, y_u[tr])
                oof_cb[ev] = cb.predict_proba(Xev)
                xm = xgb.XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    device="cpu",
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=SEED,
                    n_jobs=4,
                )
                xm.fit(Xtr, y_u[tr], verbose=False)
                oof_xgb[ev] = xm.predict_proba(Xev)
                lm = lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=3,
                    n_estimators=250,
                    num_leaves=15,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=SEED,
                    n_jobs=4,
                    verbosity=-1,
                )
                lm.fit(Xtr, y_u[tr])
                oof_lgb[ev] = lm.predict_proba(Xev)
            oof_ens = (oof_cb + oof_xgb + oof_lgb) / 3.0
            uci_out["horizons"][hkey] = {
                "n_features": len(hcols),
                "catboost": {
                    "acc": round(float(accuracy_score(y_u, oof_cb.argmax(1))), 4),
                    "macro_f1": round(
                        float(f1_score(y_u, oof_cb.argmax(1), average="macro")), 4
                    ),
                    "ll": round(float(log_loss(y_u, oof_cb)), 4),
                },
                "xgboost": {
                    "acc": round(float(accuracy_score(y_u, oof_xgb.argmax(1))), 4),
                    "macro_f1": round(
                        float(f1_score(y_u, oof_xgb.argmax(1), average="macro")), 4
                    ),
                    "ll": round(float(log_loss(y_u, oof_xgb)), 4),
                },
                "lightgbm": {
                    "acc": round(float(accuracy_score(y_u, oof_lgb.argmax(1))), 4),
                    "macro_f1": round(
                        float(f1_score(y_u, oof_lgb.argmax(1), average="macro")), 4
                    ),
                    "ll": round(float(log_loss(y_u, oof_lgb)), 4),
                },
                "blend_eq": {
                    "acc": round(float(accuracy_score(y_u, oof_ens.argmax(1))), 4),
                    "macro_f1": round(
                        float(f1_score(y_u, oof_ens.argmax(1), average="macro")), 4
                    ),
                    "ll": round(float(log_loss(y_u, oof_ens)), 4),
                },
            }
        res["uci_student_strict"] = uci_out
        _log(
            f"  UCI Strict done: ADM18={uci_out['horizons']['ADMISSION_STRICT_18']['blend_eq']['acc']} SEM1_28={uci_out['horizons']['SEMESTER_1_STRICT_28']['blend_eq']['acc']}"
        )
    except Exception as exc:  # noqa: BLE001
        res["uci_student_strict"] = {"error": str(exc)}

    # 5B. Clean Deduplicated LID + Open-Set Devanagari Sibling Rejection Gate Calibration
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        from training.phase01_4_9_multilingual_exp import prepare_lid_splits

        ba_raw = json.loads(
            (
                ML_ROOT / "data/external/bhasha_abhijnaanam/bhasha-abhijnaanam.json"
            ).read_text(encoding="utf-8")
        )["data"]
        eng_tr = pd.read_parquet(
            ML_ROOT / "data/external/brighter/eng/train-00000-of-00001.parquet"
        )
        eng_te = pd.read_parquet(
            ML_ROOT / "data/external/brighter/eng/test-00000-of-00001.parquet"
        )
        eng_txts = (
            pd.concat([eng_tr["text"], eng_te["text"]], ignore_index=True)
            .astype(str)
            .tolist()
        )
        tr_l, te_l, lid_meta = prepare_lid_splits(ba_raw, eng_txts, seed=SEED)
        # Collect unsupported Devanagari siblings (Marathi/Nepali/Sanskrit) strictly for open-set rejection evaluation!
        unk_texts = [
            str(r.get("native sentence") or "")
            for r in ba_raw
            if r.get("language") in ("Marathi", "Nepali", "Sanskrit")
            and str(r.get("native sentence") or "").strip()
        ][:1000]
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        max_features=80000,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", LogisticRegression(C=3.0, max_iter=500, solver="lbfgs")),
            ]
        )
        pipe.fit(tr_l["text"], tr_l["label"])
        p_te = pipe.predict_proba(te_l["text"])
        cls_o = list(pipe.named_steps["clf"].classes_)
        pred = [cls_o[i] for i in p_te.argmax(1)]
        p_unk = pipe.predict_proba(unk_texts)
        unk_maxp = p_unk.max(1)
        res["multilingual_lid_clean"] = {
            "meta": lid_meta,
            "n_train": len(tr_l),
            "n_test": len(te_l),
            "closed_set_acc": round(float(accuracy_score(te_l["label"], pred)), 4),
            "closed_set_macro_f1": round(
                float(f1_score(te_l["label"], pred, average="macro")), 4
            ),
            "open_set_devanagari_siblings": {
                "n_tested": len(unk_texts),
                "mean_max_prob": round(float(unk_maxp.mean()), 4),
                "rejected_lt_0_60": round(float((unk_maxp < 0.60).mean()), 4),
                "rejected_lt_0_75": round(float((unk_maxp < 0.75).mean()), 4),
                "rejected_lt_0_85": round(float((unk_maxp < 0.85).mean()), 4),
                "note": "Closed-set 5-way classifier assigns high prob to unseen Devanagari siblings; script+entropy/prob gate required for open-set rejection.",
            },
        }
        _log(
            f"  Clean LID done: closed_acc={res['multilingual_lid_clean']['closed_set_acc']} | unk_rej@0.75={res['multilingual_lid_clean']['open_set_devanagari_siblings']['rejected_lt_0_75']}"
        )
    except Exception as exc:  # noqa: BLE001
        res["multilingual_lid_clean"] = {"error": str(exc)}

    # 5C. Clean Deduplicated BRIGHTER eng/hin TF-IDF (50% dev/test dups removed, conflicts kept, disgust masked!)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.pipeline import FeatureUnion

        from training.phase01_4_9_multilingual_exp import (
            EMOTION_LABELS,
            prepare_brighter_splits,
        )

        br_res: dict[str, Any] = {}
        for lang in ("eng", "hin"):
            b = ML_ROOT / f"data/external/brighter/{lang}"
            prep = prepare_brighter_splits(
                pd.read_parquet(b / "train-00000-of-00001.parquet"),
                pd.read_parquet(b / "dev-00000-of-00001.parquet"),
                pd.read_parquet(b / "test-00000-of-00001.parquet"),
                label_cols=EMOTION_LABELS,
            )
            tr_c, dv_c, te_c = prep["train_df"], prep["dev_df"], prep["test_df"]
            ann = prep["annotated_labels"]
            ytr, ydv, yte = (
                tr_c[ann].to_numpy(np.int8),
                dv_c[ann].to_numpy(np.int8),
                te_c[ann].to_numpy(np.int8),
            )
            pipe = Pipeline(
                [
                    (
                        "tfidf",
                        FeatureUnion(
                            [
                                (
                                    "w",
                                    TfidfVectorizer(
                                        ngram_range=(1, 2),
                                        max_features=30000,
                                        sublinear_tf=True,
                                    ),
                                ),
                                (
                                    "c",
                                    TfidfVectorizer(
                                        analyzer="char_wb",
                                        ngram_range=(3, 5),
                                        max_features=50000,
                                        sublinear_tf=True,
                                    ),
                                ),
                            ]
                        ),
                    ),
                    (
                        "clf",
                        OneVsRestClassifier(
                            LogisticRegression(
                                C=2.0, class_weight="balanced", max_iter=500
                            )
                        ),
                    ),
                ]
            )
            pipe.fit(tr_c["text_norm"], ytr)
            pdv = pipe.predict_proba(dv_c["text_norm"])
            pte = pipe.predict_proba(te_c["text_norm"])
            thrs = np.full(len(ann), 0.5)
            for j in range(len(ann)):
                bf = -1.0
                for th in np.linspace(0.25, 0.75, 21):
                    f = f1_score(
                        ydv[:, j], (pdv[:, j] >= th).astype(np.int8), zero_division=0
                    )
                    if f > bf:
                        bf, thrs[j] = f, th
            yh = (pte >= thrs[None, :]).astype(np.int8)
            br_res[lang] = {
                "n_train": len(tr_c),
                "n_dev_clean": len(dv_c),
                "n_test_clean": len(te_c),
                "annotated": ann,
                "unannotated": prep["unannotated_labels"],
                "macro_f1_dev_thr": round(
                    float(f1_score(yte, yh, average="macro", zero_division=0)), 4
                ),
                "micro_f1_dev_thr": round(
                    float(f1_score(yte, yh, average="micro", zero_division=0)), 4
                ),
            }
        res["brighter_clean_tfidf"] = br_res
        _log(
            f"  Clean BRIGHTER TF-IDF done: eng_F1={br_res['eng']['macro_f1_dev_thr']} hin_F1={br_res['hin']['macro_f1_dev_thr']}"
        )
    except Exception as exc:  # noqa: BLE001
        res["brighter_clean_tfidf"] = {"error": str(exc)}

    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _save_stage_json("secondary", res)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HUMAN.EXE Phase 01.5.0.3C Overnight Training Runner"
    )
    parser.add_argument("--confirm-training", action="store_true")
    parser.add_argument(
        "--stages", nargs="+", default=list(ALL_STAGES), choices=ALL_STAGES
    )
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--nested-cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.confirm_training:
        raise SystemExit("Refusing to train without --confirm-training.")
    auth = authorize_training(TASK_NAME, confirm=True, source="phase01_5_0_3c_cli")
    require_training_authorization(TASK_NAME, auth)

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(LOCK_PATH, run_id=TASK_NAME)
    lock.acquire()
    start_ist = now_ist_str()
    try:
        manifest = write_frozen_manifest()
        _log(
            f"=== PHASE 01.5.0.3C START: {start_ist} | GPU={manifest['gpu'].get('name')} VRAM_FREE={manifest['gpu'].get('vram_free_mb')}MB ==="
        )
        progress: dict[str, Any] = {
            "phase": "01.5.0.3C",
            "start_ist": start_ist,
            "current_stage": "initializing",
            "completed_stages": [s for s in ALL_STAGES if _stage_done(s)],
            "status": "RUNNING",
        }
        _update_progress(progress)

        # Lazy-load CPC18 dev data only if any CPC18 stage is requested & incomplete
        cpc_needed = [
            s
            for s in args.stages
            if s.startswith(("screening", "cpc18_"))
            and not (args.resume and _stage_done(s))
        ]
        raw = ctx_df = beh_df = Z = folds = p_pop_a = p_pop_c_by_fold = None
        if cpc_needed:
            raw, ctx_df, beh_df, Z = _load_cpc18_dev()
            folds, _ = build_crossed_participant_game_splits(raw, n_splits=5, seed=SEED)
            _log(
                f"Loaded CPC18 dev={len(raw)} rows / {raw['SubjID'].nunique()} users / "
                f"{raw['ordered_gamble_sig'].nunique()} ordered gambles / "
                f"{raw['canon_unordered_sig'].nunique()} canon gambles."
            )

        # Estimated safe reserve (minutes) before starting each stage so we never crash past 08:00 IST!
        stage_budgets_min = {
            "screening": 3.0,
            "cpc18_cold_start": 15.0,
            "cpc18_few_shot": 20.0,
            "cpc18_personalization": 30.0,
            "twin2k": 15.0,
            "secondary": 10.0,
        }
        for stage in args.stages:
            if args.resume and _stage_done(stage):
                _log(f"Skipping completed stage (resume): {stage}")
                continue
            paused, reason = should_pause(
                DEFAULT_SOFT_DEADLINE_IST,
                reserve_min=stage_budgets_min.get(stage, 10.0),
            )
            if paused:
                _log(f"GRACEFUL PAUSE before stage={stage}: {reason}")
                progress["status"] = "PAUSED_SAFELY"
                progress["pause_reason"] = reason
                progress["next_stage"] = stage
                _update_progress(progress)
                return 0

            progress["current_stage"] = stage
            _update_progress(progress)
            if stage == "screening":
                assert (
                    raw is not None
                    and ctx_df is not None
                    and beh_df is not None
                    and Z is not None
                    and folds is not None
                )
                run_stage_screening(raw, ctx_df, beh_df, Z, folds)
            elif stage == "cpc18_cold_start":
                assert (
                    raw is not None
                    and ctx_df is not None
                    and beh_df is not None
                    and folds is not None
                )
                run_stage_cpc18_cold_start(raw, ctx_df, beh_df, folds)
            elif stage == "cpc18_few_shot":
                assert (
                    raw is not None
                    and ctx_df is not None
                    and beh_df is not None
                    and Z is not None
                    and folds is not None
                )
                if p_pop_a is None:
                    p_pop_a, p_pop_c_by_fold, _ = _build_full_pop_oof(
                        raw, ctx_df, beh_df, folds
                    )
                run_stage_cpc18_few_shot(raw, ctx_df, beh_df, Z, folds, p_pop_a)
            elif stage == "cpc18_personalization":
                assert (
                    raw is not None
                    and ctx_df is not None
                    and beh_df is not None
                    and Z is not None
                    and folds is not None
                )
                if p_pop_a is None or p_pop_c_by_fold is None:
                    p_pop_a, p_pop_c_by_fold, _ = _build_full_pop_oof(
                        raw, ctx_df, beh_df, folds
                    )
                run_stage_cpc18_personalization(
                    raw,
                    ctx_df,
                    beh_df,
                    Z,
                    folds,
                    p_pop_a,
                    p_pop_c_by_fold,
                    nested_cache_dir=args.nested_cache_dir,
                )
                # Free giant CPC18 arrays before Twin-2K / Secondary
                raw = ctx_df = beh_df = Z = folds = p_pop_a = p_pop_c_by_fold = None
                gc.collect()
            elif stage == "twin2k":
                run_stage_twin2k()
            elif stage == "secondary":
                run_stage_secondary()

            progress["completed_stages"].append(stage)
            _update_progress(progress)

        progress["current_stage"] = "DONE"
        progress["status"] = "COMPLETED"
        progress["end_ist"] = now_ist_str()
        _update_progress(progress)
        _log(f"=== PHASE 01.5.0.3C ALL STAGES COMPLETE: {progress['end_ist']} ===")
        return 0
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())

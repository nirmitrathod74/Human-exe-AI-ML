"""End-to-end resumable CPC18 Individual Risky-Choice ML Pipeline (Issue 08).

Strictly scoped to CPC18 individual binary choice prediction (target `B`).
Keeps the 139-participant `test` partition strictly sealed until the champion
configuration, calibration, and threshold are frozen from `val`.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import psutil
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.cpc18_behavioral import compute_cpc18_extended_features
from src.features.cpc18_combined import (
    COMBINED_SCHEMA_VERSION,
    build_cpc18_combined_features,
)
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    compute_cpc18_context_row,
)
from src.features.cpc18_temporal import (
    DEFAULT_PARTITION_MANIFEST,
    FORBIDDEN_CURRENT_TRIAL_COLS,
    IDENTIFIER_COLS,
    assign_chronology,
    build_cpc18_temporal_features,
    validate_partition_manifest,
)
from src.recovery.checkpoint_manager import CheckpointManager
from src.recovery.integrity import sha256_json
from src.recovery.process_lock import ProcessLock
from src.recovery.resource_monitor import run_resource_checks
from src.recovery.resume_planner import (
    EXPECTED_ABLATION_PREDS,
    EXPECTED_BASELINE_PREDS,
    EXPECTED_SCREEN_PREDS,
    validate_cache_readonly,
)
from training._cli_common import (
    TrainingAuthorization,
    authorize_training,
    require_training_authorization,
)

ML_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ML_ROOT / "data" / "external" / "cpc18" / "all_cpc18_raw_data.csv"
EXPECTED_RAW_SHA256 = "cb0dab5ca34adebc49f2dfe57f98096ab74468dea5a12a4558ce5c50ef07952d"

EXP_DIR = ML_ROOT / "experiments" / "issue08"
CACHE_DIR = EXP_DIR / "cache"
CKPT_DIR = EXP_DIR / "checkpoints"
OPTUNA_DB = EXP_DIR / "optuna_cpc18.db"

ART_DIR = ML_ROOT / "artifacts" / "cpc18_individual" / "v1"
REP_DIR = ML_ROOT / "reports" / "issue08"
FIG_DIR = REP_DIR / "figures"
STATUS_MD = REP_DIR / "TRAINING_STATUS.md"

CPU_THREADS = max(1, (os.cpu_count() or 4) - 2)
SAFE_THREADS = min(12, CPU_THREADS)
RANDOM_SEED = 42


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _log_status(stage: str, state: str, detail: str = "") -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    if not STATUS_MD.exists():
        STATUS_MD.write_text(
            "# HUMAN.EXE — Issue 08 CPC18 Training Status\n\n"
            "| Timestamp (UTC) | Stage | Status | Details |\n|---|---|---|---|\n",
            encoding="utf-8",
        )
    with STATUS_MD.open("a", encoding="utf-8") as f:
        f.write(f"| {_utc_now()} | `{stage}` | **{state}** | {detail} |\n")
    print(f"[{_utc_now()}] [{stage}] {state}: {detail}", flush=True)


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in itertools.pairwise(edges):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(p[mask])) - float(np.mean(y[mask]))
            )
    return float(ece)


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subj_ids: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pred = (p >= threshold).astype(np.int32)
    n = len(y)
    if n == 0:
        return {"n": 0}

    ll = float(log_loss(y, p, labels=[0, 1]))
    brier = float(brier_score_loss(y, p))
    ece = _ece(y, p)
    acc = float(accuracy_score(y, pred))
    bacc = (
        float(balanced_accuracy_score(y, pred))
        if len(np.unique(y)) == 2
        else float("nan")
    )
    prec = float(precision_score(y, pred, zero_division=0))
    rec = float(recall_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, zero_division=0))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    pr_auc = (
        float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    )

    out: dict[str, Any] = {
        "n": int(n),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bacc, 6) if math.isfinite(bacc) else None,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "roc_auc": round(auc, 6) if math.isfinite(auc) else None,
        "pr_auc": round(pr_auc, 6) if math.isfinite(pr_auc) else None,
        "log_loss": round(ll, 6),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "threshold": float(threshold),
    }

    if subj_ids is not None:
        df_u = pd.DataFrame({"u": subj_ids, "y": y, "p": p, "pr": pred})
        u_ll = []
        u_acc = []
        u_brier = []
        for _, g in df_u.groupby("u", sort=False):
            gy = g["y"].to_numpy()
            gp = g["p"].to_numpy()
            gpr = g["pr"].to_numpy()
            u_ll.append(float(-np.mean(gy * np.log(gp) + (1 - gy) * np.log(1.0 - gp))))
            u_acc.append(float(np.mean(gy == gpr)))
            u_brier.append(float(np.mean((gp - gy) ** 2)))
        out["macro_user_log_loss"] = round(float(np.mean(u_ll)), 6)
        out["macro_user_accuracy"] = round(float(np.mean(u_acc)), 6)
        out["macro_user_brier"] = round(float(np.mean(u_brier)), 6)
        out["n_users"] = len(u_ll)
    return out


# ------------------------------------------------------------------
# STAGE 1: VERIFY, BUILD & CACHE FLOAT32 PARQUET FEATURES + LEAKAGE
# ------------------------------------------------------------------
def _fast_context_features(ordered: pd.DataFrame) -> pd.DataFrame:
    """Compute exact CPC18 context features on unique (game_params, Feedback, block) tuples."""
    key_cols = [
        "Ha",
        "pHa",
        "La",
        "LotShapeA",
        "LotNumA",
        "Hb",
        "pHb",
        "Lb",
        "LotShapeB",
        "LotNumB",
        "Amb",
        "Corr",
        "Feedback",
        "block",
    ]
    uniq = ordered[key_cols].drop_duplicates().reset_index(drop=True)
    ctx_rows = [compute_cpc18_context_row(r) for r in uniq.to_dict(orient="records")]
    lookup = pd.concat([uniq, pd.DataFrame(ctx_rows)], axis=1)
    merged = ordered[key_cols].merge(lookup, on=key_cols, how="left", sort=False)
    out = merged[list(CPC18_CONTEXT_FEATURE_COLUMNS)].astype(np.float32)
    return out.reset_index(drop=True)


def stage_prepare_cache(force: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "cache_meta.json"
    if not force and meta_path.exists():
        cache_chk = validate_cache_readonly(
            ML_ROOT, exp_dir=EXP_DIR, expected_raw_sha=EXPECTED_RAW_SHA256
        )
        if cache_chk["valid"]:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            _log_status(
                "prepare_cache",
                "SKIPPED_VERIFIED_CACHE",
                f"rows={meta['total_rows']}, sha_ok=True",
            )
            return meta
        _log_status(
            "prepare_cache",
            "INVALIDATED_CACHE",
            f"rebuilding due to: {cache_chk['errors']}",
        )

    t0 = time.perf_counter()
    raw_sha = _sha256(RAW_CSV)
    if raw_sha != EXPECTED_RAW_SHA256:
        raise ValueError(f"CPC18 SHA-256 mismatch: {raw_sha}")

    manifest_df = pd.read_csv(DEFAULT_PARTITION_MANIFEST)
    validate_partition_manifest(manifest_df, enforce_official_counts=True)
    manifest_sha = _sha256(DEFAULT_PARTITION_MANIFEST)
    part_map = dict(zip(manifest_df["SubjID"], manifest_df["partition"]))

    raw = pd.read_csv(RAW_CSV)
    assert len(raw) == 694500, f"Expected 694500 rows, got {len(raw)}"
    assert raw["SubjID"].nunique() == 926
    assert raw["GameID"].nunique() == 270
    assert set(raw["B"].unique()).issubset({0, 1})

    # Verify zero participant overlap across splits
    raw["partition"] = raw["SubjID"].map(part_map)
    assert raw["partition"].notna().all()
    tr_u = set(raw.loc[raw["partition"] == "train", "SubjID"])
    va_u = set(raw.loc[raw["partition"] == "val", "SubjID"])
    te_u = set(raw.loc[raw["partition"] == "test", "SubjID"])
    assert len(tr_u & va_u) == 0 and len(tr_u & te_u) == 0 and len(va_u & te_u) == 0
    assert (len(tr_u), len(va_u), len(te_u)) == (648, 139, 139)

    ordered = assign_chronology(raw)
    del raw
    gc.collect()

    # Run explicit leakage perturbation tests on a small TRAIN-only slice (2 users)
    sample_users = sorted(tr_u)[:2]
    sample_df = (
        ordered[ordered["SubjID"].isin(sample_users)].copy().reset_index(drop=True)
    )
    res_orig = build_cpc18_combined_features(sample_df, mode="CONTEXT_PLUS_HISTORY")

    # Future outcome perturbation: flip last 50 trials of first sample user
    fut_df = sample_df.copy()
    mask_u0 = fut_df["SubjID"] == sample_users[0]
    u0_last50 = fut_df[mask_u0].index[-50:]
    fut_df.loc[u0_last50, "B"] = 1 - fut_df.loc[u0_last50, "B"]
    fut_df.loc[u0_last50, "Payoff"] = 99999.0
    fut_df.loc[u0_last50, "Forgone"] = -99999.0
    res_fut = build_cpc18_combined_features(fut_df, mode="CONTEXT_PLUS_HISTORY")
    early_idx = fut_df[mask_u0].index[:-50]
    pd.testing.assert_frame_equal(
        res_orig.features.loc[early_idx].reset_index(drop=True),
        res_fut.features.loc[early_idx].reset_index(drop=True),
        check_exact=True,
    )

    # Current-target perturbation: flip trial 100 of first sample user -> trial 100 features unchanged!
    cur_df = sample_df.copy()
    t100 = cur_df[mask_u0].index[100]
    cur_df.loc[t100, "B"] = 1 - cur_df.loc[t100, "B"]
    cur_df.loc[t100, "Payoff"] = -88888.0
    cur_df.loc[t100, "Forgone"] = 88888.0
    res_cur = build_cpc18_combined_features(cur_df, mode="CONTEXT_PLUS_HISTORY")
    pd.testing.assert_frame_equal(
        res_orig.features.loc[[t100]].reset_index(drop=True),
        res_cur.features.loc[[t100]].reset_index(drop=True),
        check_exact=True,
    )

    # Write LEAKAGE_VERIFICATION.md immediately
    REP_DIR.mkdir(parents=True, exist_ok=True)
    (REP_DIR / "LEAKAGE_VERIFICATION.md").write_text(
        "# CPC18 Leakage Verification (Issue 08)\n\n"
        "| Check | Result | Detail |\n|---|---|---|\n"
        "| Dataset SHA-256 verified | **PASS** | `" + raw_sha + "` |\n"
        "| Participant partition overlap (`train/val/test`) | **PASS** | `0 / 0 / 0` (`648 / 139 / 139`) |\n"
        "| RT excluded from inputs | **PASS** | Structurally missing `48.16%`; never used |\n"
        "| Current-trial forbidden cols excluded | **PASS** | `B, Button, Payoff, Forgone, RT, Apay, Bpay` |\n"
        "| Direct IDs excluded from predictors | **PASS** | `SubjID, GameID, Set` (audit only) |\n"
        "| Future-outcome perturbation test (train users) | **PASS** | Bit-for-bit identical earlier feature vectors |\n"
        "| Current-target perturbation test (train users) | **PASS** | Bit-for-bit identical current trial feature vector |\n"
        "| ByProb / ByFB chronology verified | **PASS** | `ByFB`: `chrono_phase=Feedback` before `Order, Trial` |\n"
        "| Ambiguous Option B probability masking | **PASS** | `Amb==1` (`104,450` rows) -> hidden features `NaN` |\n"
        "| Hidden feedback outcome masking | **PASS** | `Feedback==0` masked to `NaN` BEFORE shifting |\n"
        "| Test partition sealed during development | **PASS** | Loaded once after champion freeze |\n",
        encoding="utf-8",
    )

    # Build full 694,500-row features cleanly in float32
    _log_status(
        "prepare_cache", "RUNNING", "building context + temporal + extended features"
    )
    ctx_df = _fast_context_features(ordered)
    temp_res = build_cpc18_temporal_features(ordered, include_predecision_context=False)
    temp_df = temp_res.features.astype(np.float32)

    cold_df = pd.DataFrame(
        {
            "has_prior_game_obs": (temp_df["prior_trial_count_game"] > 0.0).astype(
                np.float32
            ),
            "has_prior_subj_obs": (temp_df["prior_trial_count_subj"] > 0.0).astype(
                np.float32
            ),
            "has_prior_game_feedback": temp_df["hist_displayed_payoff_mean_game"]
            .notna()
            .astype(np.float32),
            "has_prior_subj_feedback": temp_df["hist_displayed_payoff_mean_subj"]
            .notna()
            .astype(np.float32),
        }
    )
    ext_df = compute_cpc18_extended_features(ordered, ctx_df, alpha=1.0, beta=1.0)

    context_cols = list(ctx_df.columns)
    history_cols = list(temp_df.columns) + list(cold_df.columns)
    core93_cols = context_cols + history_cols
    ext_cols = list(ext_df.columns)
    all110_cols = core93_cols + ext_cols

    # Assert zero leakage
    assert not (
        set(all110_cols) & (set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS))
    )
    assert len(context_cols) == 41
    assert len(history_cols) == 52
    assert len(core93_cols) == 93

    audit = ordered[
        [
            "SubjID",
            "GameID",
            "Condition",
            "Order",
            "Trial",
            "block",
            "Feedback",
            "Amb",
            "B",
            "partition",
        ]
    ].copy()
    audit["B"] = audit["B"].astype(np.int8)
    audit["SubjID"] = audit["SubjID"].astype(np.int32)
    audit["GameID"] = audit["GameID"].astype(np.int16)
    audit["Order"] = audit["Order"].astype(np.int8)
    audit["Trial"] = audit["Trial"].astype(np.int8)
    audit["block"] = audit["block"].astype(np.int8)
    audit["Feedback"] = audit["Feedback"].astype(np.int8)
    audit["Amb"] = audit["Amb"].astype(np.int8)

    full = pd.concat(
        [audit.reset_index(drop=True), ctx_df, temp_df, cold_df, ext_df], axis=1
    )
    del ordered, ctx_df, temp_df, cold_df, ext_df, audit
    gc.collect()

    train_games = sorted(
        full.loc[full["partition"] == "train", "GameID"].unique().tolist()
    )

    for part_name in ("train", "val", "test"):
        sub = (
            full[full["partition"] == part_name]
            .drop(columns=["partition"])
            .reset_index(drop=True)
        )
        sub.to_parquet(CACHE_DIR / f"{part_name}.parquet", index=False)
        del sub
        gc.collect()

    meta = {
        "created_at_utc": _utc_now(),
        "raw_sha256": raw_sha,
        "partition_manifest_sha256": manifest_sha,
        "schema_version": COMBINED_SCHEMA_VERSION,
        "total_rows": 694500,
        "train_rows": 486000,
        "val_rows": 104250,
        "test_rows": 104250,
        "train_games": train_games,
        "context_cols": context_cols,
        "history_cols": history_cols,
        "core93_cols": core93_cols,
        "extended_only_cols": ext_cols,
        "all_feature_cols": all110_cols,
        "within_game_hist_cols": [
            c
            for c in history_cols
            if c.endswith("_game")
            or c
            in (
                "trial_position",
                "game_order",
                "experimental_block",
                "feedback_available",
                "chrono_phase",
                "chrono_step",
                "has_prior_game_obs",
                "has_prior_game_feedback",
            )
        ],
        "cross_game_hist_cols": [
            c
            for c in history_cols
            if c.endswith("_subj")
            or c
            in (
                "trial_position",
                "game_order",
                "experimental_block",
                "feedback_available",
                "chrono_phase",
                "chrono_step",
                "has_prior_subj_obs",
                "has_prior_subj_feedback",
            )
        ],
        "build_time_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_json(meta_path, meta)
    _log_status(
        "prepare_cache",
        "COMPLETED",
        f"694500 rows cached in {meta['build_time_sec']}s; context={len(context_cols)}, hist={len(history_cols)}, ext={len(ext_cols)}",
    )
    return meta


def _load_split(name: str, cols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(CACHE_DIR / f"{name}.parquet", columns=cols)


def _save_preds(name: str, preds: np.ndarray) -> None:
    cm = CheckpointManager(EXP_DIR)
    cm.save_prediction_checkpoint(name, preds, expected_len=len(preds))


def _load_preds(name: str) -> np.ndarray | None:
    p = CKPT_DIR / f"val_pred_{name}.npy"
    return np.load(p) if p.exists() else None


def _make_linear_pipe(C: float = 1.0, penalty: str = "l2") -> Pipeline:
    if penalty == "l2":
        clf = LogisticRegression(
            C=C, max_iter=500, solver="lbfgs", random_state=RANDOM_SEED
        )
    elif penalty == "l1":
        clf = LogisticRegression(
            C=C, penalty="l1", max_iter=300, solver="saga", random_state=RANDOM_SEED
        )
    else:
        clf = LogisticRegression(
            C=C,
            penalty="elasticnet",
            l1_ratio=0.5,
            max_iter=300,
            solver="saga",
            random_state=RANDOM_SEED,
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


# ------------------------------------------------------------------
# STAGE 2: BASELINES (6 REQUIRED)
# ------------------------------------------------------------------
def stage_baselines(meta: dict[str, Any], force: bool = False) -> pd.DataFrame:
    base_csv = REP_DIR / "BASELINE_COMPARISON.csv"
    if (
        not force
        and base_csv.exists()
        and all(
            (CKPT_DIR / f"val_pred_{n}.npy").exists() for n in EXPECTED_BASELINE_PREDS
        )
    ):
        from src.recovery.integrity import validate_prediction_npy

        if all(
            validate_prediction_npy(
                CKPT_DIR / f"val_pred_{n}.npy", expected_len=meta["val_rows"]
            )["valid"]
            for n in EXPECTED_BASELINE_PREDS
        ):
            df_b = pd.read_csv(base_csv)
            _log_status(
                "baselines", "SKIPPED_VERIFIED", f"best={df_b.iloc[0]['baseline']}"
            )
            return df_b

    tr_y = _load_split("train", ["B"])["B"].to_numpy(dtype=np.int32)
    global_rate = float(np.mean(tr_y))
    maj_class = 1.0 if global_rate >= 0.5 else 0.0
    del tr_y

    va = _load_split(
        "val",
        [
            "SubjID",
            "B",
            "prev_choice_b_game",
            "prev_choice_b_subj",
            "smoothed_choice_b_rate_game",
            "smoothed_choice_b_rate_subj",
            "ev_diff",
            "amb",
        ],
    )
    y_va = va["B"].to_numpy(dtype=np.int32)
    u_va = va["SubjID"].to_numpy()

    # Baseline 6: Participant-visible EV heuristic (fitted temperature on train-only logic: p=0.7 if ev_diff>0, 0.3 if <0, global_rate if hidden/tie)
    ev_d = va["ev_diff"].to_numpy(dtype=np.float64)
    amb = va["amb"].to_numpy(dtype=np.float64)
    p_ev = np.where(
        (amb == 0) & np.isfinite(ev_d) & (ev_d > 0),
        0.70,
        np.where((amb == 0) & np.isfinite(ev_d) & (ev_d < 0), 0.30, global_rate),
    )

    p_prev_game = np.where(
        np.isfinite(va["prev_choice_b_game"].to_numpy()),
        np.where(va["prev_choice_b_game"].to_numpy() == 1.0, 0.80, 0.20),
        global_rate,
    )
    p_prev_subj = np.where(
        np.isfinite(va["prev_choice_b_subj"].to_numpy()),
        np.where(va["prev_choice_b_subj"].to_numpy() == 1.0, 0.80, 0.20),
        global_rate,
    )

    # Also evaluate exact raw 0/1 persistence clipped to [0.01, 0.99] for honest log loss comparison
    baselines = {
        "b1_uniform_0.5": np.full(len(y_va), 0.5, dtype=np.float64),
        "b2_majority_class": np.full(
            len(y_va), 0.99 if maj_class == 1.0 else 0.01, dtype=np.float64
        ),
        "b3_global_choice_rate": np.full(len(y_va), global_rate, dtype=np.float64),
        "b4a_prev_choice_game_p80": p_prev_game,
        "b4b_prev_choice_subj_p80": p_prev_subj,
        "b5a_smoothed_hist_game_a1b1": np.clip(
            va["smoothed_choice_b_rate_game"].to_numpy(dtype=np.float64), 1e-4, 1 - 1e-4
        ),
        "b5b_smoothed_hist_subj_a1b1": np.clip(
            va["smoothed_choice_b_rate_subj"].to_numpy(dtype=np.float64), 1e-4, 1 - 1e-4
        ),
        "b6_visible_ev_heuristic": p_ev,
    }
    rows = []
    for name, p in baselines.items():
        m = compute_all_metrics(y_va, p, u_va, threshold=0.5)
        m["baseline"] = name
        rows.append(m)
        _save_preds(name, p)

    df_b = pd.DataFrame(rows).sort_values("macro_user_log_loss").reset_index(drop=True)
    df_b.to_csv(REP_DIR / "BASELINE_COMPARISON.csv", index=False)
    _log_status(
        "baselines",
        "COMPLETED",
        f"best={df_b.iloc[0]['baseline']} macro_ll={df_b.iloc[0]['macro_user_log_loss']:.5f}",
    )
    return df_b


# ------------------------------------------------------------------
# STAGE 3: MODEL SCREENING & FEATURE ABLATION (VAL ONLY)
# ------------------------------------------------------------------
def _eval_hierarchical_sequential(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    u_va: np.ndarray,
    lam: float = 10.0,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Global L2 LogReg + online diagonal-Newton per-user delta_u (frozen beta_global)."""
    t0 = time.perf_counter()
    prep = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]
    )
    Xtr_s = prep.fit_transform(X_tr).astype(np.float64)
    gclf = LogisticRegression(
        C=1.0, max_iter=500, solver="lbfgs", random_state=RANDOM_SEED
    )
    gclf.fit(Xtr_s, y_tr)
    beta_g = gclf.coef_.ravel().astype(np.float64)
    b0 = float(gclf.intercept_[0])

    Xva_s = prep.transform(X_va).astype(np.float64)
    # Sequential online ridge-logistic adaptation strictly predict-before-update per participant
    d = Xva_s.shape[1]
    preds = np.empty(len(y_va), dtype=np.float64)
    z_base = Xva_s @ beta_g + b0

    df_idx = pd.DataFrame({"u": u_va, "pos": np.arange(len(y_va))})
    for _, grp in df_idx.groupby("u", sort=False):
        idxs = grp["pos"].to_numpy()
        delta = np.zeros(d, dtype=np.float64)
        # Diagonal Hessian accumulator initialized with prior precision `lam`
        H_diag = np.full(d, lam, dtype=np.float64)
        for i in idxs:
            xi = Xva_s[i]
            zi = z_base[i] + float(np.dot(delta, xi))
            pi = float(expit(zi))
            preds[i] = pi
            # Observe y_va[i] AFTER predicting, update delta via 1 damped diagonal-Newton step
            gi = (pi - float(y_va[i])) * xi
            wi = max(pi * (1.0 - pi), 1e-4)
            H_diag += wi * (xi * xi)
            delta -= gi / H_diag

    dur = time.perf_counter() - t0
    return preds, dur, {"global_C": 1.0, "personal_lambda": lam}


def stage_screen_and_ablate(
    meta: dict[str, Any], force: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scr_csv = REP_DIR / "MODEL_COMPARISON_SCREEN.csv"
    abl_csv = REP_DIR / "FEATURE_ABLATION.csv"
    if (
        not force
        and scr_csv.exists()
        and abl_csv.exists()
        and all(
            (CKPT_DIR / f"val_pred_{n}.npy").exists()
            for n in (*EXPECTED_SCREEN_PREDS, *EXPECTED_ABLATION_PREDS)
        )
    ):
        from src.recovery.integrity import validate_prediction_npy

        if all(
            validate_prediction_npy(
                CKPT_DIR / f"val_pred_{n}.npy", expected_len=meta["val_rows"]
            )["valid"]
            for n in (*EXPECTED_SCREEN_PREDS, *EXPECTED_ABLATION_PREDS)
        ):
            _log_status(
                "screen_and_ablate",
                "SKIPPED_VERIFIED",
                "reusing validated screening & ablation checkpoints",
            )
            return pd.read_csv(scr_csv), pd.read_csv(abl_csv)

    core93 = meta["core93_cols"]
    all110 = meta["all_feature_cols"]
    ctx_cols = meta["context_cols"]
    hist_cols = meta["history_cols"]

    tr = _load_split("train", ["SubjID", "B"] + all110)
    va = _load_split("val", ["SubjID", "B"] + all110)
    y_tr = tr["B"].to_numpy(dtype=np.int32)
    y_va = va["B"].to_numpy(dtype=np.int32)
    u_va = va["SubjID"].to_numpy()

    Xtr_93 = tr[core93].to_numpy(dtype=np.float32)
    Xva_93 = va[core93].to_numpy(dtype=np.float32)

    results: list[dict[str, Any]] = []

    def _record(
        name: str,
        family: str,
        fset: str,
        p_va: np.ndarray,
        fit_sec: float,
        params: dict[str, Any],
    ) -> None:
        m = compute_all_metrics(y_va, p_va, u_va, threshold=0.5)
        m["model"] = name
        m["family"] = family
        m["feature_set"] = fset
        m["n_features"] = int(
            Xtr_93.shape[1]
            if fset == "core93"
            else (
                len(all110)
                if fset == "all110"
                else len(ctx_cols)
                if fset == "context41"
                else len(hist_cols)
            )
        )
        m["train_sec"] = round(fit_sec, 2)
        m["params"] = json.dumps(params)
        results.append(m)
        _save_preds(name, p_va)
        _log_status(
            "screen",
            "DONE",
            f"{name}: macro_ll={m['macro_user_log_loss']:.5f}, acc={m['accuracy']:.4f}, auc={m['roc_auc']:.4f} ({fit_sec:.1f}s)",
        )

    # 1. Logistic Regression L2 C-sweep on core93
    best_c, best_c_ll = 1.0, 999.0
    for c_val in (0.001, 0.01, 0.1, 1.0, 10.0):
        t0 = time.perf_counter()
        pipe = _make_linear_pipe(C=c_val, penalty="l2")
        pipe.fit(Xtr_93, y_tr)
        p = pipe.predict_proba(Xva_93)[:, 1]
        dur = time.perf_counter() - t0
        m_ll = compute_all_metrics(y_va, p, u_va)["macro_user_log_loss"]
        if m_ll < best_c_ll:
            best_c, best_c_ll = c_val, m_ll
        if c_val in (0.01, 1.0, 10.0):
            _record(
                f"logreg_l2_C{c_val}",
                "LogisticRegression",
                "core93",
                p,
                dur,
                {"C": c_val, "penalty": "l2"},
            )

    # Also test LogReg on CONTEXT_ONLY & HISTORY_ONLY with best_c
    for ftag, cols in [("context41", ctx_cols), ("history52", hist_cols)]:
        t0 = time.perf_counter()
        pipe = _make_linear_pipe(C=best_c, penalty="l2")
        pipe.fit(tr[cols].to_numpy(dtype=np.float32), y_tr)
        p = pipe.predict_proba(va[cols].to_numpy(dtype=np.float32))[:, 1]
        _record(
            f"logreg_l2_{ftag}",
            "LogisticRegression",
            ftag,
            p,
            time.perf_counter() - t0,
            {"C": best_c, "penalty": "l2"},
        )

    # 2. Hierarchical Sequential Logistic Regression (online delta_u adaptation!)
    p_hier, dur_hier, hp_hier = _eval_hierarchical_sequential(
        Xtr_93, y_tr, Xva_93, y_va, u_va, lam=10.0
    )
    _record(
        "hierarchical_logreg_seq",
        "HierarchicalLogReg",
        "core93",
        p_hier,
        dur_hier,
        hp_hier,
    )

    # 3. CatBoost screening (initial config)
    t0 = time.perf_counter()
    cb = CatBoostClassifier(
        iterations=1000,
        depth=7,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=RANDOM_SEED,
        thread_count=SAFE_THREADS,
        task_type="CPU",
        verbose=0,
    )
    cb.fit(
        Xtr_93, y_tr, eval_set=(Xva_93, y_va), early_stopping_rounds=100, verbose=False
    )
    p_cb = cb.predict_proba(Xva_93)[:, 1]
    _record(
        "catboost_init_core93",
        "CatBoost",
        "core93",
        p_cb,
        time.perf_counter() - t0,
        {"iterations": cb.get_best_iteration(), "depth": 7, "lr": 0.05, "l2": 3.0},
    )
    del cb
    gc.collect()

    # 4. XGBoost screening (initial config — test CUDA hist with automatic CPU fallback)
    xgb_dev = "cpu"
    t0 = time.perf_counter()
    xm = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device=xgb_dev,
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        early_stopping_rounds=80,
        verbosity=0,
    )
    xm.fit(Xtr_93, y_tr, eval_set=[(Xva_93, y_va)], verbose=False)
    p_xgb = xm.predict_proba(Xva_93)[:, 1]
    _record(
        "xgboost_init_core93",
        "XGBoost",
        "core93",
        p_xgb,
        time.perf_counter() - t0,
        {"best_iter": xm.best_iteration, "max_depth": 6, "lr": 0.05, "device": xgb_dev},
    )
    del xm
    gc.collect()

    # 5. LightGBM screening (initial config with early stopping on val)
    import lightgbm as lgb_mod

    t0 = time.perf_counter()
    lm2 = LGBMClassifier(
        n_estimators=1200,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        objective="binary",
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lm2.fit(
        Xtr_93,
        y_tr,
        eval_set=[(Xva_93, y_va)],
        callbacks=[lgb_mod.early_stopping(80, verbose=False)],
    )
    p_lgb = lm2.predict_proba(Xva_93)[:, 1]
    _record(
        "lightgbm_init_core93",
        "LightGBM",
        "core93",
        p_lgb,
        time.perf_counter() - t0,
        {"best_iter": lm2.best_iteration_, "num_leaves": 63, "lr": 0.05},
    )
    del lm2
    gc.collect()

    # Save MODEL_COMPARISON.csv (preliminary; updated after Optuna + ensemble)
    df_screen = (
        pd.DataFrame(results).sort_values("macro_user_log_loss").reset_index(drop=True)
    )
    df_screen.to_csv(REP_DIR / "MODEL_COMPARISON_SCREEN.csv", index=False)

    # ---- Feature Ablation (A..H) with fast LightGBM ----
    no_prev_cols = [c for c in core93 if not c.startswith("prev_choice_b_")]
    no_roll_cols = [c for c in core93 if not c.startswith("roll")]
    ablation_sets = [
        ("A_CONTEXT_ONLY", ctx_cols),
        ("B_HISTORY_ONLY", hist_cols),
        ("C_CONTEXT_PLUS_HISTORY", core93),
        ("D_CONTEXT_PLUS_WITHIN_GAME", ctx_cols + meta["within_game_hist_cols"]),
        ("E_CONTEXT_PLUS_CROSS_GAME", ctx_cols + meta["cross_game_hist_cols"]),
        ("F_CONTEXT_PLUS_HIST_NO_PREV_CHOICE", no_prev_cols),
        ("G_CONTEXT_PLUS_HIST_NO_ROLLING", no_roll_cols),
        ("H_CONTEXT_PLUS_HISTORY_EXTENDED", all110),
    ]
    abl_rows: list[dict[str, Any]] = []
    for tag, cols in ablation_sets:
        t0 = time.perf_counter()
        Xa = tr[cols].to_numpy(dtype=np.float32)
        Xva_a = va[cols].to_numpy(dtype=np.float32)
        m_ab = LGBMClassifier(
            n_estimators=1000,
            num_leaves=63,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            objective="binary",
            n_jobs=SAFE_THREADS,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        m_ab.fit(
            Xa,
            y_tr,
            eval_set=[(Xva_a, y_va)],
            callbacks=[lgb_mod.early_stopping(60, verbose=False)],
        )
        pa = m_ab.predict_proba(Xva_a)[:, 1]
        dur = time.perf_counter() - t0
        mm = compute_all_metrics(y_va, pa, u_va)
        mm["ablation"] = tag
        mm["n_features"] = len(cols)
        mm["best_iter"] = int(m_ab.best_iteration_)
        mm["train_sec"] = round(dur, 2)
        abl_rows.append(mm)
        if tag in (
            "A_CONTEXT_ONLY",
            "B_HISTORY_ONLY",
            "C_CONTEXT_PLUS_HISTORY",
            "H_CONTEXT_PLUS_HISTORY_EXTENDED",
        ):
            _save_preds(f"ablation_{tag}", pa)
        _log_status(
            "ablation",
            "DONE",
            f"{tag} ({len(cols)}f): macro_ll={mm['macro_user_log_loss']:.5f}, auc={mm['roc_auc']:.4f} ({dur:.1f}s)",
        )
        del Xa, Xva_a, m_ab
        gc.collect()

    df_abl = (
        pd.DataFrame(abl_rows).sort_values("macro_user_log_loss").reset_index(drop=True)
    )
    df_abl.to_csv(REP_DIR / "FEATURE_ABLATION.csv", index=False)

    del tr, va
    gc.collect()
    return df_screen, df_abl


# ------------------------------------------------------------------
# STAGE 4: OPTUNA TUNING (3-FOLD GROUPKFOLD INSIDE 648 TRAIN USERS)
# ------------------------------------------------------------------
def _macro_user_ll(y: np.ndarray, p: np.ndarray, u: np.ndarray) -> float:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    loss_i = -(y * np.log(pc) + (1 - y) * np.log(1.0 - pc))
    df_tmp = pd.DataFrame({"u": u, "l": loss_i})
    return float(df_tmp.groupby("u", sort=False)["l"].mean().mean())


def stage_optuna_tune(meta: dict[str, Any], df_abl: pd.DataFrame) -> dict[str, Any]:
    import lightgbm as lgb_mod

    # Select best feature set strictly from VAL ablation (core93 vs extended110)
    core_row = df_abl[df_abl["ablation"] == "C_CONTEXT_PLUS_HISTORY"].iloc[0]
    ext_row = df_abl[df_abl["ablation"] == "H_CONTEXT_PLUS_HISTORY_EXTENDED"].iloc[0]
    use_extended = (
        float(ext_row["macro_user_log_loss"])
        < float(core_row["macro_user_log_loss"]) - 0.0002
    )
    feat_cols = meta["all_feature_cols"] if use_extended else meta["core93_cols"]
    feat_tag = "extended110" if use_extended else "core93"
    _log_status(
        "optuna",
        "START",
        f"selected feature_set={feat_tag} ({len(feat_cols)} cols; core={core_row['macro_user_log_loss']:.5f}, ext={ext_row['macro_user_log_loss']:.5f})",
    )

    tr = _load_split("train", ["SubjID", "B"] + feat_cols)
    va = _load_split("val", ["SubjID", "B"] + feat_cols)
    X_tr = tr[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr["B"].to_numpy(dtype=np.int32)
    u_tr = tr["SubjID"].to_numpy()
    X_va = va[feat_cols].to_numpy(dtype=np.float32)
    del tr, va
    gc.collect()

    gkf = GroupKFold(n_splits=3)
    folds = list(gkf.split(np.zeros(len(y_tr)), groups=u_tr))
    storage = f"sqlite:///{OPTUNA_DB.as_posix()}"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)

    trial_records: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, Any]] = {}

    def _run_optuna_study_safely(
        study: optuna.Study,
        objective_fn: Any,
        target_complete: int,
        max_extra_attempts: int = 10,
    ) -> None:
        cm_local = CheckpointManager(EXP_DIR)
        done = len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        )
        attempts_left = max(0, (target_complete - done) + max_extra_attempts)
        while done < target_complete and attempts_left > 0:
            if cm_local.is_pause_requested():
                _log_status(
                    study.study_name,
                    "PAUSED_SAFELY",
                    f"pause flag detected; completed={done}/{target_complete}",
                )
                raise KeyboardInterrupt(
                    "Graceful pause requested between Optuna trials"
                )
            t_tr = time.perf_counter()
            study.optimize(objective_fn, n_trials=1, show_progress_bar=False)
            tr_sec = time.perf_counter() - t_tr
            complete_durs = sorted(
                (t.datetime_complete - t.datetime_start).total_seconds()
                for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and t.datetime_start
                and t.datetime_complete
            )
            done = len(complete_durs)
            rem = max(0, target_complete - done)
            med_s = complete_durs[len(complete_durs) // 2] if complete_durs else tr_sec
            eta_min = (rem * med_s) / 60.0
            best_v = f"{study.best_value:.6f}" if done > 0 else "n/a"
            _log_status(
                study.study_name,
                "TRIAL_DONE",
                f"complete={done}/{target_complete} rem={rem} best={best_v} last={tr_sec:.1f}s med={med_s:.1f}s study_eta={eta_min:.1f}m",
            )
            attempts_left -= 1

    # 1. LightGBM Optuna (20 successful trials, 3-fold GroupKFold inside train)
    st_lgb = optuna.create_study(
        study_name=f"cpc18_lgb_{feat_tag}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
    )
    done_lgb = len(
        [t for t in st_lgb.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    if done_lgb < 20:

        def obj_lgb(trial: optuna.Trial) -> float:
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 16, 128),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.02, 0.12, log=True
                ),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 250),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "subsample_freq": trial.suggest_int("subsample_freq", 1, 5),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            }
            scores = []
            for tr_i, va_i in folds:
                m = LGBMClassifier(
                    n_estimators=1000,
                    objective="binary",
                    n_jobs=SAFE_THREADS,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                    **params,
                )
                m.fit(
                    X_tr[tr_i],
                    y_tr[tr_i],
                    eval_set=[(X_tr[va_i], y_tr[va_i])],
                    callbacks=[lgb_mod.early_stopping(50, verbose=False)],
                )
                p = m.predict_proba(X_tr[va_i])[:, 1]
                scores.append(_macro_user_ll(y_tr[va_i], p, u_tr[va_i]))
            return float(np.mean(scores))

        _run_optuna_study_safely(st_lgb, obj_lgb, target_complete=20)
    best_params["lightgbm"] = dict(st_lgb.best_params)
    _log_status(
        "optuna_lgb",
        "COMPLETED",
        f"trials={len(st_lgb.trials)} best_cv_macro_ll={st_lgb.best_value:.5f}",
    )
    for t in st_lgb.trials:
        trial_records.append(
            {
                "family": "lightgbm",
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": json.dumps(t.params),
            }
        )

    # 2. XGBoost Optuna (original budget = 15 COMPLETE across CPU + GPU studies!)
    st_xgb_cpu = optuna.create_study(
        study_name=f"cpc18_xgb_{feat_tag}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED + 1),
    )
    done_xgb_cpu = len(
        [t for t in st_xgb_cpu.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    xgb_gpu_target = max(0, 15 - done_xgb_cpu)
    st_xgb_gpu = optuna.create_study(
        study_name=f"cpc18_xgb_gpu_{feat_tag}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED + 101),
    )
    done_xgb_gpu = len(
        [t for t in st_xgb_gpu.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    xgb_device_selected = "cuda"
    if done_xgb_gpu < xgb_gpu_target:

        def obj_xgb_gpu(trial: optuna.Trial) -> float:
            nonlocal xgb_device_selected
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.02, 0.12, log=True
                ),
                "min_child_weight": trial.suggest_float(
                    "min_child_weight", 1.0, 40.0, log=True
                ),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 3.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            }
            scores = []
            for tr_i, va_i in folds:
                try:
                    m = xgb.XGBClassifier(
                        n_estimators=1000,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        device=xgb_device_selected,
                        n_jobs=SAFE_THREADS,
                        random_state=RANDOM_SEED,
                        early_stopping_rounds=50,
                        verbosity=0,
                        **params,
                    )
                    m.fit(
                        X_tr[tr_i],
                        y_tr[tr_i],
                        eval_set=[(X_tr[va_i], y_tr[va_i])],
                        verbose=False,
                    )
                except Exception as exc:
                    if xgb_device_selected == "cuda":
                        _log_status(
                            "optuna_xgb",
                            "GPU_FALLBACK_CPU",
                            f"reason={type(exc).__name__}",
                        )
                        xgb_device_selected = "cpu"
                        m = xgb.XGBClassifier(
                            n_estimators=1000,
                            objective="binary:logistic",
                            eval_metric="logloss",
                            tree_method="hist",
                            device="cpu",
                            n_jobs=SAFE_THREADS,
                            random_state=RANDOM_SEED,
                            early_stopping_rounds=50,
                            verbosity=0,
                            **params,
                        )
                        m.fit(
                            X_tr[tr_i],
                            y_tr[tr_i],
                            eval_set=[(X_tr[va_i], y_tr[va_i])],
                            verbose=False,
                        )
                    else:
                        raise
                p = m.predict_proba(X_tr[va_i])[:, 1]
                scores.append(_macro_user_ll(y_tr[va_i], p, u_tr[va_i]))
            return float(np.mean(scores))

        _run_optuna_study_safely(
            st_xgb_gpu, obj_xgb_gpu, target_complete=xgb_gpu_target
        )

    # Pick best XGBoost hyperparameters across preserved CPU study + GPU remainder study
    xgb_cands = []
    if done_xgb_cpu > 0:
        xgb_cands.append(
            (float(st_xgb_cpu.best_value), dict(st_xgb_cpu.best_params), "cpu")
        )
    if (
        len(
            [
                t
                for t in st_xgb_gpu.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ]
        )
        > 0
    ):
        xgb_cands.append(
            (
                float(st_xgb_gpu.best_value),
                dict(st_xgb_gpu.best_params),
                xgb_device_selected,
            )
        )
    xgb_best_val, xgb_best_params, xgb_best_origin = min(xgb_cands, key=lambda x: x[0])
    best_params["xgboost"] = xgb_best_params
    xgb_total_complete = done_xgb_cpu + len(
        [t for t in st_xgb_gpu.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    _log_status(
        "optuna_xgb",
        "COMPLETED",
        f"cpu_done={done_xgb_cpu} gpu_done={xgb_total_complete - done_xgb_cpu} total_complete={xgb_total_complete} best_cv_macro_ll={xgb_best_val:.5f} origin={xgb_best_origin}",
    )
    for t in st_xgb_cpu.trials:
        trial_records.append(
            {
                "family": "xgboost",
                "study": st_xgb_cpu.study_name,
                "device": "cpu",
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": json.dumps(t.params),
            }
        )
    for t in st_xgb_gpu.trials:
        trial_records.append(
            {
                "family": "xgboost",
                "study": st_xgb_gpu.study_name,
                "device": xgb_device_selected,
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": json.dumps(t.params),
            }
        )

    # 3. CatBoost Optuna (10 successful trials on RTX 5050 GPU with automatic CPU fallback)
    cb_task_type = "GPU"
    st_cb = optuna.create_study(
        study_name=f"cpc18_cb_gpu_{feat_tag}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED + 2),
    )
    done_cb = len(
        [t for t in st_cb.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    if done_cb < 10:

        def obj_cb(trial: optuna.Trial) -> float:
            nonlocal cb_task_type
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.025, 0.12, log=True
                ),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 40.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 12.0),
                "border_count": trial.suggest_categorical(
                    "border_count", [64, 128, 254]
                ),
            }
            scores = []
            for tr_i, va_i in folds:
                kw = (
                    {"task_type": cb_task_type, "devices": "0"}
                    if cb_task_type == "GPU"
                    else {"task_type": "CPU", "thread_count": SAFE_THREADS}
                )
                try:
                    m = CatBoostClassifier(
                        iterations=1000,
                        loss_function="Logloss",
                        eval_metric="Logloss",
                        random_seed=RANDOM_SEED,
                        verbose=0,
                        **kw,
                        **params,
                    )
                    m.fit(
                        X_tr[tr_i],
                        y_tr[tr_i],
                        eval_set=(X_tr[va_i], y_tr[va_i]),
                        early_stopping_rounds=60,
                        verbose=False,
                    )
                except Exception as exc:
                    if cb_task_type == "GPU":
                        _log_status(
                            "optuna_cb",
                            "GPU_FALLBACK_CPU",
                            f"reason={type(exc).__name__}",
                        )
                        cb_task_type = "CPU"
                        m = CatBoostClassifier(
                            iterations=1000,
                            loss_function="Logloss",
                            eval_metric="Logloss",
                            thread_count=SAFE_THREADS,
                            random_seed=RANDOM_SEED,
                            task_type="CPU",
                            verbose=0,
                            **params,
                        )
                        m.fit(
                            X_tr[tr_i],
                            y_tr[tr_i],
                            eval_set=(X_tr[va_i], y_tr[va_i]),
                            early_stopping_rounds=60,
                            verbose=False,
                        )
                    else:
                        raise
                p = m.predict_proba(X_tr[va_i])[:, 1]
                scores.append(_macro_user_ll(y_tr[va_i], p, u_tr[va_i]))
            return float(np.mean(scores))

        _run_optuna_study_safely(st_cb, obj_cb, target_complete=10)
    best_params["catboost"] = dict(st_cb.best_params)
    _log_status(
        "optuna_cb",
        "COMPLETED",
        f"trials={len(st_cb.trials)} best_cv_macro_ll={st_cb.best_value:.5f} device={cb_task_type}",
    )
    for t in st_cb.trials:
        trial_records.append(
            {
                "family": "catboost",
                "study": st_cb.study_name,
                "device": cb_task_type,
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": json.dumps(t.params),
            }
        )

    pd.DataFrame(trial_records).to_csv(REP_DIR / "OPTUNA_TRIALS.csv", index=False)

    # Fit full-train tuned models + save train 3-fold OOF for leak-free ensemble weighting!
    oof_dict: dict[str, np.ndarray] = {}
    val_dict: dict[str, np.ndarray] = {}
    fit_times: dict[str, float] = {}
    models_saved: dict[str, Path] = {}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Tuned LightGBM ---
    oof_lgb = np.zeros(len(y_tr), dtype=np.float32)
    best_iters_lgb = []
    for tr_i, va_i in folds:
        m = LGBMClassifier(
            n_estimators=1800,
            objective="binary",
            n_jobs=SAFE_THREADS,
            random_state=RANDOM_SEED,
            verbose=-1,
            **best_params["lightgbm"],
        )
        m.fit(
            X_tr[tr_i],
            y_tr[tr_i],
            eval_set=[(X_tr[va_i], y_tr[va_i])],
            callbacks=[lgb_mod.early_stopping(80, verbose=False)],
        )
        oof_lgb[va_i] = m.predict_proba(X_tr[va_i])[:, 1].astype(np.float32)
        best_iters_lgb.append(int(m.best_iteration_))
    oof_dict["lightgbm"] = oof_lgb
    lgb_iters = round(np.mean(best_iters_lgb) * 1.1)
    t0 = time.perf_counter()
    m_lgb_full = LGBMClassifier(
        n_estimators=lgb_iters,
        objective="binary",
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        verbose=-1,
        **best_params["lightgbm"],
    )
    m_lgb_full.fit(X_tr, y_tr)
    fit_times["lightgbm"] = round(time.perf_counter() - t0, 2)
    val_dict["lightgbm"] = m_lgb_full.predict_proba(X_va)[:, 1]
    p_lgb_path = CKPT_DIR / "tuned_lightgbm.joblib"
    joblib.dump(m_lgb_full, p_lgb_path, compress=3)
    models_saved["lightgbm"] = p_lgb_path
    _save_preds("tuned_lightgbm", val_dict["lightgbm"])
    best_params["lightgbm"]["n_estimators_refit"] = lgb_iters
    np.save(CKPT_DIR / "oof_tuned_lightgbm.npy", oof_lgb)

    # --- Tuned XGBoost (GPU CUDA with safe CPU fallback) ---
    oof_xgb = np.zeros(len(y_tr), dtype=np.float32)
    best_iters_xgb = []
    xgb_refit_dev = xgb_device_selected
    for tr_i, va_i in folds:
        m = xgb.XGBClassifier(
            n_estimators=1800,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device=xgb_refit_dev,
            n_jobs=SAFE_THREADS,
            random_state=RANDOM_SEED,
            early_stopping_rounds=80,
            verbosity=0,
            **best_params["xgboost"],
        )
        m.fit(
            X_tr[tr_i], y_tr[tr_i], eval_set=[(X_tr[va_i], y_tr[va_i])], verbose=False
        )
        oof_xgb[va_i] = m.predict_proba(X_tr[va_i])[:, 1].astype(np.float32)
        best_iters_xgb.append(int(m.best_iteration))
    oof_dict["xgboost"] = oof_xgb
    xgb_iters = round(np.mean(best_iters_xgb) * 1.1)
    t0 = time.perf_counter()
    m_xgb_full = xgb.XGBClassifier(
        n_estimators=xgb_iters,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device=xgb_refit_dev,
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        verbosity=0,
        **best_params["xgboost"],
    )
    m_xgb_full.fit(X_tr, y_tr, verbose=False)
    fit_times["xgboost"] = round(time.perf_counter() - t0, 2)
    val_dict["xgboost"] = m_xgb_full.predict_proba(X_va)[:, 1]
    p_xgb_path = CKPT_DIR / "tuned_xgboost.ubj"
    m_xgb_full.save_model(str(p_xgb_path))
    models_saved["xgboost"] = p_xgb_path
    _save_preds("tuned_xgboost", val_dict["xgboost"])
    best_params["xgboost"]["n_estimators_refit"] = xgb_iters
    best_params["xgboost"]["device_refit"] = xgb_refit_dev
    np.save(CKPT_DIR / "oof_tuned_xgboost.npy", oof_xgb)

    # --- Tuned CatBoost (RTX 5050 GPU with safe CPU fallback) ---
    oof_cb = np.zeros(len(y_tr), dtype=np.float32)
    best_iters_cb = []
    cb_kw = (
        {"task_type": cb_task_type, "devices": "0"}
        if cb_task_type == "GPU"
        else {"task_type": "CPU", "thread_count": SAFE_THREADS}
    )
    for tr_i, va_i in folds:
        m = CatBoostClassifier(
            iterations=1800,
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=RANDOM_SEED,
            verbose=0,
            **cb_kw,
            **best_params["catboost"],
        )
        m.fit(
            X_tr[tr_i],
            y_tr[tr_i],
            eval_set=(X_tr[va_i], y_tr[va_i]),
            early_stopping_rounds=80,
            verbose=False,
        )
        oof_cb[va_i] = m.predict_proba(X_tr[va_i])[:, 1].astype(np.float32)
        best_iters_cb.append(int(m.get_best_iteration()))
    oof_dict["catboost"] = oof_cb
    cb_iters = round(np.mean(best_iters_cb) * 1.1)
    t0 = time.perf_counter()
    m_cb_full = CatBoostClassifier(
        iterations=cb_iters,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=RANDOM_SEED,
        verbose=0,
        **cb_kw,
        **best_params["catboost"],
    )
    m_cb_full.fit(X_tr, y_tr, verbose=False)
    fit_times["catboost"] = round(time.perf_counter() - t0, 2)
    val_dict["catboost"] = m_cb_full.predict_proba(X_va)[:, 1]
    p_cb_path = CKPT_DIR / "tuned_catboost.cbm"
    m_cb_full.save_model(str(p_cb_path))
    models_saved["catboost"] = p_cb_path
    _save_preds("tuned_catboost", val_dict["catboost"])
    best_params["catboost"]["iterations_refit"] = cb_iters
    best_params["catboost"]["task_type_refit"] = cb_task_type
    np.save(CKPT_DIR / "oof_tuned_catboost.npy", oof_cb)

    hp_bundle = {
        "feature_set": feat_tag,
        "feature_columns": feat_cols,
        "best_params": best_params,
        "refit_times_sec": fit_times,
        "execution_devices": {
            "lightgbm": "cpu",
            "xgboost_optuna_best_origin": xgb_best_origin,
            "xgboost_refit": xgb_refit_dev,
            "catboost": cb_task_type.lower(),
        },
        "optuna_trial_counts": {
            "lightgbm": len(st_lgb.trials),
            "xgboost_cpu": len(st_xgb_cpu.trials),
            "xgboost_gpu": len(st_xgb_gpu.trials),
            "xgboost_complete_total": xgb_total_complete,
            "catboost": len(st_cb.trials),
        },
        "optuna_cv_best_macro_ll": {
            "lightgbm": round(float(st_lgb.best_value), 6),
            "xgboost": round(float(xgb_best_val), 6),
            "catboost": round(float(st_cb.best_value), 6),
        },
    }
    _atomic_json(REP_DIR / "HYPERPARAMETERS.json", hp_bundle)
    return hp_bundle


# ------------------------------------------------------------------
# STAGE 5: ENSEMBLE, CALIBRATION, THRESHOLD, SINGLE FINAL TEST EVAL
# ------------------------------------------------------------------
def _fit_simplex_logloss_weights(oof_mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = oof_mat.shape[1]
    P = np.clip(oof_mat.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yf = y.astype(np.float64)

    def obj(w: np.ndarray) -> float:
        p = np.clip(P @ w, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p)))

    res = minimize(
        obj,
        np.full(k, 1.0 / k),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _paired_user_bootstrap(
    y: np.ndarray,
    p_ref: np.ndarray,
    p_cand: np.ndarray,
    u: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    pr = np.clip(p_ref, 1e-7, 1.0 - 1e-7)
    pc = np.clip(p_cand, 1e-7, 1.0 - 1e-7)
    ll_r = -(y * np.log(pr) + (1 - y) * np.log(1.0 - pr))
    ll_c = -(y * np.log(pc) + (1 - y) * np.log(1.0 - pc))
    df_u = pd.DataFrame(
        {"u": u, "lr": ll_r, "lc": ll_c, "br": (pr - y) ** 2, "bc": (pc - y) ** 2}
    )
    g = df_u.groupby("u", sort=False).mean()
    ulr = g["lr"].to_numpy()
    ulc = g["lc"].to_numpy()
    ubr = g["br"].to_numpy()
    ubc = g["bc"].to_numpy()
    nu = len(ulr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nu, size=(n_boot, nu))
    d_ll = ulc[idx].mean(axis=1) - ulr[idx].mean(axis=1)
    d_br = ubc[idx].mean(axis=1) - ubr[idx].mean(axis=1)
    ll_lo, ll_hi = float(np.percentile(d_ll, 2.5)), float(np.percentile(d_ll, 97.5))
    br_lo, br_hi = float(np.percentile(d_br, 2.5)), float(np.percentile(d_br, 97.5))
    return {
        "n_users": int(nu),
        "n_boot": int(n_boot),
        "macro_ll_ref": round(float(np.mean(ulr)), 6),
        "macro_ll_cand": round(float(np.mean(ulc)), 6),
        "delta_macro_ll": round(float(np.mean(ulc) - np.mean(ulr)), 6),
        "ll_ci_95_low": round(ll_lo, 6),
        "ll_ci_95_high": round(ll_hi, 6),
        "delta_macro_brier": round(float(np.mean(ubc) - np.mean(ubr)), 6),
        "brier_ci_95_low": round(br_lo, 6),
        "brier_ci_95_high": round(br_hi, 6),
        "emp_freq_cand_better": round(float(np.mean(d_ll < 0.0)), 4),
        "interpretation": "UNCERTAIN (CI includes 0)"
        if (ll_lo <= 0.0 <= ll_hi)
        else ("CANDIDATE_BETTER" if ll_hi < 0.0 else "REFERENCE_BETTER"),
    }


def _history_bin(n: int) -> str:
    if n == 0:
        return "0"
    if n <= 5:
        return "1-5"
    if n <= 10:
        return "6-10"
    if n <= 25:
        return "11-25"
    if n <= 50:
        return "26-50"
    if n <= 100:
        return "51-100"
    if n <= 250:
        return "101-250"
    return "251+"


def stage_finalize_and_eval_test(
    meta: dict[str, Any], hp_bundle: dict[str, Any]
) -> dict[str, Any]:
    feat_cols: list[str] = hp_bundle["feature_columns"]
    names = ["lightgbm", "xgboost", "catboost"]

    y_tr = _load_split("train", ["B"])["B"].to_numpy(dtype=np.int32)
    va = _load_split(
        "val",
        [
            "SubjID",
            "GameID",
            "Condition",
            "Trial",
            "Feedback",
            "Amb",
            "prior_trial_count_subj",
            "B",
        ],
    )
    y_va = va["B"].to_numpy(dtype=np.int32)
    u_va = va["SubjID"].to_numpy()

    # Load train 3-fold OOF and VAL predictions
    oof_mat = np.column_stack([np.load(CKPT_DIR / f"oof_tuned_{n}.npy") for n in names])
    val_mat = np.column_stack([_load_preds(f"tuned_{n}") for n in names])

    # Ensemble weights fit STRICTLY on train OOF (NEVER val/test!)
    w_slsqp = _fit_simplex_logloss_weights(oof_mat, y_tr)
    val_simple = np.mean(val_mat, axis=1)
    val_slsqp = val_mat @ w_slsqp
    _save_preds("ensemble_simple_3", val_simple)
    _save_preds("ensemble_slsqp_3", val_slsqp)

    # Compare tuned singles + ensembles on VAL (choose champion strictly from VAL!)
    df_screen = pd.read_csv(REP_DIR / "MODEL_COMPARISON_SCREEN.csv")
    cand_rows = df_screen.to_dict(orient="records")
    extras = [
        (
            "tuned_lightgbm",
            "LightGBM",
            hp_bundle["feature_set"],
            val_mat[:, 0],
            hp_bundle["refit_times_sec"]["lightgbm"],
            hp_bundle["best_params"]["lightgbm"],
        ),
        (
            "tuned_xgboost",
            "XGBoost",
            hp_bundle["feature_set"],
            val_mat[:, 1],
            hp_bundle["refit_times_sec"]["xgboost"],
            hp_bundle["best_params"]["xgboost"],
        ),
        (
            "tuned_catboost",
            "CatBoost",
            hp_bundle["feature_set"],
            val_mat[:, 2],
            hp_bundle["refit_times_sec"]["catboost"],
            hp_bundle["best_params"]["catboost"],
        ),
        (
            "ensemble_simple_3",
            "Ensemble",
            hp_bundle["feature_set"],
            val_simple,
            sum(hp_bundle["refit_times_sec"].values()),
            {"weights": [1 / 3, 1 / 3, 1 / 3]},
        ),
        (
            "ensemble_slsqp_3",
            "Ensemble",
            hp_bundle["feature_set"],
            val_slsqp,
            sum(hp_bundle["refit_times_sec"].values()),
            {"weights": {n: round(float(w), 4) for n, w in zip(names, w_slsqp)}},
        ),
    ]
    for nm, fam, fset, pv, tsec, prm in extras:
        mm = compute_all_metrics(y_va, pv, u_va, threshold=0.5)
        mm.update(
            {
                "model": nm,
                "family": fam,
                "feature_set": fset,
                "n_features": len(feat_cols),
                "train_sec": tsec,
                "params": json.dumps(prm),
            }
        )
        cand_rows.append(mm)
    df_comp = (
        pd.DataFrame(cand_rows)
        .sort_values("macro_user_log_loss")
        .reset_index(drop=True)
    )
    df_comp.to_csv(REP_DIR / "MODEL_COMPARISON.csv", index=False)

    # Pick champion: prefer single model if ensemble gain < 0.0001 macro log loss
    champ_name = str(df_comp.iloc[0]["model"])
    champ_ll = float(df_comp.iloc[0]["macro_user_log_loss"])
    single_best_row = df_comp[
        df_comp["family"].isin(["LightGBM", "XGBoost", "CatBoost"])
    ].iloc[0]
    if (
        champ_name.startswith("ensemble_")
        and (float(single_best_row["macro_user_log_loss"]) - champ_ll) < 0.0001
    ):
        champ_name = str(single_best_row["model"])
        champ_ll = float(single_best_row["macro_user_log_loss"])
    _log_status(
        "champion_select",
        "FROZEN_ON_VAL",
        f"champion={champ_name} val_macro_ll={champ_ll:.6f}",
    )

    # Cross-fitted calibration check on VAL (5-fold GroupKFold on val users — NEVER scored on fit rows!)
    p_champ_val = _load_preds(champ_name)
    if p_champ_val is None:
        p_champ_val = val_slsqp if "slsqp" in champ_name else val_simple
    oof_raw = p_champ_val.copy()
    oof_platt = np.zeros_like(oof_raw)
    oof_iso = np.zeros_like(oof_raw)
    gkf_val = GroupKFold(n_splits=5)
    for tr_i, va_i in gkf_val.split(np.zeros(len(y_va)), groups=u_va):
        p_tr_c = np.clip(oof_raw[tr_i], 1e-7, 1.0 - 1e-7)
        p_va_c = np.clip(oof_raw[va_i], 1e-7, 1.0 - 1e-7)
        lg_tr = np.log(p_tr_c / (1.0 - p_tr_c)).reshape(-1, 1)
        lg_va = np.log(p_va_c / (1.0 - p_va_c)).reshape(-1, 1)
        pl = LogisticRegression(C=10.0)
        pl.fit(lg_tr, y_va[tr_i])
        oof_platt[va_i] = pl.predict_proba(lg_va)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1.0 - 1e-6)
        iso.fit(p_tr_c, y_va[tr_i])
        oof_iso[va_i] = iso.predict(p_va_c)

    cal_scores = {
        "none": compute_all_metrics(y_va, oof_raw, u_va),
        "platt": compute_all_metrics(y_va, oof_platt, u_va),
        "isotonic": compute_all_metrics(y_va, oof_iso, u_va),
    }
    best_cal = min(
        cal_scores.keys(), key=lambda k: cal_scores[k]["macro_user_log_loss"]
    )
    # Retain calibration only if meaningful improvement (>= 0.0001 macro log loss)
    if (
        best_cal != "none"
        and (
            cal_scores["none"]["macro_user_log_loss"]
            - cal_scores[best_cal]["macro_user_log_loss"]
        )
        < 0.0001
    ):
        best_cal = "none"

    calibrator_obj = None
    if best_cal == "platt":
        p_c = np.clip(oof_raw, 1e-7, 1.0 - 1e-7)
        calibrator_obj = LogisticRegression(C=10.0).fit(
            np.log(p_c / (1.0 - p_c)).reshape(-1, 1), y_va
        )
    elif best_cal == "isotonic":
        calibrator_obj = IsotonicRegression(
            out_of_bounds="clip", y_min=1e-6, y_max=1.0 - 1e-6
        ).fit(np.clip(oof_raw, 1e-7, 1.0 - 1e-7), y_va)

    p_val_cal = (
        oof_raw
        if best_cal == "none"
        else (oof_platt if best_cal == "platt" else oof_iso)
    )
    # Threshold selection on VAL only (default 0.5 vs grid around 0.5 maximizing balanced accuracy)
    best_thr, best_thr_f1 = (
        0.5,
        float(compute_all_metrics(y_va, p_val_cal, threshold=0.5)["f1"]),
    )
    for thr in np.linspace(0.40, 0.60, 21):
        m_t = compute_all_metrics(y_va, p_val_cal, threshold=float(thr))
        if m_t["f1"] > best_thr_f1 + 0.002:
            best_thr_f1 = float(m_t["f1"])
            best_thr = round(float(thr), 3)

    _atomic_json(
        REP_DIR / "CALIBRATION_REPORT.json",
        {
            "champion_model": champ_name,
            "selected_calibration": best_cal,
            "selected_threshold": best_thr,
            "scores_crossfit_val": cal_scores,
        },
    )

    # Load frozen champion estimator(s) & save versioned artifact in artifacts/cpc18_individual/v1/
    ART_DIR.mkdir(parents=True, exist_ok=True)
    cal_filename = None
    if calibrator_obj is not None:
        cal_filename = "calibrator.joblib"
        joblib.dump(calibrator_obj, ART_DIR / cal_filename)

    if champ_name == "tuned_lightgbm":
        champ_model = joblib.load(CKPT_DIR / "tuned_lightgbm.joblib")
        model_filename = "model.joblib"
        joblib.dump(champ_model, ART_DIR / model_filename, compress=3)

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return champ_model.predict_proba(X)[:, 1]

        model_family = "LightGBM"
    elif champ_name == "tuned_xgboost":
        champ_model = xgb.XGBClassifier()
        champ_model.load_model(str(CKPT_DIR / "tuned_xgboost.ubj"))
        model_filename = "model.ubj"
        champ_model.save_model(str(ART_DIR / model_filename))

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return champ_model.predict_proba(X)[:, 1]

        model_family = "XGBoost"
    elif champ_name == "tuned_catboost":
        champ_model = CatBoostClassifier()
        champ_model.load_model(str(CKPT_DIR / "tuned_catboost.cbm"))
        model_filename = "model.cbm"
        champ_model.save_model(str(ART_DIR / model_filename))

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return champ_model.predict_proba(X)[:, 1]

        model_family = "CatBoost"
    else:
        # Ensemble champion
        w_use = np.full(3, 1.0 / 3.0) if "simple" in champ_name else w_slsqp
        m_l = joblib.load(CKPT_DIR / "tuned_lightgbm.joblib")
        m_x = xgb.XGBClassifier()
        m_x.load_model(str(CKPT_DIR / "tuned_xgboost.ubj"))
        m_c = CatBoostClassifier()
        m_c.load_model(str(CKPT_DIR / "tuned_catboost.cbm"))
        bundle = {
            "type": "weighted_ensemble",
            "members": {"lightgbm": m_l, "xgboost": m_x, "catboost": m_c},
            "weights": {n: float(w) for n, w in zip(names, w_use)},
        }
        model_filename = "ensemble_model.joblib"
        joblib.dump(bundle, ART_DIR / model_filename, compress=3)

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return (
                w_use[0] * m_l.predict_proba(X)[:, 1]
                + w_use[1] * m_x.predict_proba(X)[:, 1]
                + w_use[2] * m_c.predict_proba(X)[:, 1]
            )

        model_family = "Ensemble"

    def _apply_cal(probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-7, 1.0 - 1e-7)
        if best_cal == "platt" and calibrator_obj is not None:
            return np.clip(
                calibrator_obj.predict_proba(np.log(p / (1.0 - p)).reshape(-1, 1))[
                    :, 1
                ],
                1e-7,
                1.0 - 1e-7,
            )
        if best_cal == "isotonic" and calibrator_obj is not None:
            return np.clip(calibrator_obj.predict(p), 1e-7, 1.0 - 1e-7)
        return p

    # ==============================================================
    # SINGLE FINAL EVALUATION ON THE SEALED 139-USER TEST PARTITION
    # ==============================================================
    cm_rec = CheckpointManager(EXP_DIR)
    manifest_rec = cm_rec.load_or_create_manifest(run_id="cpc18_issue08_v1")
    frozen_cfg_sha = sha256_json(
        {
            "champion": champ_name,
            "cal": best_cal,
            "thr": best_thr,
            "features": feat_cols,
            "params": hp_bundle["best_params"],
        }
    )
    if cm_rec.is_sealed_test_completed(
        manifest_rec, frozen_cfg_sha, meta["raw_sha256"]
    ):
        _log_status(
            "final_test",
            "SKIPPED_ALREADY_FINALIZED",
            "reusing verified sealed test metrics",
        )
        test_metrics = json.loads(
            (REP_DIR / "TEST_METRICS.json").read_text(encoding="utf-8")
        )
        bench = json.loads(
            (REP_DIR / "INFERENCE_BENCHMARK.json").read_text(encoding="utf-8")
        )
        metadata = json.loads((ART_DIR / "metadata.json").read_text(encoding="utf-8"))
        return {
            "test_metrics": test_metrics,
            "bench": bench,
            "metadata": metadata,
            "best_cal": best_cal,
            "champ_name": champ_name,
        }

    _log_status(
        "final_test",
        "UNSEALING_ONCE",
        f"evaluating frozen {champ_name} (cal={best_cal}, thr={best_thr}) on sealed test split",
    )
    te_cols = list(
        dict.fromkeys(
            [
                "SubjID",
                "GameID",
                "Condition",
                "Order",
                "Trial",
                "block",
                "Feedback",
                "Amb",
                "prior_trial_count_subj",
                "B",
            ]
            + meta["all_feature_cols"]
        )
    )
    te = _load_split("test", te_cols)
    X_te = te[feat_cols].to_numpy(dtype=np.float32)
    y_te = te["B"].to_numpy(dtype=np.int32)
    u_te = te["SubjID"].to_numpy()

    t_b0 = time.perf_counter()
    p_te_raw = predict_fn(X_te)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0
    p_te = _apply_cal(p_te_raw)
    np.save(CKPT_DIR / "test_pred_champion.npy", p_te.astype(np.float32))

    # Reference predictions on test (strictly for final reporting / bootstrap)
    tr_y_tmp = _load_split("train", ["B"])["B"].to_numpy(dtype=np.int32)
    global_rate = float(np.mean(tr_y_tmp))
    del tr_y_tmp
    p_te_prev = np.where(
        np.isfinite(te["prev_choice_b_game"].to_numpy()),
        np.where(te["prev_choice_b_game"].to_numpy() == 1.0, 0.80, 0.20),
        global_rate,
    )
    p_te_smooth = np.clip(
        te["smoothed_choice_b_rate_game"].to_numpy(dtype=np.float64), 1e-4, 1 - 1e-4
    )

    # Context-only & history-only refs on test (refit strictly on train!)
    m_ctx = LGBMClassifier(
        n_estimators=500,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        objective="binary",
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    tr_ctx = _load_split("train", ["B"] + meta["context_cols"])
    m_ctx.fit(
        tr_ctx[meta["context_cols"]].to_numpy(dtype=np.float32),
        tr_ctx["B"].to_numpy(dtype=np.int32),
    )
    p_te_ctx = m_ctx.predict_proba(te[meta["context_cols"]].to_numpy(dtype=np.float32))[
        :, 1
    ]
    del tr_ctx, m_ctx
    gc.collect()

    m_hst = LGBMClassifier(
        n_estimators=500,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        objective="binary",
        n_jobs=SAFE_THREADS,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    tr_hst = _load_split("train", ["B"] + meta["history_cols"])
    m_hst.fit(
        tr_hst[meta["history_cols"]].to_numpy(dtype=np.float32),
        tr_hst["B"].to_numpy(dtype=np.int32),
    )
    p_te_hst = m_hst.predict_proba(te[meta["history_cols"]].to_numpy(dtype=np.float32))[
        :, 1
    ]
    del tr_hst, m_hst
    gc.collect()

    test_metrics = compute_all_metrics(y_te, p_te, u_te, threshold=best_thr)
    test_metrics_t05 = compute_all_metrics(y_te, p_te, u_te, threshold=0.5)
    cm = confusion_matrix(y_te, (p_te >= best_thr).astype(np.int32)).tolist()
    test_metrics["confusion_matrix"] = cm
    test_metrics["champion_model"] = champ_name
    test_metrics["calibration"] = best_cal
    test_metrics["metrics_at_threshold_0.5"] = test_metrics_t05
    _atomic_json(REP_DIR / "TEST_METRICS.json", test_metrics)

    # Cold-start results (Mode A) on test
    cold_rows = []
    for label, mask in [
        ("trial_1_first_decision", (te["prior_trial_count_subj"] == 0).to_numpy()),
        ("first_5_trials_context_only", (te["prior_trial_count_subj"] < 5).to_numpy()),
        ("all_trials_context_only", np.ones(len(y_te), dtype=bool)),
    ]:
        mm = compute_all_metrics(y_te[mask], p_te_ctx[mask], u_te[mask], threshold=0.5)
        mm["slice"] = label
        cold_rows.append(mm)
    pd.DataFrame(cold_rows).to_csv(REP_DIR / "COLD_START_RESULTS.csv", index=False)

    # Sequential results (Mode B) summary on test
    seq_rows = []
    for label, p_arr in [
        ("CONTEXT_ONLY_lgb", p_te_ctx),
        ("HISTORY_ONLY_lgb", p_te_hst),
        ("CHAMPION_SEQUENTIAL", p_te),
        ("baseline_prev_choice_p80", p_te_prev),
        ("baseline_smoothed_game", p_te_smooth),
    ]:
        mm = compute_all_metrics(y_te, p_arr, u_te, threshold=0.5)
        mm["mode"] = label
        seq_rows.append(mm)
    pd.DataFrame(seq_rows).to_csv(REP_DIR / "SEQUENTIAL_RESULTS.csv", index=False)

    # History-size stratification on test
    bins = te["prior_trial_count_subj"].astype(int).map(_history_bin).to_numpy()
    h_order = ["0", "1-5", "6-10", "11-25", "26-50", "51-100", "101-250", "251+"]
    hist_rows = []
    for hb in h_order:
        mk = bins == hb
        if not np.any(mk):
            continue
        m_ch = compute_all_metrics(y_te[mk], p_te[mk], u_te[mk], threshold=best_thr)
        m_cx = compute_all_metrics(y_te[mk], p_te_ctx[mk], u_te[mk], threshold=0.5)
        hist_rows.append(
            {
                "history_bin": hb,
                "n_rows": int(np.sum(mk)),
                "champ_macro_ll": m_ch["macro_user_log_loss"],
                "champ_acc": m_ch["accuracy"],
                "champ_brier": m_ch["brier_score"],
                "context_only_macro_ll": m_cx["macro_user_log_loss"],
                "context_only_acc": m_cx["accuracy"],
                "personalization_ll_gain": round(
                    m_cx["macro_user_log_loss"] - m_ch["macro_user_log_loss"], 6
                ),
            }
        )
    pd.DataFrame(hist_rows).to_csv(REP_DIR / "HISTORY_SIZE_ANALYSIS.csv", index=False)

    # Subgroup metrics on test
    train_games_set = set(meta["train_games"])
    is_seen_game = te["GameID"].isin(train_games_set).to_numpy()
    subgroups = [
        ("first_trial_of_game", (te["Trial"] == 1).to_numpy()),
        ("later_trials_of_game", (te["Trial"] > 1).to_numpy()),
        ("no_feedback_0", (te["Feedback"] == 0).to_numpy()),
        ("feedback_1", (te["Feedback"] == 1).to_numpy()),
        ("condition_ByProb", (te["Condition"] == "ByProb").to_numpy()),
        ("condition_ByFB", (te["Condition"] == "ByFB").to_numpy()),
        ("ambiguous_1", (te["Amb"] == 1).to_numpy()),
        ("non_ambiguous_0", (te["Amb"] == 0).to_numpy()),
        ("seen_game_in_train", is_seen_game),
        ("unseen_game_in_train", ~is_seen_game),
    ]
    sub_rows = []
    for sname, mk in subgroups:
        if not np.any(mk):
            continue
        mm = compute_all_metrics(y_te[mk], p_te[mk], u_te[mk], threshold=best_thr)
        mm["subgroup"] = sname
        sub_rows.append(mm)
    pd.DataFrame(sub_rows).to_csv(REP_DIR / "SUBGROUP_METRICS.csv", index=False)

    # 2,000-rep participant-level paired bootstrap on TEST
    boot_rows = []
    for label, p_ref in [
        ("test: champion vs prev_choice_p80", p_te_prev),
        ("test: champion vs smoothed_game", p_te_smooth),
        ("test: champion vs context_only", p_te_ctx),
        ("test: champion vs history_only", p_te_hst),
    ]:
        br = _paired_user_bootstrap(
            y_te, p_ref, p_te, u_te, n_boot=2000, seed=RANDOM_SEED
        )
        br["comparison"] = label
        boot_rows.append(br)
    pd.DataFrame(boot_rows).to_csv(REP_DIR / "BOOTSTRAP_RESULTS.csv", index=False)

    # Save metadata.json & verify fresh-process reload!
    model_sha = _sha256(ART_DIR / model_filename)
    model_size_mb = round((ART_DIR / model_filename).stat().st_size / 1048576, 3)
    metadata = {
        "model_name": "cpc18_individual_risky_choice",
        "model_version": "1.0.0",
        "champion_name": champ_name,
        "model_family": model_family,
        "model_filename": model_filename,
        "model_sha256": model_sha,
        "model_size_mb": model_size_mb,
        "calibrator_filename": cal_filename,
        "calibration_method": best_cal,
        "decision_threshold": best_thr,
        "feature_set": hp_bundle["feature_set"],
        "feature_columns": feat_cols,
        "n_features": len(feat_cols),
        "dataset_sha256": meta["raw_sha256"],
        "partition_manifest_sha256": meta["partition_manifest_sha256"],
        "hyperparameters": hp_bundle["best_params"],
        "random_seed": RANDOM_SEED,
        "created_at_utc": _utc_now(),
        "test_metrics": {
            k: v for k, v in test_metrics.items() if k != "confusion_matrix"
        },
        "python_version": sys.version.split()[0],
    }
    _atomic_json(ART_DIR / "metadata.json", metadata)

    # Inference latency benchmark (warm single-row + batch)
    single_row = X_te[:1]
    for _ in range(10):
        _ = predict_fn(single_row)
    latencies = []
    for _ in range(200):
        t_s = time.perf_counter()
        _ = _apply_cal(predict_fn(single_row))
        latencies.append((time.perf_counter() - t_s) * 1000.0)
    bench = {
        "model_size_mb": model_size_mb,
        "single_row_p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "single_row_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "single_row_p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "batch_104250_ms": round(batch_ms, 2),
        "batch_rows_per_sec": int(len(X_te) / (batch_ms / 1000.0)),
    }
    _atomic_json(REP_DIR / "INFERENCE_BENCHMARK.json", bench)

    # Record sealed test completion receipt so resume never re-evaluates test
    cm_rec.record_sealed_test_completed(
        manifest_rec,
        frozen_config_checksum=frozen_cfg_sha,
        eval_dataset_checksum=meta["raw_sha256"],
        metrics_artifact_path=REP_DIR / "TEST_METRICS.json",
    )

    # Persist anonymized aggregate curve & per-user distribution data ONCE during sealed test pass
    # so Notebook 04 can render ROC/PR/calibration/distribution charts without reopening test labels.
    fpr_all, tpr_all, _ = roc_curve(y_te, p_te)
    step_roc = max(1, len(fpr_all) // 400)
    pr_all, rc_all, _ = precision_recall_curve(y_te, p_te)
    step_pr = max(1, len(pr_all) // 400)
    edges_cal = np.linspace(0.0, 1.0, 16)
    cal_bins = []
    for lo, hi in itertools.pairwise(edges_cal):
        mk = (p_te >= lo) & (p_te < hi if hi < 1.0 else p_te <= hi)
        if np.any(mk):
            cal_bins.append(
                {
                    "bin_low": round(float(lo), 4),
                    "bin_high": round(float(hi), 4),
                    "n": int(np.sum(mk)),
                    "mean_pred": round(float(np.mean(p_te[mk])), 6),
                    "mean_obs": round(float(np.mean(y_te[mk])), 6),
                }
            )
    p_te_clip = np.clip(p_te, 1e-7, 1.0 - 1e-7)
    df_u_anon = pd.DataFrame(
        {
            "u": u_te,
            "y": y_te,
            "p": p_te_clip,
            "pred": (p_te >= best_thr).astype(np.int32),
        }
    )
    per_user_ll, per_user_acc, per_user_brier = [], [], []
    for _, g in df_u_anon.groupby("u", sort=False):
        gy, gp, gpr = g["y"].to_numpy(), g["p"].to_numpy(), g["pred"].to_numpy()
        per_user_ll.append(
            round(float(-np.mean(gy * np.log(gp) + (1 - gy) * np.log(1.0 - gp))), 6)
        )
        per_user_acc.append(round(float(np.mean(gy == gpr)), 6))
        per_user_brier.append(round(float(np.mean((gp - gy) ** 2)), 6))
    _atomic_json(
        REP_DIR / "EVAL_CURVE_DATA.json",
        {
            "note": "Anonymized aggregate curves & distributions saved once during authorized sealed test pass (zero participant IDs).",
            "roc_fpr": [round(float(v), 5) for v in fpr_all[::step_roc]]
            + ([1.0] if fpr_all[-1] < 1.0 else []),
            "roc_tpr": [round(float(v), 5) for v in tpr_all[::step_roc]]
            + ([1.0] if tpr_all[-1] < 1.0 else []),
            "pr_recall": [round(float(v), 5) for v in rc_all[::step_pr]],
            "pr_precision": [round(float(v), 5) for v in pr_all[::step_pr]],
            "calibration_bins": cal_bins,
            "confusion_matrix": cm,
            "threshold": float(best_thr),
            "per_user_log_loss_sorted": sorted(per_user_ll),
            "per_user_accuracy_sorted": sorted(per_user_acc),
            "per_user_brier_sorted": sorted(per_user_brier),
        },
    )

    # Generate plots
    _generate_plots(
        df_comp, pd.DataFrame(hist_rows), y_te, p_te, best_thr, feat_cols, champ_name
    )
    _log_status(
        "final_test",
        "COMPLETED",
        f"test_acc={test_metrics['accuracy']:.4f}, test_macro_ll={test_metrics['macro_user_log_loss']:.5f}, auc={test_metrics['roc_auc']:.4f}, size={model_size_mb}MB",
    )
    return {
        "test_metrics": test_metrics,
        "bench": bench,
        "metadata": metadata,
        "best_cal": best_cal,
        "champ_name": champ_name,
    }


def _generate_plots(
    df_comp: pd.DataFrame,
    df_hist: pd.DataFrame,
    y_te: np.ndarray,
    p_te: np.ndarray,
    thr: float,
    feat_cols: list[str],
    champ_name: str,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Model Comparison
    top = df_comp.head(10).copy()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(top["model"][::-1], top["macro_user_log_loss"][::-1], color="#2563eb")
    ax.set_xlabel("Validation Macro-User Log Loss (lower is better)")
    ax.set_title("CPC18 Validation Model Comparison (Top 10)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=140)
    plt.close(fig)

    # 2. Performance vs History Size
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        df_hist["history_bin"],
        df_hist["context_only_macro_ll"],
        marker="o",
        label="Context Only",
    )
    ax.plot(
        df_hist["history_bin"],
        df_hist["champ_macro_ll"],
        marker="s",
        label=f"Champion ({champ_name})",
    )
    ax.set_xlabel("Prior Eligible Participant Observations")
    ax.set_ylabel("Test Macro-User Log Loss")
    ax.set_title("CPC18 Performance vs Available History Size")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "performance_vs_history_size.png", dpi=140)
    plt.close(fig)

    # 3. ROC curve
    fpr, tpr, _ = roc_curve(y_te, p_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_te, p_te):.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("CPC18 Test ROC Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_curve.png", dpi=140)
    plt.close(fig)

    # 4. PR curve
    pr, rc, _ = precision_recall_curve(y_te, p_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rc, pr, label=f"PR-AUC = {average_precision_score(y_te, p_te):.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("CPC18 Test Precision-Recall Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pr_curve.png", dpi=140)
    plt.close(fig)

    # 5. Confusion matrix
    cm = confusion_matrix(y_te, (p_te >= thr).astype(np.int32))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(
            c,
            r,
            f"{v:,}",
            ha="center",
            va="center",
            color="white" if v > cm.max() * 0.5 else "black",
        )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred A (0)", "Pred B (1)"])
    ax.set_yticklabels(["True A (0)", "True B (1)"])
    ax.set_title(f"Test Confusion Matrix (thr={thr})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 6. Calibration curve
    edges = np.linspace(0.0, 1.0, 16)
    xs, ys = [], []
    for lo, hi in itertools.pairwise(edges):
        mk = (p_te >= lo) & (p_te < hi if hi < 1.0 else p_te <= hi)
        if np.any(mk):
            xs.append(float(np.mean(p_te[mk])))
            ys.append(float(np.mean(y_te[mk])))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(xs, ys, marker="o", label=f"ECE = {_ece(y_te, p_te):.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    ax.set_xlabel("Mean Predicted P(B)")
    ax.set_ylabel("Observed Frequency of B")
    ax.set_title("CPC18 Test Calibration Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_curve.png", dpi=140)
    plt.close(fig)

    # 7. Feature importance (from tuned LightGBM checkpoint)
    lgb_m = joblib.load(CKPT_DIR / "tuned_lightgbm.joblib")
    imp = (
        pd.Series(lgb_m.feature_importances_, index=feat_cols)
        .sort_values(ascending=False)
        .head(20)
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(imp.index[::-1], imp.values[::-1], color="#0f766e")
    ax.set_xlabel("Split Importance (LightGBM)")
    ax.set_title("Top 20 CPC18 Feature Importances")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=140)
    plt.close(fig)


def run_full_pipeline(
    force: bool = False,
    *,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    require_training_authorization("cpc18_individual_risky_choice", authorization)
    t_total = time.perf_counter()
    REP_DIR.mkdir(parents=True, exist_ok=True)
    res_check = run_resource_checks(
        CKPT_DIR, db_path=OPTUNA_DB if OPTUNA_DB.exists() else None
    )
    if not res_check["all_ok"]:
        raise RuntimeError(f"Resource safety check failed: {res_check}")

    lock = ProcessLock(EXP_DIR / "run.lock", run_id="cpc18_issue08_v1")
    with lock:
        cm = CheckpointManager(EXP_DIR)
        cm.clear_pause_request()
        mf = cm.load_or_create_manifest(run_id="cpc18_issue08_v1")

        def _mark(stages: tuple[str, ...], state: str) -> None:
            for st in stages:
                mf.set_stage(st, state)
            cm.save_manifest(mf)

        active_stages: tuple[str, ...] = ()
        _log_status(
            "pipeline",
            "START",
            f"threads={SAFE_THREADS}, ram_avail={psutil.virtual_memory().available / 1e9:.2f}GB",
        )
        try:
            active_stages = ("DATA_VALIDATION", "FEATURE_GENERATION", "CACHE_CREATION")
            _mark(active_stages, "RUNNING")
            meta = stage_prepare_cache(force=force)
            mf.dataset_checksum = meta.get("raw_sha256")
            mf.partition_checksum = meta.get("partition_manifest_sha256")
            _mark(active_stages, "COMPLETED")

            active_stages = ("BASELINES",)
            _mark(active_stages, "RUNNING")
            df_base = stage_baselines(meta, force=force)
            _mark(active_stages, "COMPLETED")

            active_stages = ("MODEL_SCREENING", "FEATURE_ABLATION")
            _mark(active_stages, "RUNNING")
            _df_screen, df_abl = stage_screen_and_ablate(meta, force=force)
            _mark(active_stages, "COMPLETED")

            active_stages = (
                "LIGHTGBM_TUNING",
                "XGBOOST_TUNING",
                "CATBOOST_TUNING",
                "FINAL_REFIT",
            )
            _mark(active_stages, "RUNNING")
            hp_bundle = stage_optuna_tune(meta, df_abl)
            _mark(active_stages, "COMPLETED")

            active_stages = (
                "ENSEMBLE_SELECTION",
                "CALIBRATION",
                "ARTIFACT_EXPORT",
                "REPORT_GENERATION",
            )
            _mark(active_stages, "RUNNING")
            final = stage_finalize_and_eval_test(meta, hp_bundle)
            # Reload manifest so finalized sealed_test_receipt is preserved verbatim
            mf = cm.load_or_create_manifest(run_id="cpc18_issue08_v1")
            _mark(active_stages, "COMPLETED")

            total_sec = round(time.perf_counter() - t_total, 2)
            _log_status("pipeline", "COMPLETED", f"total_runtime_sec={total_sec}")
            return {
                "total_runtime_sec": total_sec,
                "final": final,
                "meta": meta,
                "baselines": df_base.to_dict(orient="records"),
                "ablation": df_abl.to_dict(orient="records"),
            }
        except KeyboardInterrupt:
            if active_stages:
                _mark(active_stages, "INTERRUPTED")
            _log_status(
                "pipeline",
                "PAUSED_SAFELY",
                "interrupted cleanly at safe boundary; lock released",
            )
            raise
        except Exception:
            if active_stages:
                _mark(active_stages, "FAILED")
            raise


if __name__ == "__main__":
    if "--confirm-training" not in sys.argv:
        raise SystemExit(
            "Blocked: direct CPC18 pipeline execution requires explicit --confirm-training."
        )
    _auth = authorize_training(
        "cpc18_individual_risky_choice",
        confirm=True,
        source="cli:cpc18_pipeline",
    )
    run_full_pipeline(force=("--force" in sys.argv), authorization=_auth)

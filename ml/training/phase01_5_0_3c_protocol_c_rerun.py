"""Isolated, reproducible Protocol C `fit_delta` rerun (Issue 03).

Reuses the existing Phase 01.5.0.3C evaluation helpers, corrected ordered-signature
selector (`select_protocol_c_targets_and_history`), `fit_delta`, and validated
`pop_oof_cache.npz` WITHOUT retraining population models, modifying historical reports,
accessing sealed test data, or changing model release status.

Strictly writes into a brand-new output directory (fails closed if target already
contains artifacts) and enforces explicit `--confirm-training` authorization.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

ML_ROOT = Path(__file__).resolve().parent.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.features.cpc18_behavioral_econ import ALL_BEH_ECON_COLS
from src.features.cpc18_combined import CPC18_DROPPED_DUP_COLS_106
from src.features.cpc18_context import CPC18_CONTEXT_FEATURE_COLUMNS
from src.features.cpc18_k_protocols import select_protocol_c_targets_and_history
from src.features.cpc18_temporal import build_crossed_participant_game_splits
from src.models import delta_personalizer as dp
from src.models.delta_personalizer import (
    PRIOR_VAR_GRID,
    fit_delta,
    fit_sd_scale,
    predict_with_delta,
    scale_antisymmetric_diff,
)
from src.recovery.integrity import atomic_write_json
from src.training.protocol_c_nested import (
    DEFAULT_INNER_SPLITS,
    DEFAULT_RECENCY_HALF_LIFE,
    NESTED_CACHE_SOURCE,
    NestedInnerFoldSpec,
    NestedOffsetBundle,
    build_nested_cache_provenance,
    build_outer_train_inner_splits,
    extract_verified_chrono_array,
    generate_nested_inner_offsets,
    hash_array_values,
    hash_sequence,
    load_nested_offset_cache,
    save_nested_offset_cache,
    tune_protocol_c_inner_params,
)
from training._cli_common import (
    authorize_training,
    compute_sha256,
    require_training_authorization,
)
from training.phase01_5_0_3c_runner import (
    DELTA_DIFF_NAMES,
    DELTA_GROUP_MAP,
    PROB_EPS,
    SEED,
    _fit_cb,
    _fit_xgb,
    _get_gpu_info,
    _load_cpc18_dev,
    compute_metrics,
    now_ist_str,
    paired_participant_bootstrap,
)
from training.phase01_5_0_3c_runner import EXP_DIR as HISTORICAL_EXP_DIR

TASK_NAME = "phase01_5_0_3c_protocol_c_nested_rerun"
DEFAULT_OUTPUT_DIR = ML_ROOT / "experiments" / "phase01_5_0_3c_protocol_c_nested_v1"
DEFAULT_NESTED_CACHE_DIR = ML_ROOT / "experiments" / "phase01_5_0_3c_nested_offsets_v1"
CACHE_PATH = HISTORICAL_EXP_DIR / "pop_oof_cache.npz"
POP_PREPROC_CONFIG: dict[str, Any] = {
    "imputation": "none_native_nan",
    "scaler": "none_tree_models",
    "delta_scaler": "sd_only_per_inner_fold_train_only_nan_to_zero",
}
POP_MODEL_CONFIG: dict[str, Any] = {
    "blend": "0.5_xgb_0.5_catboost",
    "xgb": {"n_estimators": 350, "max_depth": 5, "lr": 0.04},
    "catboost": {"iterations": 500, "depth": 6, "lr": 0.045},
}
HISTORICAL_MANIFEST_PATH = HISTORICAL_EXP_DIR / "frozen_run_manifest.json"
HISTORICAL_PERS_PATH = HISTORICAL_EXP_DIR / "cpc18_personalization_summary.json"
ECE_DEFINITION = (
    "Expected Calibration Error using 10 equal-width probability bins across [0, 1] "
    f"with predictions clipped to [{PROB_EPS:.0e}, 1-{PROB_EPS:.0e}]."
)
VARIANTS: tuple[str, ...] = (
    "population_only",
    "fit_delta_iso_0_01",
    "fit_delta_iso_inner_tuned",
    "fit_delta_group_eb",
    "fit_delta_recency_hl100",
)


@dataclass
class OptimizerStats:
    """Tracks L-BFGS-B convergence and non-finite fallback counts without altering fit_delta."""

    calls: int = 0
    converged: int = 0
    failed: int = 0
    nonfinite_outputs: int = 0
    max_status_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.max_status_counts is None:
            self.max_status_counts = {}

    def record(self, success: bool, status: int, is_finite: bool) -> None:
        self.calls += 1
        if success:
            self.converged += 1
        else:
            self.failed += 1
        if not is_finite:
            self.nonfinite_outputs += 1
        key = str(int(status))
        assert self.max_status_counts is not None
        self.max_status_counts[key] = self.max_status_counts.get(key, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "converged": self.converged,
            "failed": self.failed,
            "nonfinite_outputs": self.nonfinite_outputs,
            "status_counts": dict(sorted((self.max_status_counts or {}).items())),
        }


@contextmanager
def track_optimizer(stats: OptimizerStats) -> Iterator[None]:
    """Wrap `delta_personalizer.minimize` temporarily to record convergence stats."""
    orig_minimize = dp.minimize

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        res = orig_minimize(*args, **kwargs)
        is_fin = bool(np.all(np.isfinite(res.x)))
        stats.record(bool(res.success), int(getattr(res, "status", -1)), is_fin)
        return res

    dp.minimize = _wrapped
    try:
        yield
    finally:
        dp.minimize = orig_minimize


def _ensure_new_output_dir(out_dir: Path) -> None:
    """Fail closed if `out_dir` already contains any files (never overwrite an existing run)."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}. "
            "Pass a new unique --output-dir path."
        )
    out_dir.mkdir(parents=True, exist_ok=True)


def _git_info() -> tuple[str, list[str]]:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ML_ROOT.parent, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=ML_ROOT.parent, text=True
        ).strip()
        dirty = [line for line in status.splitlines() if line.strip()]
        return head, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", []


def validate_pop_oof_cache(
    raw: pd.DataFrame,
    folds: list[Any],
    *,
    ordered_sigs: np.ndarray,
    user_idx_map: dict[int, np.ndarray],
    pg: np.ndarray,
    ps: np.ndarray,
    cache_path: Path = CACHE_PATH,
    manifest_path: Path = HISTORICAL_MANIFEST_PATH,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Verify hash parity, fold isolation, finiteness, and selector coverage of pop_oof_cache.npz."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing population OOF cache: {cache_path}")
    hist_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    source_parity: dict[str, dict[str, Any]] = {}
    for rel, expected_sha in hist_manifest["source_sha256"].items():
        cur_sha = compute_sha256(ML_ROOT / rel)
        source_parity[rel] = {
            "expected": expected_sha,
            "current": cur_sha,
            "match": cur_sha == expected_sha,
        }
    data_parity: dict[str, dict[str, Any]] = {}
    for rel, expected_sha in hist_manifest["data_sha256"].items():
        cur_sha = compute_sha256(ML_ROOT / rel)
        data_parity[rel] = {
            "expected": expected_sha,
            "current": cur_sha,
            "match": cur_sha == expected_sha,
        }

    # Verify data files match identically (mandatory!)
    for rel, info in data_parity.items():
        if not info["match"]:
            raise ValueError(
                f"Data hash mismatch vs frozen_run_manifest.json for {rel}!"
            )

    # Verify feature/model code affecting pop_oof_cache.npz is byte-for-byte unchanged
    cache_critical_sources = (
        "src/features/cpc18_context.py",
        "src/features/cpc18_behavioral_econ.py",
        "src/features/cpc18_combined.py",
        "src/features/cpc18_schemas.py",
        "src/models/delta_personalizer.py",
    )
    for rel in cache_critical_sources:
        if rel in source_parity and not source_parity[rel]["match"]:
            raise ValueError(
                f"Cache-critical source changed since frozen_run_manifest.json: {rel}"
            )

    cache = np.load(cache_path)
    expected_keys = ["p_pop_a", *[f"p_pop_c_f{i}" for i in range(len(folds))]]
    if sorted(cache.keys()) != sorted(expected_keys):
        raise ValueError(
            f"Unexpected cache keys: {sorted(cache.keys())} vs {sorted(expected_keys)}"
        )

    users = raw["SubjID"].to_numpy(dtype=np.int64)
    y = raw["B"].to_numpy(dtype=np.int8)
    p_pop_a = np.asarray(cache["p_pop_a"], dtype=np.float64)
    if p_pop_a.shape != (len(raw),) or not bool(np.isfinite(p_pop_a).all()):
        raise ValueError("p_pop_a shape mismatch or contains non-finite values.")
    if bool((p_pop_a < 0.0).any()) or bool((p_pop_a > 1.0).any()):
        raise ValueError("p_pop_a contains out-of-range probabilities outside [0, 1].")

    p_pop_c_by_fold: list[np.ndarray] = []
    fold_checks: list[dict[str, Any]] = []
    for fi, f in enumerate(folds):
        pc = np.asarray(cache[f"p_pop_c_f{fi}"], dtype=np.float64)
        if pc.shape != (len(raw),):
            raise ValueError(f"p_pop_c_f{fi} shape mismatch: {pc.shape}")
        fin_mask = np.isfinite(pc)
        val_mask = np.isin(users, list(f.val_users))
        tr_mask = np.isin(users, list(f.train_users))
        if not np.array_equal(fin_mask, val_mask):
            raise ValueError(
                f"p_pop_c_f{fi} finite mask does not equal val_users mask!"
            )
        if not bool(np.isnan(pc[tr_mask]).all()):
            raise ValueError(f"p_pop_c_f{fi} contains non-NaN values on train_users!")
        vals = pc[fin_mask]
        if bool((vals < 0.0).any()) or bool((vals > 1.0).any()):
            raise ValueError(
                f"p_pop_c_f{fi} contains out-of-range probabilities outside [0, 1]."
            )

        recs, aud = select_protocol_c_targets_and_history(
            raw,
            f,
            ordered_sigs=ordered_sigs,
            user_idx_map=user_idx_map,
            pg=pg,
            ps=ps,
        )
        for _, ri, hist in recs:
            if not np.isfinite(pc[ri]) or not bool(np.isfinite(pc[hist]).all()):
                raise ValueError(
                    f"Missing cached probability on fold {fi} target={ri} or its history."
                )
        vs_mask = val_mask & np.isin(ordered_sigs, list(set(f.val_signatures)))
        ts_mask = val_mask & np.isin(ordered_sigs, list(set(f.train_signatures)))
        p_pop_c_by_fold.append(pc)
        fold_checks.append(
            {
                "fold": fi,
                "finite_count": int(fin_mask.sum()),
                "exact_val_users_mask": True,
                "train_users_all_nan": True,
                "prob_min": round(float(vals.min()), 6),
                "prob_max": round(float(vals.max()), 6),
                "prob_mean": round(float(vals.mean()), 6),
                "mad_proto_a_vs_c_val_sigs": round(
                    float(np.mean(np.abs(p_pop_a[vs_mask] - pc[vs_mask]))), 6
                ),
                "mad_proto_a_vs_c_train_sigs": round(
                    float(np.mean(np.abs(p_pop_a[ts_mask] - pc[ts_mask]))), 6
                ),
                "val_sigs_pop_c_acc": round(
                    float(np.mean((pc[vs_mask] >= 0.5).astype(np.int8) == y[vs_mask])),
                    6,
                ),
                "train_sigs_pop_c_acc": round(
                    float(np.mean((pc[ts_mask] >= 0.5).astype(np.int8) == y[ts_mask])),
                    6,
                ),
                "join_audit": aud,
            }
        )

    # Check whether reversed Amb==0 pairs exist on CPC18 dev (proves split invariance)
    n_ord = int(pd.Series(ordered_sigs).nunique())
    n_unord = int(raw["canon_unordered_sig"].nunique())
    audit_report = {
        "cache_path": str(cache_path.relative_to(ML_ROOT)).replace("\\", "/"),
        "cache_sha256": compute_sha256(cache_path),
        "historical_manifest_git_head": hist_manifest.get("git_head"),
        "source_hash_parity": source_parity,
        "data_hash_parity": data_parity,
        "n_ordered_sigs": n_ord,
        "n_canon_unordered_sigs": n_unord,
        "split_grouping_invariant_on_cpc18_dev": n_ord == n_unord,
        "p_pop_a": {
            "shape": list(p_pop_a.shape),
            "dtype": str(cache["p_pop_a"].dtype),
            "all_finite": True,
            "prob_min": round(float(p_pop_a.min()), 6),
            "prob_max": round(float(p_pop_a.max()), 6),
            "prob_mean": round(float(p_pop_a.mean()), 6),
        },
        "fold_checks": fold_checks,
        "cache_valid_for_corrected_protocol_c": True,
        "sealed_test_accessed": False,
    }
    return p_pop_a, p_pop_c_by_fold, audit_report


def _summarize_subset(
    label: str,
    *,
    y: np.ndarray,
    users: np.ndarray,
    fold_ids: np.ndarray,
    preds: dict[str, np.ndarray],
    selected_pvs: list[float],
    group_vars_by_fold: list[dict[str, float]],
    join_audits: list[dict[str, Any]],
    optimizer_stats: dict[str, dict[str, Any]],
    total_history_refs: int,
    elapsed_sec: float,
    n_boot: int = 2000,
) -> dict[str, Any]:
    models: dict[str, dict[str, Any]] = {}
    per_fold: dict[str, list[dict[str, Any]]] = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        models[v] = compute_metrics(y, preds[v], users)
        for fi in sorted(np.unique(fold_ids).tolist()):
            fm = fold_ids == fi
            fm_m = compute_metrics(y[fm], preds[v][fm], users[fm])
            fm_m["fold"] = int(fi)
            per_fold[v].append(fm_m)

    pop_m = models["population_only"]
    improvements_vs_pop: dict[str, dict[str, Any]] = {}
    boot_vs_pop: dict[str, dict[str, Any]] = {}
    for v in VARIANTS:
        if v == "population_only":
            continue
        vm = models[v]
        improvements_vs_pop[v] = {
            "delta_accuracy": round(float(vm["accuracy"] - pop_m["accuracy"]), 6),
            "delta_log_loss": round(float(vm["log_loss"] - pop_m["log_loss"]), 6),
            "delta_participant_macro_log_loss": round(
                float(
                    vm["participant_macro_log_loss"]
                    - pop_m["participant_macro_log_loss"]
                ),
                6,
            ),
            "delta_brier": round(float(vm["brier"] - pop_m["brier"]), 6),
            "delta_ece": round(float(vm["ece"] - pop_m["ece"]), 6),
        }
        boot_vs_pop[v] = {
            "log_loss": paired_participant_bootstrap(
                y,
                preds[v],
                preds["population_only"],
                users,
                metric="log_loss",
                n_boot=n_boot,
            ),
            "accuracy": paired_participant_bootstrap(
                y,
                preds[v],
                preds["population_only"],
                users,
                metric="accuracy",
                n_boot=n_boot,
            ),
        }

    best_by_ll = min(VARIANTS, key=lambda v: float(models[v]["log_loss"]))
    best_by_macro_ll = min(
        VARIANTS, key=lambda v: float(models[v]["participant_macro_log_loss"])
    )
    return {
        "label": label,
        "ece_definition": ECE_DEFINITION,
        "prob_eps": PROB_EPS,
        "n_targets": len(y),
        "n_users": len(np.unique(users)),
        "eligible_history_refs": int(total_history_refs),
        "consumed_history_refs": int(total_history_refs),
        "history_coverage_pct": 100.0,
        "selected_prior_vars_by_fold": selected_pvs,
        "group_eb_vars_by_fold": group_vars_by_fold,
        "join_audit_by_fold": join_audits,
        "optimizer_stats": optimizer_stats,
        "models": models,
        "per_fold_metrics": per_fold,
        "improvements_vs_population_only": improvements_vs_pop,
        "paired_bootstrap_vs_population_only": boot_vs_pop,
        "boot_eb_vs_d01_ll": paired_participant_bootstrap(
            y,
            preds["fit_delta_group_eb"],
            preds["fit_delta_iso_0_01"],
            users,
            metric="log_loss",
            n_boot=n_boot,
        ),
        "boot_rec_vs_d01_ll": paired_participant_bootstrap(
            y,
            preds["fit_delta_recency_hl100"],
            preds["fit_delta_iso_0_01"],
            users,
            metric="log_loss",
            n_boot=n_boot,
        ),
        "boot_tuned_vs_d01_ll": paired_participant_bootstrap(
            y,
            preds["fit_delta_iso_inner_tuned"],
            preds["fit_delta_iso_0_01"],
            users,
            metric="log_loss",
            n_boot=n_boot,
        ),
        "best_variant_by_log_loss": best_by_ll,
        "best_variant_by_participant_macro_log_loss": best_by_macro_ll,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def _reconcile_duplicate_pairs(
    raw: pd.DataFrame,
    folds: list[Any],
    dup_groups: dict[str, list[object]],
    primary_rows: np.ndarray,
) -> dict[str, Any]:
    """Explain exact duplicate GameID pairs [12, 13] and [19, 20] and 37 vs 40 reconciliation."""
    is_first_ord = ~raw.duplicated(
        subset=["SubjID", "ordered_gamble_sig"], keep="first"
    )
    is_first_canon = ~raw.duplicated(
        subset=["SubjID", "canon_unordered_sig"], keep="first"
    )
    ord_eq_canon_all = bool((is_first_ord == is_first_canon).all())

    primary_df = raw.iloc[primary_rows].copy()
    primary_df["is_first_canon"] = is_first_canon.iloc[primary_rows].to_numpy()
    n_non_first_in_primary = int((~primary_df["is_first_canon"]).sum())

    pair_details: list[dict[str, Any]] = []
    total_within_fold_dups = 0
    total_first_at_ps0 = 0
    for sig_key, gids in sorted(dup_groups.items(), key=lambda kv: str(kv[1])):
        in_val_folds = [int(f.fold) for f in folds if sig_key in set(f.val_signatures)]
        pair_all_pg0 = raw[
            (raw["ordered_gamble_sig"] == sig_key) & (raw["prior_game_count"] == 0)
        ]
        fold_breakdowns: list[dict[str, Any]] = []
        for fi in in_val_folds:
            vu_set = {int(u) for u in folds[fi].val_users}
            sub = pair_all_pg0[pair_all_pg0["SubjID"].isin(vu_set)].sort_values(
                ["SubjID", "chrono_step"]
            )
            both_gt0 = 0
            first_ps0 = 0
            for _u, g in sub.groupby("SubjID"):
                ps_vals = g["prior_subj_count"].tolist()
                if len(ps_vals) == 2:
                    if ps_vals[0] == 0 and ps_vals[1] > 0:
                        first_ps0 += 1
                    elif ps_vals[0] > 0 and ps_vals[1] > 0:
                        both_gt0 += 1
            total_within_fold_dups += both_gt0
            total_first_at_ps0 += first_ps0
            fold_breakdowns.append(
                {
                    "fold": fi,
                    "n_val_users": len(vu_set),
                    "both_exposures_at_ps_gt_0": both_gt0,
                    "first_at_ps_eq_0_second_at_ps_gt_0": first_ps0,
                    "total_non_first_rows_in_primary": both_gt0 + first_ps0,
                }
            )
        pair_details.append(
            {
                "game_ids": [int(x) for x in gids],
                "ordered_sig": sig_key,
                "val_folds": in_val_folds,
                "fold_breakdowns": fold_breakdowns,
            }
        )

    return {
        "is_first_ord_equals_is_first_canon_all_dev_rows": ord_eq_canon_all,
        "primary_targets": len(primary_rows),
        "strict_first_exposure_targets": int(primary_df["is_first_canon"].sum()),
        "excluded_non_first_rows": n_non_first_in_primary,
        "within_fold_duplicate_pairs_both_ps_gt_0": total_within_fold_dups,
        "pairs_with_first_exposure_at_ps_eq_0_and_second_at_ps_gt_0": total_first_at_ps0,
        "reconciliation_equation": (
            f"{total_within_fold_dups} (both exposures at ps>0) + "
            f"{total_first_at_ps0} (first exposure at ps==0, second at ps>0) = "
            f"{total_within_fold_dups + total_first_at_ps0} excluded rows"
        ),
        "duplicate_pairs": pair_details,
    }


def _build_pop_x72(
    ctx_df: pd.DataFrame, beh_df: pd.DataFrame
) -> tuple[np.ndarray, list[str]]:
    """Build exact 72-feature population matrix (R0_CTX_BEH_ECON_72) and ordered names."""
    r0_40 = [
        c for c in CPC18_CONTEXT_FEATURE_COLUMNS if c not in CPC18_DROPPED_DUP_COLS_106
    ]
    f72 = r0_40 + list(ALL_BEH_ECON_COLS)
    X_72 = np.concatenate(
        [
            ctx_df[r0_40].to_numpy(dtype=np.float32),
            beh_df[list(ALL_BEH_ECON_COLS)].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    return X_72, f72


def run_corrected_protocol_c_evaluation(
    *,
    output_dir: Path,
    authorization: Any,
    nested_cache_dir: Path = DEFAULT_NESTED_CACHE_DIR,
    generate_nested_cache: bool = False,
    n_inner_splits: int = DEFAULT_INNER_SPLITS,
    n_boot: int = 2000,
) -> dict[str, Any]:
    require_training_authorization(TASK_NAME, authorization)
    _ensure_new_output_dir(output_dir)

    t_start = time.perf_counter()
    git_head, dirty_files = _git_info()

    raw, ctx_df, beh_df, Z = _load_cpc18_dev()
    X_72, f72 = _build_pop_x72(ctx_df, beh_df)
    feature_schema_hash = hash_sequence(f72)
    dataset_sha = compute_sha256(ML_ROOT / "data/external/cpc18/all_cpc18_raw_data.csv")
    part_manifest_sha = compute_sha256(
        ML_ROOT / "reports/datasets/CPC18_PARTITION_MANIFEST.csv"
    )
    folds, dup_groups = build_crossed_participant_game_splits(
        raw, n_splits=5, seed=SEED
    )
    y = raw["B"].to_numpy(dtype=np.int8)
    ps = raw["prior_subj_count"].to_numpy(dtype=np.int32)
    pg = raw["prior_game_count"].to_numpy(dtype=np.int32)
    is_pg0 = pg == 0
    ordered_sigs = raw["ordered_gamble_sig"].to_numpy(dtype=object)
    chrono_steps = extract_verified_chrono_array(raw)
    is_first_canon = ~raw.duplicated(
        subset=["SubjID", "canon_unordered_sig"], keep="first"
    ).to_numpy(dtype=bool)
    user_idx_map: dict[int, np.ndarray] = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in raw.groupby("SubjID", sort=False)
    }

    _p_pop_a_unused, p_pop_c_by_fold, cache_audit = validate_pop_oof_cache(
        raw,
        folds,
        ordered_sigs=ordered_sigs,
        user_idx_map=user_idx_map,
        pg=pg,
        ps=ps,
    )
    del _p_pop_a_unused  # Protocol C NEVER uses Protocol A OOF offsets anywhere!

    opt_stats_by_phase: dict[str, OptimizerStats] = {
        "inner_tune_iso_and_recency": OptimizerStats(),
        "eval_fit_delta_iso_0_01": OptimizerStats(),
        "eval_fit_delta_iso_inner_tuned": OptimizerStats(),
        "eval_fit_delta_group_eb": OptimizerStats(),
        "eval_fit_delta_recency_hl100": OptimizerStats(),
    }

    eval_rows: list[int] = []
    ev_users: list[int] = []
    ev_folds: list[int] = []
    ev_y: list[int] = []
    ev_hist_lens: list[int] = []
    preds_acc: dict[str, list[float]] = {v: [] for v in VARIANTS}
    selected_pvs: list[float] = []
    selected_pvs_rec: list[float] = []
    group_vars_by_fold: list[dict[str, float]] = []
    join_audits: list[dict[str, Any]] = []
    inner_pop_audit: list[dict[str, Any]] = []
    inner_tune_counts: list[dict[str, Any]] = []
    total_refs = 0

    for fi, f in enumerate(folds):
        t_fold = time.perf_counter()
        stds = fit_sd_scale(Z[f.protocol_c_train_idx])
        Zs = scale_antisymmetric_diff(Z, stds)
        p_pop_f = p_pop_c_by_fold[fi]

        outer_tr_idx, inner_specs = build_outer_train_inner_splits(
            raw, f, n_inner_splits=n_inner_splits, seed=SEED
        )
        prov_kwargs: dict[str, Any] = {
            "dataset_id": "cpc18_dev_787",
            "dataset_sha256": dataset_sha,
            "dev_partition_id": "train_val_787",
            "partition_manifest_sha256": part_manifest_sha,
            "feature_schema_hash": feature_schema_hash,
            "preprocessing_config": POP_PREPROC_CONFIG,
            "population_model_config": POP_MODEL_CONFIG,
        }
        expected_prov = build_nested_cache_provenance(
            outer_fold_id=fi,
            outer_train_users=[int(u) for u in f.train_users],
            outer_val_users=[int(u) for u in f.val_users],
            outer_train_signatures=list(f.train_signatures),
            outer_val_signatures=list(f.val_signatures),
            outer_train_row_idx=outer_tr_idx,
            inner_specs=inner_specs,
            labels_sha256=hash_array_values(y[outer_tr_idx]),
            random_seed=SEED,
            **prov_kwargs,
        )

        if generate_nested_cache:

            def _fit_blend(
                X_tr: np.ndarray,
                y_tr: np.ndarray,
                X_pr: np.ndarray,
                sp: NestedInnerFoldSpec,
            ) -> np.ndarray:
                in_seed = SEED + sp.outer_fold * 100 + sp.inner_fold
                t_in = time.perf_counter()
                mx, dx = _fit_xgb(
                    X_tr, y_tr, n_estimators=350, max_depth=5, lr=0.04, seed=in_seed
                )
                mc, dc = _fit_cb(
                    X_tr, y_tr, iterations=500, depth=6, lr=0.045, seed=in_seed
                )
                in_elapsed = round(time.perf_counter() - t_in, 2)
                inner_pop_audit.append(
                    {
                        "outer_fold": sp.outer_fold,
                        "inner_fold": sp.inner_fold,
                        "n_fit_rows": len(X_tr),
                        "n_pred_rows": len(X_pr),
                        "xgb_device": dx,
                        "cb_device": dc,
                        "cpu_fallback": dx != "cuda" or dc != "GPU",
                        "elapsed_sec": in_elapsed,
                    }
                )
                print(
                    f"[{now_ist_str()}]   Inner fit outer={sp.outer_fold} inner={sp.inner_fold} "
                    f"fit={len(X_tr)} pred={len(X_pr)} xgb={dx} cb={dc} ({in_elapsed:.2f}s)",
                    flush=True,
                )
                return (
                    0.5 * mx.predict_proba(X_pr)[:, 1]
                    + 0.5 * mc.predict_proba(X_pr)[:, 1]
                )

            nbundle: NestedOffsetBundle = generate_nested_inner_offsets(
                ordered_df=raw,
                X=X_72,
                y=y,
                is_pg0=is_pg0,
                outer_fold=f,
                expected_provenance_kwargs=prov_kwargs,
                fit_predict_fn=_fit_blend,
                authorization=authorization,
                task_name=TASK_NAME,
                n_inner_splits=n_inner_splits,
                seed=SEED,
            )
            save_nested_offset_cache(nested_cache_dir, nbundle)
        else:
            nbundle = load_nested_offset_cache(
                nested_cache_dir,
                expected_outer_fold=fi,
                expected_n_rows=len(raw),
                expected_outer_train_idx=outer_tr_idx,
                expected_provenance=expected_prov,
                expected_inner_specs=inner_specs,
            )

        # Strictly isolated inner tuning (iso + independent recency) & EB variance estimation
        with track_optimizer(opt_stats_by_phase["inner_tune_iso_and_recency"]):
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
        inner_tune_counts.append(
            {
                "outer_fold": fi,
                "n_inner_eval_targets": int(tuned["n_inner_eval_targets"]),
                "n_eb_users": int(tuned["n_eb_users"]),
                "best_prior_var_iso": best_pv,
                "best_prior_var_recency": best_pv_rec,
                "best_inner_ll_iso": tuned["best_inner_ll_iso"],
                "best_inner_ll_recency": tuned["best_inner_ll_recency"],
            }
        )
        print(
            f"[{now_ist_str()}] Outer f{fi}: inner_eval_targets={tuned['n_inner_eval_targets']} "
            f"eb_users={tuned['n_eb_users']} pv_iso={best_pv} pv_rec={best_pv_rec}",
            flush=True,
        )

        # Exact corrected Protocol C target & strictly-prior history selection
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
            total_refs += len(hist)
            with track_optimizer(opt_stats_by_phase["eval_fit_delta_iso_0_01"]):
                d01 = fit_delta(Zs[hist], y[hist], p_pop_f[hist], prior_var=0.01)
            if best_pv == 0.01:
                d_t = d01
            else:
                with track_optimizer(
                    opt_stats_by_phase["eval_fit_delta_iso_inner_tuned"]
                ):
                    d_t = fit_delta(Zs[hist], y[hist], p_pop_f[hist], prior_var=best_pv)
            with track_optimizer(opt_stats_by_phase["eval_fit_delta_group_eb"]):
                d_eb = fit_delta(Zs[hist], y[hist], p_pop_f[hist], sigma_inv=sinv_eb)
            ages = np.arange(len(hist), 0, -1, dtype=np.float64)
            w_rec = np.exp(-math.log(2.0) * ages / DEFAULT_RECENCY_HALF_LIFE)
            with track_optimizer(opt_stats_by_phase["eval_fit_delta_recency_hl100"]):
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
            ev_users.append(int(vu))
            ev_folds.append(int(fi))
            ev_y.append(int(y[ri]))
            ev_hist_lens.append(len(hist))
            preds_acc["population_only"].append(float(p0[0]))
            preds_acc["fit_delta_iso_0_01"].append(
                float(predict_with_delta(z0, p0, d01)[0])
            )
            preds_acc["fit_delta_iso_inner_tuned"].append(
                float(predict_with_delta(z0, p0, d_t)[0])
            )
            preds_acc["fit_delta_group_eb"].append(
                float(predict_with_delta(z0, p0, d_eb)[0])
            )
            preds_acc["fit_delta_recency_hl100"].append(
                float(predict_with_delta(z0, p0, d_rec)[0])
            )
        print(
            f"[{now_ist_str()}] Outer f{fi} COMPLETE: targets={c_audit['matched_targets']} "
            f"refs={c_audit['history_refs']} ({time.perf_counter() - t_fold:.2f}s)",
            flush=True,
        )

    rows_arr = np.asarray(eval_rows, dtype=np.int64)
    y_arr = np.asarray(ev_y, dtype=np.int8)
    u_arr = np.asarray(ev_users, dtype=np.int64)
    f_arr = np.asarray(ev_folds, dtype=np.int64)
    hl_arr = np.asarray(ev_hist_lens, dtype=np.int64)
    preds_arr = {v: np.asarray(preds_acc[v], dtype=np.float64) for v in VARIANTS}

    # Verify mandatory primary invariants (identical target set across all variants)
    assert len(rows_arr) == 4467, f"Expected 4467 primary targets, got {len(rows_arr)}"
    assert len(np.unique(rows_arr)) == 4467, "Duplicate primary target row IDs!"
    assert len(np.unique(u_arr)) == 787, (
        f"Expected 787 primary participants, got {len(np.unique(u_arr))}"
    )
    assert all(len(preds_arr[v]) == 4467 for v in VARIANTS)
    assert total_refs == 1317120, f"Expected 1317120 history refs, got {total_refs}"
    assert sum(a["missing_targets"] for a in join_audits) == 0
    assert sum(a["extra_targets"] for a in join_audits) == 0
    assert sum(a["chrono_violations"] for a in join_audits) == 0

    opt_stats_dict = {k: v.to_dict() for k, v in opt_stats_by_phase.items()}
    elapsed = time.perf_counter() - t_start

    primary_summary = _summarize_subset(
        "corrected_protocol_c_primary_pg0_ps_gt_0",
        y=y_arr,
        users=u_arr,
        fold_ids=f_arr,
        preds=preds_arr,
        selected_pvs=selected_pvs,
        group_vars_by_fold=group_vars_by_fold,
        join_audits=join_audits,
        optimizer_stats=opt_stats_dict,
        total_history_refs=total_refs,
        elapsed_sec=elapsed,
        n_boot=n_boot,
    )

    # Strict first-exposure robustness check (pure target subset; identical strictly-prior history per target)
    dup_recon = _reconcile_duplicate_pairs(raw, folds, dup_groups, rows_arr)
    strict_mask = is_first_canon[rows_arr]
    strict_refs = int(hl_arr[strict_mask].sum())
    assert int(strict_mask.sum()) == 4427, (
        f"Expected 4427 strict first-exposure targets, got {int(strict_mask.sum())}"
    )
    assert strict_refs == 1306450, (
        f"Expected 1306450 strict first-exposure history refs, got {strict_refs}"
    )
    assert len(np.unique(u_arr[strict_mask])) == 787
    strict_preds = {v: preds_arr[v][strict_mask] for v in VARIANTS}
    strict_summary = _summarize_subset(
        "corrected_protocol_c_strict_first_exposure",
        y=y_arr[strict_mask],
        users=u_arr[strict_mask],
        fold_ids=f_arr[strict_mask],
        preds=strict_preds,
        selected_pvs=selected_pvs,
        group_vars_by_fold=group_vars_by_fold,
        join_audits=join_audits,
        optimizer_stats=opt_stats_dict,
        total_history_refs=strict_refs,
        elapsed_sec=elapsed,
        n_boot=n_boot,
    )
    strict_summary["duplicate_pair_reconciliation"] = dup_recon
    strict_summary["reused_primary_per_target_predictions"] = True
    strict_summary["history_definition_unchanged_for_retained_targets"] = True

    # Historical comparison block (different target populations explicitly flagged!)
    hist_pers = json.loads(HISTORICAL_PERS_PATH.read_text(encoding="utf-8"))
    hist_c = hist_pers["protocol_C_corrected_all_past_fit_delta"]

    # Write CSV comparison table
    csv_path = output_dir / "metrics_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "population",
                "comparable_target_set",
                "variant",
                "n_targets",
                "n_users",
                "history_refs",
                "accuracy",
                "log_loss",
                "participant_macro_log_loss",
                "brier",
                "ece",
                "delta_ll_vs_pop",
                "delta_acc_vs_pop",
            ]
        )
        for pop_name, block, refs_val, note in (
            (
                "historical_prefix_unordered_join",
                hist_c["models"],
                hist_c["eligible_history_refs"],
                "DIFFERENT_TARGET_SET_2843",
            ),
            (
                "corrected_primary_pg0_ps_gt_0",
                primary_summary["models"],
                total_refs,
                "PRIMARY_4467",
            ),
            (
                "corrected_strict_first_exposure",
                strict_summary["models"],
                strict_refs,
                f"STRICT_FIRST_EXPOSURE_{int(strict_mask.sum())}",
            ),
        ):
            pop_ll = float(block["population_only"]["log_loss"])
            pop_acc = float(block["population_only"]["accuracy"])
            for v in VARIANTS:
                m = block[v]
                writer.writerow(
                    [
                        pop_name,
                        note,
                        v,
                        m["n_obs"],
                        m["n_users"],
                        refs_val,
                        m["accuracy"],
                        m["log_loss"],
                        m["participant_macro_log_loss"],
                        m["brier"],
                        m["ece"],
                        round(float(m["log_loss"]) - pop_ll, 6),
                        round(float(m["accuracy"]) - pop_acc, 6),
                    ]
                )

    run_manifest = {
        "issue": "03_protocol_c_corrected_rerun",
        "created_ist": now_ist_str(),
        "git_head": git_head,
        "git_dirty_files": dirty_files,
        "seed": SEED,
        "prob_eps": PROB_EPS,
        "ece_definition": ECE_DEFINITION,
        "prior_var_grid": list(PRIOR_VAR_GRID),
        "delta_diff_names": list(DELTA_DIFF_NAMES),
        "delta_group_map": {k: list(v) for k, v in DELTA_GROUP_MAP.items()},
        "n_bootstrap": n_boot,
        "gpu": _get_gpu_info(),
        "dependencies": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "source_sha256": {
            rel: compute_sha256(ML_ROOT / rel)
            for rel in (
                "training/phase01_5_0_3c_protocol_c_rerun.py",
                "training/phase01_5_0_3c_runner.py",
                "src/training/protocol_c_nested.py",
                "src/features/cpc18_temporal.py",
                "src/features/cpc18_k_protocols.py",
                "src/models/delta_personalizer.py",
            )
        },
        "protocol_c_inner_isolation": NESTED_CACHE_SOURCE,
        "nested_cache_dir": str(nested_cache_dir),
        "n_inner_splits": int(n_inner_splits),
        "selected_prior_vars_recency_by_fold": selected_pvs_rec,
        "inner_pop_audit": inner_pop_audit,
        "inner_tune_counts": inner_tune_counts,
        "xgb_fit_count": len(inner_pop_audit),
        "cb_fit_count": len(inner_pop_audit),
        "cpu_fallback_count": sum(1 for x in inner_pop_audit if x["cpu_fallback"]),
        "input_hashes": {
            "pop_oof_cache.npz": compute_sha256(CACHE_PATH),
            "frozen_run_manifest.json": compute_sha256(HISTORICAL_MANIFEST_PATH),
            "historical_cpc18_personalization_summary.json": compute_sha256(
                HISTORICAL_PERS_PATH
            ),
            "CPC18_PARTITION_MANIFEST.csv": compute_sha256(
                ML_ROOT / "reports/datasets/CPC18_PARTITION_MANIFEST.csv"
            ),
            "all_cpc18_raw_data.csv": compute_sha256(
                ML_ROOT / "data/external/cpc18/all_cpc18_raw_data.csv"
            ),
        },
        "evaluated_counts": {
            "primary_targets": len(y_arr),
            "primary_history_refs": total_refs,
            "strict_first_exposure_targets": int(strict_mask.sum()),
            "strict_first_exposure_history_refs": strict_refs,
        },
        "elapsed_sec": round(elapsed, 2),
        "sealed_test_accessed": False,
        "population_models_retrained": False,
        "production_promoted": False,
    }

    atomic_write_json(
        output_dir / "corrected_protocol_c_summary.json",
        primary_summary,
        keep_backup=False,
    )
    atomic_write_json(
        output_dir / "strict_first_exposure_summary.json",
        strict_summary,
        keep_backup=False,
    )
    atomic_write_json(
        output_dir / "validation_audit.json", cache_audit, keep_backup=False
    )
    atomic_write_json(output_dir / "run_manifest.json", run_manifest, keep_backup=False)
    np.savez_compressed(
        output_dir / "per_target_predictions.npz",
        row_idx=rows_arr,
        y=y_arr,
        users=u_arr,
        folds=f_arr,
        hist_lens=hl_arr,
        strict_first_mask=strict_mask,
        **{f"p_{v}": preds_arr[v] for v in VARIANTS},
    )

    # Write concise execution_summary.md
    lines = [
        "# Protocol C Corrected Evaluation Summary (Issue 03)",
        "",
        f"- **Created:** `{run_manifest['created_ist']}`",
        f"- **Git HEAD:** `{git_head}`",
        f"- **Primary targets / refs:** `{len(y_arr)}` / `{total_refs}` (`0` missing, `0` extra, `0` chronology violations)",
        f"- **Strict first-exposure targets / refs:** `{int(strict_mask.sum())}` / `{strict_refs}`",
        f"- **37 vs 40 reconciliation:** {dup_recon['reconciliation_equation']}",
        f"- **Best primary variant (log loss):** `{primary_summary['best_variant_by_log_loss']}`",
        f"- **Runtime:** `{elapsed:.2f}s`",
        f"- **ECE definition:** {ECE_DEFINITION}",
        "",
        "## Primary Corrected Metrics (`4,467` targets, `1,317,120` refs)",
        "",
        "| Variant | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop | ΔAcc vs pop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in VARIANTS:
        m = primary_summary["models"][v]
        if v == "population_only":
            dll, dacc = "0.000000", "0.000000"
        else:
            imp = primary_summary["improvements_vs_population_only"][v]
            dll = f"{imp['delta_log_loss']:+.6f}"
            dacc = f"{imp['delta_accuracy']:+.6f}"
        lines.append(
            f"| `{v}` | {m['accuracy']:.6f} | {m['log_loss']:.6f} | "
            f"{m['participant_macro_log_loss']:.6f} | {m['brier']:.6f} | "
            f"{m['ece']:.6f} | {dll} | {dacc} |"
        )
    lines.extend(
        [
            "",
            "## Strict First-Exposure Metrics",
            "",
            "| Variant | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop | ΔAcc vs pop |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for v in VARIANTS:
        m = strict_summary["models"][v]
        if v == "population_only":
            dll, dacc = "0.000000", "0.000000"
        else:
            imp = strict_summary["improvements_vs_population_only"][v]
            dll = f"{imp['delta_log_loss']:+.6f}"
            dacc = f"{imp['delta_accuracy']:+.6f}"
        lines.append(
            f"| `{v}` | {m['accuracy']:.6f} | {m['log_loss']:.6f} | "
            f"{m['participant_macro_log_loss']:.6f} | {m['brier']:.6f} | "
            f"{m['ece']:.6f} | {dll} | {dacc} |"
        )
    (output_dir / "execution_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    return {
        "output_dir": str(output_dir),
        "primary": primary_summary,
        "strict_first_exposure": strict_summary,
        "cache_audit": cache_audit,
        "run_manifest": run_manifest,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated nested Protocol C fit_delta rerun (Prompt 06)."
    )
    parser.add_argument("--confirm-training", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--nested-cache-dir", type=Path, default=DEFAULT_NESTED_CACHE_DIR
    )
    parser.add_argument("--generate-nested-cache", action="store_true")
    parser.add_argument("--n-inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)

    auth = authorize_training(
        TASK_NAME,
        confirm=bool(args.confirm_training),
        source="cli_protocol_c_nested_rerun",
    )
    out = run_corrected_protocol_c_evaluation(
        output_dir=args.output_dir,
        authorization=auth,
        nested_cache_dir=args.nested_cache_dir,
        generate_nested_cache=bool(args.generate_nested_cache),
        n_inner_splits=int(args.n_inner_splits),
        n_boot=int(args.n_boot),
    )
    prim = out["primary"]
    print(
        f"DONE Protocol C corrected rerun: targets={prim['n_targets']} "
        f"refs={prim['eligible_history_refs']} best_ll={prim['best_variant_by_log_loss']} "
        f"elapsed={prim['elapsed_sec']}s -> {out['output_dir']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

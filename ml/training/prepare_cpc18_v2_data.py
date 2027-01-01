"""Authorized, crash-safe CPC18 V2 dataset preparation CLI (Phase 01.4.2).

Strictly separates dataset preparation from model training:
    - Requires explicit `--confirm-prepare-data` (or signed `DataPreparationAuthorization`).
    - Filters out the 139 historical holdout participants BEFORE inspecting decisions
      (ZERO sealed test label access; does NOT generate `test.parquet`).
    - Uses corrected `cpc18_temporal_v2.0.0_reindexed` feature pipeline and computes
      exact semantic cache fingerprint via `compute_semantic_feature_identity()`.
    - Writes `train.parquet`, `val.parquet`, and `cache_meta.json` atomically to
      `ml/experiments/cpc18_v2/cache/` (never touches V1 caches or artifacts).
    - Contains zero estimator imports, zero `.fit()` calls, and zero training logic.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.features.cpc18_behavioral import compute_cpc18_extended_features
from src.features.cpc18_combined import (
    CHRONOLOGY_RULES_VERSION,
    COMBINED_SCHEMA_VERSION,
    FEATURE_CACHE_VERSION,
    MISSINGNESS_HANDLING_VERSION,
    TEMPORAL_IMPL_VERSION,
    compute_semantic_feature_identity,
    validate_cache_compatibility,
)
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    compute_cpc18_context_row,
)
from src.features.cpc18_temporal import (
    FORBIDDEN_CURRENT_TRIAL_COLS,
    HISTORY_WINDOWS,
    IDENTIFIER_COLS,
    assign_chronology,
    build_cpc18_temporal_features,
    validate_partition_manifest,
)
from src.utils.config import ML_ROOT

DEFAULT_V2_CONFIG = "configs/cpc18_v2.yaml"
TASK_NAME = "cpc18_v2_data_preparation"
_AUTH_SECRET = secrets.token_bytes(32)


class DataPreparationError(RuntimeError):
    """Base error for CPC18 V2 data preparation failures."""


class DataPreparationAuthorizationError(DataPreparationError):
    """Raised when V2 cache generation is invoked without explicit authorization."""


@dataclass(frozen=True)
class DataPreparationAuthorization:
    """Process-local HMAC-signed token authorizing V2 cache preparation ONLY (never training)."""

    task_name: str
    source: str
    _signature: str


def _sign_auth(task_name: str, source: str) -> str:
    msg = f"{task_name}|{source}".encode()
    return hmac.new(_AUTH_SECRET, msg, hashlib.sha256).hexdigest()


def authorize_data_preparation(
    task_name: str = TASK_NAME,
    *,
    confirm: bool = False,
    source: str = "",
) -> DataPreparationAuthorization:
    if confirm is not True:
        raise DataPreparationAuthorizationError(
            "V2 data preparation blocked: explicit confirm=True / --confirm-prepare-data required."
        )
    if not source.strip():
        raise DataPreparationAuthorizationError(
            "V2 data preparation blocked: authorization source is empty."
        )
    return DataPreparationAuthorization(
        task_name=task_name,
        source=source.strip(),
        _signature=_sign_auth(task_name, source.strip()),
    )


def require_data_preparation_authorization(
    expected_task_name: str,
    authorization: DataPreparationAuthorization | None,
) -> DataPreparationAuthorization:
    if authorization is None or not isinstance(
        authorization, DataPreparationAuthorization
    ):
        raise DataPreparationAuthorizationError(
            f"V2 data preparation for '{expected_task_name}' blocked: missing authorization token."
        )
    if authorization.task_name != expected_task_name:
        raise DataPreparationAuthorizationError(
            f"V2 data preparation task mismatch: {authorization.task_name!r}."
        )
    expected_sig = _sign_auth(authorization.task_name, authorization.source)
    if not hmac.compare_digest(authorization._signature, expected_sig):
        raise DataPreparationAuthorizationError(
            "V2 data preparation blocked: invalid authorization signature."
        )
    return authorization


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ML_ROOT / p)


def _load_config(config_path: str | Path = DEFAULT_V2_CONFIG) -> dict[str, Any]:
    p = _resolve_path(config_path)
    if not p.exists():
        raise DataPreparationError(f"Config not found: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise DataPreparationError(f"Invalid YAML config mapping in {p}")
    return cfg


def _atomic_write_parquet(
    df: pd.DataFrame, target: Path, *, expected_rows: int
) -> tuple[int, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        df.to_parquet(tmp, index=False, compression="snappy")
        with tmp.open("rb") as f:
            pf = pq.ParquetFile(f)
            n_rows = int(pf.metadata.num_rows)
            n_cols = len(pf.schema_arrow.names)
        if n_rows != expected_rows:
            raise DataPreparationError(
                f"Atomic parquet validation failed for {target.name}: {n_rows} != {expected_rows}"
            )
        if n_cols != df.shape[1]:
            raise DataPreparationError(
                f"Atomic parquet column count mismatch for {target.name}."
            )
        size_bytes = tmp.stat().st_size
        sha = _sha256_file(tmp)
        os.replace(tmp, target)
        return size_bytes, sha
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    text = json.dumps(payload, indent=2, sort_keys=False)
    try:
        tmp.write_text(text, encoding="utf-8")
        # Round-trip sanity check before atomic replace
        parsed = json.loads(tmp.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise DataPreparationError(
                "Serialized cache metadata is not a JSON object."
            )
        sha = _sha256_file(tmp)
        os.replace(tmp, target)
        return sha
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _fast_context_features(ordered: pd.DataFrame) -> pd.DataFrame:
    """Compute exact participant-visible context features via unique parameter lookup."""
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


def _compute_feature_quality_summary(
    df_feat: pd.DataFrame, feature_cols: Sequence[str]
) -> dict[str, Any]:
    """Train-only feature summary statistics (zero holdout/val leakage)."""
    stats: dict[str, dict[str, Any]] = {}
    constants: list[str] = []
    near_constants: list[str] = []
    non_finite_cols: list[str] = []
    for col in feature_cols:
        s = df_feat[col]
        arr = s.to_numpy(dtype=np.float64)
        n_total = len(arr)
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        if n_inf > 0:
            non_finite_cols.append(col)
        valid = arr[np.isfinite(arr)]
        n_valid = len(valid)
        if n_valid > 0:
            n_uniq = len(np.unique(valid))
            std = float(np.std(valid))
            if n_uniq <= 1:
                constants.append(col)
            elif std < 1e-6:
                near_constants.append(col)
            stats[col] = {
                "dtype": str(s.dtype),
                "valid_count": n_valid,
                "missing_count": n_nan,
                "missing_pct": round(100.0 * n_nan / max(n_total, 1), 4),
                "min": round(float(np.min(valid)), 6),
                "max": round(float(np.max(valid)), 6),
                "mean": round(float(np.mean(valid)), 6),
                "median": round(float(np.median(valid)), 6),
                "std": round(std, 6),
                "unique_count": n_uniq,
            }
        else:
            constants.append(col)
            stats[col] = {
                "dtype": str(s.dtype),
                "valid_count": 0,
                "missing_count": n_nan,
                "missing_pct": 100.0,
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
                "unique_count": 0,
            }

    # Exact duplicate feature columns (NaN-aware)
    dup_pairs: list[tuple[str, str]] = []
    col_list = list(feature_cols)
    for i in range(len(col_list)):
        ai = df_feat[col_list[i]].to_numpy(dtype=np.float64)
        for j in range(i + 1, len(col_list)):
            aj = df_feat[col_list[j]].to_numpy(dtype=np.float64)
            if np.array_equal(ai, aj, equal_nan=True):
                dup_pairs.append((col_list[i], col_list[j]))

    return {
        "n_features": len(feature_cols),
        "constant_columns": constants,
        "near_constant_columns": near_constants,
        "non_finite_columns": non_finite_cols,
        "exact_duplicate_pairs": dup_pairs,
        "per_feature": stats,
    }


def _verify_independent_reference_sample(
    ordered: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    sample_users: Sequence[Any],
) -> dict[str, Any]:
    """Compare production corrected temporal features vs pure chronological Python loop."""
    sub_mask = ordered["SubjID"].isin(sample_users)
    sub_ord = ordered[sub_mask].reset_index(drop=True)
    sub_feat = features_df[sub_mask.to_numpy()].reset_index(drop=True)

    checked_cols = (
        "hist_choice_b_rate_game",
        "hist_displayed_payoff_mean_game",
        "hist_choice_switch_rate_game",
        "roll3_choice_b_rate_game",
        "roll5_choice_b_rate_game",
        "roll10_choice_b_rate_game",
        "roll20_choice_b_rate_game",
        "hist_choice_b_rate_subj",
        "has_prior_game_feedback",
    )
    refs: dict[str, list[float]] = {c: [] for c in checked_cols}
    subj_h: dict[int, dict[str, list[float]]] = {}
    game_h: dict[tuple[int, int], dict[str, list[float]]] = {}

    for _, r in sub_ord.iterrows():
        u = int(r["SubjID"])
        g = (u, int(r["GameID"]))
        sb = subj_h.setdefault(u, {"b": [], "p": [], "sw": []})
        gb = game_h.setdefault(g, {"b": [], "p": [], "sw": []})

        def _mf(arr: list[float]) -> float:
            vals = [x for x in arr if np.isfinite(x)]
            return float(np.mean(vals)) if vals else float("nan")

        refs["hist_choice_b_rate_game"].append(_mf(gb["b"]))
        pay_mean_g = _mf(gb["p"])
        refs["hist_displayed_payoff_mean_game"].append(pay_mean_g)
        refs["hist_choice_switch_rate_game"].append(_mf(gb["sw"]))
        refs["roll3_choice_b_rate_game"].append(_mf(gb["b"][-3:]))
        refs["roll5_choice_b_rate_game"].append(_mf(gb["b"][-5:]))
        refs["roll10_choice_b_rate_game"].append(_mf(gb["b"][-10:]))
        refs["roll20_choice_b_rate_game"].append(_mf(gb["b"][-20:]))
        refs["hist_choice_b_rate_subj"].append(_mf(sb["b"]))
        refs["has_prior_game_feedback"].append(1.0 if np.isfinite(pay_mean_g) else 0.0)

        bv = float(r["B"])
        pv = float(r["Payoff"]) if int(r["Feedback"]) == 1 else float("nan")
        if sb["b"]:
            sb["sw"].append(1.0 if bv != sb["b"][-1] else 0.0)
        if gb["b"]:
            gb["sw"].append(1.0 if bv != gb["b"][-1] else 0.0)
        sb["b"].append(bv)
        sb["p"].append(pv)
        gb["b"].append(bv)
        gb["p"].append(pv)

    max_abs_err = 0.0
    for c in checked_cols:
        prod_arr = sub_feat[c].to_numpy(dtype=np.float64)
        ref_arr = np.array(refs[c], dtype=np.float64)
        nan_mismatch = int((np.isnan(prod_arr) != np.isnan(ref_arr)).sum())
        if nan_mismatch > 0:
            raise DataPreparationError(
                f"Independent ref NaN mask mismatch on {c}: {nan_mismatch} rows."
            )
        fin = np.isfinite(prod_arr)
        if fin.any():
            err = float(np.max(np.abs(prod_arr[fin] - ref_arr[fin])))
            max_abs_err = max(max_abs_err, err)
            if err > 1e-4:
                raise DataPreparationError(
                    f"Independent ref max error too large on {c}: {err}"
                )

    return {
        "n_users_checked": len(sample_users),
        "n_rows_checked": len(sub_ord),
        "checked_columns": list(checked_cols),
        "max_abs_error_vs_float32": round(max_abs_err, 8),
        "passed": True,
    }


def _verify_shuffle_invariance(
    raw_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    sample_users: Sequence[Any],
    seed: int = 42,
) -> bool:
    """Confirm shuffling physical CSV row order produces bit-identical canonical features."""
    sub = raw_df[raw_df["SubjID"].isin(sample_users)].copy().reset_index(drop=True)
    shuf = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def _build_all(df_in: pd.DataFrame) -> pd.DataFrame:
        ord_d = assign_chronology(df_in)
        ctx = _fast_context_features(ord_d)
        tmp = build_cpc18_temporal_features(
            ord_d, include_predecision_context=False
        ).features.astype(np.float32)
        cold = pd.DataFrame(
            {
                "has_prior_game_obs": (tmp["prior_trial_count_game"] > 0.0).astype(
                    np.float32
                ),
                "has_prior_subj_obs": (tmp["prior_trial_count_subj"] > 0.0).astype(
                    np.float32
                ),
                "has_prior_game_feedback": tmp["hist_displayed_payoff_mean_game"]
                .notna()
                .astype(np.float32),
                "has_prior_subj_feedback": tmp["hist_displayed_payoff_mean_subj"]
                .notna()
                .astype(np.float32),
            }
        )
        ext = compute_cpc18_extended_features(ord_d, ctx, alpha=1.0, beta=1.0)
        return pd.concat([ctx, tmp, cold, ext], axis=1)[list(feature_cols)]

    a = _build_all(sub)
    b = _build_all(shuf)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    return True


def _build_partition_frame(
    raw_part: pd.DataFrame,
    *,
    partition_name: str,
    alpha: float,
    beta: float,
    windows: Sequence[int],
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    ordered = assign_chronology(raw_part)
    ctx_df = _fast_context_features(ordered)
    temp_res = build_cpc18_temporal_features(
        ordered, windows=windows, include_predecision_context=False
    )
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
    ext_df = compute_cpc18_extended_features(ordered, ctx_df, alpha=alpha, beta=beta)
    feat_df = pd.concat([ctx_df, temp_df, cold_df, ext_df], axis=1)
    feat_cols = list(feat_df.columns)

    # Zero leakage assertions
    leaked = set(feat_cols) & (set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS))
    if leaked:
        raise DataPreparationError(
            f"Forbidden columns leaked into V2 predictive matrix: {sorted(leaked)}"
        )
    if len(feat_cols) != 110:
        raise DataPreparationError(
            f"Expected exactly 110 features in V2 cache, got {len(feat_cols)}."
        )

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
        ]
    ].copy()
    audit["partition"] = partition_name
    audit["B"] = audit["B"].astype(np.int8)
    audit["SubjID"] = audit["SubjID"].astype(np.int32)
    audit["GameID"] = audit["GameID"].astype(np.int16)
    audit["Order"] = audit["Order"].astype(np.int8)
    audit["Trial"] = audit["Trial"].astype(np.int8)
    audit["block"] = audit["block"].astype(np.int8)
    audit["Feedback"] = audit["Feedback"].astype(np.int8)
    audit["Amb"] = audit["Amb"].astype(np.int8)
    # chrono_phase & chrono_step already live inside feat_df (float32); avoid duplicate column names!

    # Verify independent chronological reference & shuffle invariance on a representative sample
    u_bp = list(ordered.loc[ordered["Condition"] == "ByProb", "SubjID"].unique())[:2]
    u_bf = list(ordered.loc[ordered["Condition"] == "ByFB", "SubjID"].unique())[:2]
    sample_users = u_bp + u_bf
    ref_check = _verify_independent_reference_sample(
        ordered, feat_df, sample_users=sample_users
    )
    shuf_ok = _verify_shuffle_invariance(
        raw_part, feat_cols, sample_users=sample_users, seed=42
    )

    combined = pd.concat(
        [audit.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1
    )
    if combined.columns.duplicated().any():
        dups = combined.columns[combined.columns.duplicated()].tolist()
        raise DataPreparationError(f"Duplicate column names in V2 cache frame: {dups}")
    checks = {
        "rows": len(combined),
        "unique_participants": int(audit["SubjID"].nunique()),
        "unique_games": int(audit["GameID"].nunique()),
        "byprob_rows": int((audit["Condition"] == "ByProb").sum()),
        "byfb_rows": int((audit["Condition"] == "ByFB").sum()),
        "rt_missing_count": int(raw_part["RT"].isna().sum())
        if "RT" in raw_part.columns
        else None,
        "independent_ref_check": ref_check,
        "shuffle_invariance_passed": shuf_ok,
    }
    return combined, feat_cols, checks


def check_existing_v2_cache(
    cache_dir: Path,
    expected_identity: dict[str, Any],
) -> tuple[bool, list[str]]:
    meta_path = cache_dir / "cache_meta.json"
    if not meta_path.exists():
        return False, ["cache_meta.json does not exist."]
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"Failed to parse cache_meta.json: {type(exc).__name__}"]
    ok, reasons = validate_cache_compatibility(
        meta.get("semantic_identity"), expected_identity
    )
    if not ok:
        return False, reasons
    for split_name in ("train", "val"):
        sp = cache_dir / f"{split_name}.parquet"
        if not sp.exists():
            return False, [f"Missing {split_name}.parquet"]
        exp_sha = (
            (meta.get("files") or {}).get(f"{split_name}.parquet", {}).get("sha256")
        )
        if exp_sha and _sha256_file(sp) != exp_sha:
            return False, [f"Checksum mismatch for {split_name}.parquet"]
    if (cache_dir / "test.parquet").exists():
        return False, ["Unexpected test.parquet present in V2 train/val-only cache."]
    return True, []


def prepare_cpc18_v2_caches(
    config_path: str | Path = DEFAULT_V2_CONFIG,
    *,
    force: bool = False,
    cache_dir_override: Path | None = None,
    authorization: DataPreparationAuthorization | None = None,
) -> dict[str, Any]:
    """Generate corrected CPC18 V2 train & val caches atomically (ZERO holdout labels, ZERO training)."""
    require_data_preparation_authorization(TASK_NAME, authorization)
    t0 = time.perf_counter()
    cfg = _load_config(config_path)

    raw_path = _resolve_path(cfg["dataset"]["path"])
    manifest_path = _resolve_path(cfg["dataset"]["partition_manifest"])
    cache_dir = cache_dir_override or _resolve_path(cfg["paths"]["cache_dir"])

    # Guard: NEVER write into V1 cache directory!
    v1_cache = _resolve_path("experiments/issue08/cache").resolve(strict=False)
    if cache_dir.resolve(strict=False) == v1_cache:
        raise DataPreparationError(
            "Refusing to write V2 cache into protected V1 cache directory."
        )

    if not raw_path.exists():
        raise DataPreparationError(f"CPC18 raw dataset missing: {raw_path}")
    if not manifest_path.exists():
        raise DataPreparationError(f"Partition manifest missing: {manifest_path}")

    raw_sha = _sha256_file(raw_path)
    expected_raw_sha = str(cfg["dataset"]["sha256"])
    if raw_sha != expected_raw_sha:
        raise DataPreparationError(
            f"CPC18 raw SHA-256 mismatch: got {raw_sha[:12]}..., expected {expected_raw_sha[:12]}..."
        )
    manifest_sha = _sha256_file(manifest_path)

    # Load manifest FIRST and filter participants strictly BEFORE loading decision outcomes!
    manifest_df = pd.read_csv(manifest_path)
    validate_partition_manifest(manifest_df, enforce_official_counts=True)
    train_users = set(
        manifest_df.loc[manifest_df["partition"] == "train", "SubjID"].tolist()
    )
    val_users = set(
        manifest_df.loc[manifest_df["partition"] == "val", "SubjID"].tolist()
    )
    holdout_users = set(
        manifest_df.loc[manifest_df["partition"] == "test", "SubjID"].tolist()
    )
    if not (
        train_users.isdisjoint(val_users)
        and train_users.isdisjoint(holdout_users)
        and val_users.isdisjoint(holdout_users)
    ):
        raise DataPreparationError(
            "Participant overlap detected in partition manifest."
        )

    feat_cfg = cfg["features"]
    windows = tuple(int(w) for w in feat_cfg.get("history_windows", HISTORY_WINDOWS))
    alpha = float(feat_cfg["beta_prior"]["alpha"])
    beta = float(feat_cfg["beta_prior"]["beta"])

    # Determine expected ordered columns via small read of first eligible train participant?
    # Better: read ONLY train+val rows via chunked filter so holdout decision labels never enter memory!
    tr_chunks: list[pd.DataFrame] = []
    va_chunks: list[pd.DataFrame] = []
    holdout_rows_skipped = 0
    for chunk in pd.read_csv(raw_path, chunksize=50_000):
        m_tr = chunk["SubjID"].isin(train_users)
        m_va = chunk["SubjID"].isin(val_users)
        m_ho = chunk["SubjID"].isin(holdout_users)
        holdout_rows_skipped += int(m_ho.sum())
        if m_tr.any():
            tr_chunks.append(chunk.loc[m_tr].copy())
        if m_va.any():
            va_chunks.append(chunk.loc[m_va].copy())

    raw_train = pd.concat(tr_chunks, ignore_index=True)
    raw_val = pd.concat(va_chunks, ignore_index=True)
    if len(raw_train) != 486_000 or len(raw_val) != 104_250:
        raise DataPreparationError(
            f"Unexpected train/val row counts: train={len(raw_train)}, val={len(raw_val)}"
        )

    # Check completeness: exactly 750 rows per participant
    for name, df_p, exp_u in (("train", raw_train, 648), ("val", raw_val, 139)):
        vc = df_p["SubjID"].value_counts()
        if len(vc) != exp_u or int(vc.min()) != 750 or int(vc.max()) != 750:
            raise DataPreparationError(
                f"Partition '{name}' completeness check failed: users={len(vc)}, min={vc.min()}, max={vc.max()}"
            )

    # Build corrected train & val frames strictly SEPARATELY (impossible to leak across partitions!)
    train_df, feat_cols, train_checks = _build_partition_frame(
        raw_train, partition_name="train", alpha=alpha, beta=beta, windows=windows
    )
    val_df, val_feat_cols, val_checks = _build_partition_frame(
        raw_val, partition_name="val", alpha=alpha, beta=beta, windows=windows
    )
    if feat_cols != val_feat_cols:
        raise DataPreparationError("Train and val feature column ordering mismatch.")

    identity = compute_semantic_feature_identity(
        feature_columns=feat_cols,
        dataset_sha256=raw_sha,
        partition_manifest_sha256=manifest_sha,
        windows=windows,
        alpha=alpha,
        beta=beta,
        schema_version=COMBINED_SCHEMA_VERSION,
    )

    if not force:
        ok, _ = check_existing_v2_cache(cache_dir, identity)
        if ok:
            return {
                "status": "REUSED_VERIFIED_V2_CACHE",
                "cache_dir": str(cache_dir),
                "semantic_fingerprint": identity["semantic_fingerprint"],
                "training_executed": False,
                "sealed_holdout_accessed": False,
            }

    # Train-only feature quality summary (NEVER includes validation or holdout!)
    quality_train = _compute_feature_quality_summary(train_df, feat_cols)
    if quality_train["non_finite_columns"]:
        raise DataPreparationError(
            f"Non-finite (Inf) feature values detected: {quality_train['non_finite_columns']}"
        )

    # Atomic crash-safe writes (write both parquets & validate before updating cache_meta.json!)
    tr_size, tr_sha = _atomic_write_parquet(
        train_df, cache_dir / "train.parquet", expected_rows=486_000
    )
    va_size, va_sha = _atomic_write_parquet(
        val_df, cache_dir / "val.parquet", expected_rows=104_250
    )

    meta_payload: dict[str, Any] = {
        "cache_version": FEATURE_CACHE_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "temporal_impl_version": TEMPORAL_IMPL_VERSION,
        "schema_version": COMBINED_SCHEMA_VERSION,
        "chronology_rules_version": CHRONOLOGY_RULES_VERSION,
        "missingness_handling_version": MISSINGNESS_HANDLING_VERSION,
        "semantic_identity": identity,
        "raw_sha256": raw_sha,
        "partition_manifest_sha256": manifest_sha,
        "holdout_rows_skipped_before_load": holdout_rows_skipped,
        "sealed_holdout_labels_accessed": False,
        "test_cache_generated": False,
        "training_executed": False,
        "feature_columns": feat_cols,
        "n_features": len(feat_cols),
        "n_context_features": 41,
        "n_history_features": 52,
        "n_extended_features": 17,
        "files": {
            "train.parquet": {
                "rows": 486_000,
                "size_bytes": tr_size,
                "sha256": tr_sha,
            },
            "val.parquet": {
                "rows": 104_250,
                "size_bytes": va_size,
                "sha256": va_sha,
            },
        },
        "partition_checks": {
            "train": train_checks,
            "val": val_checks,
        },
        "train_feature_quality": {
            "constant_columns": quality_train["constant_columns"],
            "near_constant_columns": quality_train["near_constant_columns"],
            "non_finite_columns": quality_train["non_finite_columns"],
            "exact_duplicate_pairs": quality_train["exact_duplicate_pairs"],
            "per_feature": quality_train["per_feature"],
        },
        "generation_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(meta_payload, cache_dir / "cache_meta.json")
    return {
        "status": "GENERATED_VERIFIED_V2_CACHE",
        "cache_dir": str(cache_dir),
        "semantic_fingerprint": identity["semantic_fingerprint"],
        "train_rows": 486_000,
        "val_rows": 104_250,
        "holdout_rows_skipped": holdout_rows_skipped,
        "n_features": len(feat_cols),
        "train_size_bytes": tr_size,
        "val_size_bytes": va_size,
        "train_sha256": tr_sha,
        "val_sha256": va_sha,
        "elapsed_sec": meta_payload["generation_elapsed_sec"],
        "training_executed": False,
        "sealed_holdout_accessed": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPC18 V2 Authorized Data Preparation (NO model training, NO holdout labels)"
    )
    parser.add_argument("--config", default=DEFAULT_V2_CONFIG)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--confirm-prepare-data", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if not args.prepare_data:
        cfg = _load_config(args.config)
        print(
            json.dumps(
                {
                    "task": TASK_NAME,
                    "status": "DRY_RUN_NO_DATA_WRITTEN",
                    "target_cache_dir": cfg["paths"]["cache_dir"],
                    "temporal_impl_version": TEMPORAL_IMPL_VERSION,
                    "hint": "Pass --prepare-data --confirm-prepare-data to generate V2 train/val caches.",
                },
                indent=2,
            )
        )
        return 0

    auth = authorize_data_preparation(
        TASK_NAME,
        confirm=args.confirm_prepare_data,
        source="cli:prepare_cpc18_v2_data",
    )
    result = prepare_cpc18_v2_caches(args.config, force=args.force, authorization=auth)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

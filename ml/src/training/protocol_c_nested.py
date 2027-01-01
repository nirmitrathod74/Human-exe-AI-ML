"""Strictly isolated nested inner-fold population offsets for Protocol C (Prompt 06).

Eliminates indirect outer-fold contamination caused by reusing Protocol A OOF
probabilities (`p_pop_a`) during Protocol C inner `prior_var` selection, recency
prior selection, and group-level empirical Bayes variance estimation.

Key guarantees:
    - Outer-validation participants AND outer-validation game groups (including
      `Amb == 0` mirror equivalents while preserving `Amb == 1` asymmetry) are
      completely excluded from every inner split, preprocessor fit, population fit,
      inner prior selection, and EB variance estimation.
    - Inner target eligibility vs prediction coverage are explicitly separated:
        * Prediction coverage (`inner_pred_row_idx`): ALL `outer_train_row_idx` rows
          of each inner fold's validation users (both inner `train_sigs` and
          `val_sigs`, all strictly inside `outer_fold.train_signatures`), so personal
          history offsets never drop permitted earlier training trials.
        * Inner target eligibility (for `prior_var` & recency prior selection):
          ONLY rows of `inner_val_users` belonging to `inner_fold.val_signatures`
          (unseen participant x unseen game, matching outer Protocol C!).
    - Inner `sd_scale_fn` fits strictly per inner fold on `sp.inner_train_row_idx`
      (never touching outer-val OR inner-val feature statistics!).
    - History selection uses explicit participant chronology comparison
      (`chrono_step` or `(Order, Trial)`), rejecting equal/duplicate/non-finite
      chronology keys rather than assuming row-index order equals time order.
    - Versioned provenance caches include `labels_sha256`, exact `inner_fold_id`
      assignment verification, atomic temp-file writes, and fail-closed validation.
    - Cache generation requires explicit training authorization. Zero real model
      fitting occurs on import or inside structural helpers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.cpc18_k_protocols import build_canonical_unordered_signature
from src.features.cpc18_temporal import (
    build_crossed_participant_game_splits,
    build_gamble_signatures,
)
from src.recovery.integrity import atomic_write_json
from src.utils.reproducibility import sha256_file
from training._cli_common import require_training_authorization

NESTED_CACHE_FORMAT_VERSION = "protocol_c_nested_offsets_v1.1.0"
NESTED_IMPL_VERSION = "1.1.0"
NESTED_CACHE_SOURCE = "protocol_c_nested_inner_oof"
DEFAULT_INNER_SPLITS = 3
DEFAULT_RECENCY_HALF_LIFE = 100.0
DEFAULT_NESTED_TASK_NAME = "protocol_c_nested_offsets"


class NestedOffsetError(ValueError):
    """Raised on nested-offset leakage, provenance mismatch, chronology, or cache corruption."""


def hash_index_array(idx: np.ndarray) -> str:
    """Deterministic SHA-256 hash of a sorted 1D integer index array."""
    arr = np.sort(np.asarray(idx, dtype=np.int64).ravel())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def hash_array_values(arr: np.ndarray) -> str:
    """Deterministic SHA-256 hash of a contiguous numeric array."""
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c_arr.dtype).encode("utf-8"))
    h.update(str(c_arr.shape).encode("utf-8"))
    h.update(c_arr.tobytes())
    return h.hexdigest()


def hash_sequence(items: Sequence[object]) -> str:
    """Deterministic SHA-256 hash of a sorted stringified sequence."""
    canonical = sorted(str(x) for x in items)
    payload = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_mapping(obj: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash of a JSON-serializable mapping."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_verified_chrono_array(
    df: pd.DataFrame, *, user_col: str = "SubjID"
) -> np.ndarray:
    """Extract a 1D float64 strictly-ordered chronology key per row and validate uniqueness per user.

    Prefers `chrono_step` when present; otherwise encodes `(Order, Trial)` into a
    strictly monotone composite key. Fails closed on missing, non-finite, or duplicate
    chronology keys within any participant.
    """
    if "chrono_step" in df.columns:
        raw_c = pd.to_numeric(df["chrono_step"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not bool(np.all(np.isfinite(raw_c))):
            raise NestedOffsetError(
                "Non-finite or missing values in 'chrono_step' column."
            )
        chrono = raw_c
    elif "Order" in df.columns and "Trial" in df.columns:
        ord_v = pd.to_numeric(df["Order"], errors="coerce").to_numpy(dtype=np.float64)
        tri_v = pd.to_numeric(df["Trial"], errors="coerce").to_numpy(dtype=np.float64)
        if not (bool(np.all(np.isfinite(ord_v))) and bool(np.all(np.isfinite(tri_v)))):
            raise NestedOffsetError(
                "Non-finite or missing values in ('Order', 'Trial') chronology columns."
            )
        max_trial = max(1.0, float(np.max(np.abs(tri_v))) + 1.0)
        base = 10.0 ** (math.floor(math.log10(max_trial)) + 1)
        chrono = ord_v * base + tri_v
    else:
        raise NestedOffsetError(
            "Missing explicit chronology columns ('chrono_step' or 'Order'+'Trial')."
        )

    # Reject duplicate/equal chronology values within any participant
    users = df[user_col].to_numpy()
    tmp = pd.DataFrame({"u": users, "c": chrono})
    if tmp.duplicated(subset=["u", "c"]).any():
        raise NestedOffsetError(
            "Equal/duplicate chronology key detected within a participant."
        )
    return chrono


@dataclass(frozen=True)
class NestedInnerFoldSpec:
    """One inner Protocol C fold strictly confined inside `outer_fold.protocol_c_train_idx`."""

    outer_fold: int
    inner_fold: int
    train_users: tuple[int, ...]
    val_users: tuple[int, ...]
    train_signatures: tuple[str, ...]
    val_signatures: tuple[str, ...]
    inner_train_row_idx: np.ndarray
    inner_pred_row_idx: np.ndarray


@dataclass(frozen=True)
class NestedOffsetBundle:
    """Validated nested inner OOF probability vector for a single outer Protocol C fold."""

    outer_fold: int
    outer_train_row_idx: np.ndarray
    nested_p_pop: np.ndarray
    inner_fold_id: np.ndarray
    provenance: dict[str, Any]


def build_outer_train_inner_splits(
    ordered_df: pd.DataFrame,
    outer_fold: Any,
    *,
    n_inner_splits: int = DEFAULT_INNER_SPLITS,
    seed: int = 42,
    user_col: str = "SubjID",
    game_col: str = "GameID",
) -> tuple[np.ndarray, list[NestedInnerFoldSpec]]:
    """Build strict inner Protocol C folds exclusively inside `outer_fold.protocol_c_train_idx`.

    Separates prediction coverage from inner target eligibility:
        - `inner_pred_row_idx` covers ALL outer-training rows of each inner fold's
          validation users (both inner `train_sigs` and `val_sigs`, all strictly within
          `outer_fold.train_signatures`) so personal history offsets are complete.
        - Inner `prior_var` / recency target scoring MUST restrict targets to
          `inner_fold.val_signatures` only (see `tune_protocol_c_inner_params`).
    """
    if n_inner_splits < 2:
        raise NestedOffsetError(f"n_inner_splits must be >= 2, got {n_inner_splits}")
    if not ordered_df.index.is_unique or not np.array_equal(
        ordered_df.index.to_numpy(), np.arange(len(ordered_df))
    ):
        raise NestedOffsetError(
            "ordered_df must have a contiguous unique RangeIndex (0..N-1)."
        )

    # Validate explicit chronology once up front
    extract_verified_chrono_array(ordered_df, user_col=user_col)

    outer_train_idx = np.sort(
        np.asarray(outer_fold.protocol_c_train_idx, dtype=np.int64)
    )
    if len(outer_train_idx) == 0:
        raise NestedOffsetError("outer_fold.protocol_c_train_idx is empty.")
    if len(np.unique(outer_train_idx)) != len(outer_train_idx):
        raise NestedOffsetError(
            f"Duplicate row indices in outer fold {outer_fold.fold} protocol_c_train_idx."
        )

    outer_val_users = {int(u) for u in outer_fold.val_users}
    outer_tr_users = {int(u) for u in outer_fold.train_users}
    if not outer_tr_users.isdisjoint(outer_val_users):
        raise NestedOffsetError(f"Outer user leakage in fold {outer_fold.fold}.")

    outer_val_sigs = set(outer_fold.val_signatures)
    outer_tr_sigs = set(outer_fold.train_signatures)
    if not outer_tr_sigs.isdisjoint(outer_val_sigs):
        raise NestedOffsetError(f"Outer signature leakage in fold {outer_fold.fold}.")

    all_ord_sigs = build_gamble_signatures(ordered_df).to_numpy(dtype=object)
    all_canon_sigs = build_canonical_unordered_signature(ordered_df).to_numpy(
        dtype=object
    )
    outer_val_canon_set = set(
        all_canon_sigs[np.isin(all_ord_sigs, list(outer_val_sigs))]
    )

    sub_df = ordered_df.iloc[outer_train_idx].reset_index(drop=True)
    sub_users = sub_df[user_col].to_numpy(dtype=np.int64)
    sub_ord_sigs = all_ord_sigs[outer_train_idx]
    sub_canon_sigs = all_canon_sigs[outer_train_idx]

    if not set(sub_users).isdisjoint(outer_val_users):
        raise NestedOffsetError(
            f"Outer validation participant leaked into outer_train_idx (fold {outer_fold.fold})."
        )
    if not set(sub_ord_sigs).isdisjoint(outer_val_sigs):
        raise NestedOffsetError(
            f"Outer validation ordered signature leaked into outer_train_idx (fold {outer_fold.fold})."
        )
    if not set(sub_canon_sigs).isdisjoint(outer_val_canon_set):
        raise NestedOffsetError(
            f"Outer validation Amb==0 equivalent game leaked into outer_train_idx (fold {outer_fold.fold})."
        )

    inner_seed = int(seed) + int(outer_fold.fold) * 100 + 17
    inner_folds, _ = build_crossed_participant_game_splits(
        sub_df,
        n_splits=n_inner_splits,
        seed=inner_seed,
        user_col=user_col,
        game_col=game_col,
    )

    specs: list[NestedInnerFoldSpec] = []
    covered: list[int] = []
    for inf in inner_folds:
        in_tr_u = tuple(sorted(int(u) for u in inf.train_users))
        in_va_u = tuple(sorted(int(u) for u in inf.val_users))
        in_tr_u_set = set(in_tr_u)
        in_va_u_set = set(in_va_u)
        in_tr_s_set = set(inf.train_signatures)
        in_va_s_set = set(inf.val_signatures)

        if not in_tr_u_set.isdisjoint(in_va_u_set):
            raise NestedOffsetError(
                f"Inner user leakage in outer={outer_fold.fold} inner={inf.fold}."
            )
        if not in_tr_s_set.isdisjoint(in_va_s_set):
            raise NestedOffsetError(
                f"Inner signature leakage in outer={outer_fold.fold} inner={inf.fold}."
            )

        local_tr = np.asarray(inf.protocol_c_train_idx, dtype=np.int64)
        local_pred = np.flatnonzero(np.isin(sub_users, list(in_va_u_set)))

        if not set(sub_users[local_tr]).isdisjoint(in_va_u_set):
            raise NestedOffsetError("Inner train contains inner validation user.")
        if not set(sub_ord_sigs[local_tr]).isdisjoint(in_va_s_set):
            raise NestedOffsetError("Inner train contains inner validation signature.")
        in_va_canon = set(sub_canon_sigs[np.isin(sub_ord_sigs, list(in_va_s_set))])
        if not set(sub_canon_sigs[local_tr]).isdisjoint(in_va_canon):
            raise NestedOffsetError(
                "Inner train contains Amb==0 equivalent of inner validation signature."
            )

        global_tr = np.sort(outer_train_idx[local_tr])
        global_pred = np.sort(outer_train_idx[local_pred])
        covered.extend(int(i) for i in global_pred)
        specs.append(
            NestedInnerFoldSpec(
                outer_fold=int(outer_fold.fold),
                inner_fold=int(inf.fold),
                train_users=in_tr_u,
                val_users=in_va_u,
                train_signatures=tuple(sorted(in_tr_s_set)),
                val_signatures=tuple(sorted(in_va_s_set)),
                inner_train_row_idx=global_tr,
                inner_pred_row_idx=global_pred,
            )
        )

    if len(covered) != len(set(covered)):
        raise NestedOffsetError(
            f"Duplicate inner prediction row assignment in outer fold {outer_fold.fold}."
        )
    if set(covered) != {int(i) for i in outer_train_idx}:
        raise NestedOffsetError(
            f"Incomplete inner prediction coverage in outer fold {outer_fold.fold}: "
            f"covered={len(covered)} vs expected={len(outer_train_idx)}."
        )
    return outer_train_idx, specs


def build_nested_cache_provenance(
    *,
    dataset_id: str,
    dataset_sha256: str,
    dev_partition_id: str,
    partition_manifest_sha256: str,
    outer_fold_id: int,
    outer_train_users: Sequence[int],
    outer_val_users: Sequence[int],
    outer_train_signatures: Sequence[str],
    outer_val_signatures: Sequence[str],
    outer_train_row_idx: np.ndarray,
    inner_specs: Sequence[NestedInnerFoldSpec],
    feature_schema_hash: str,
    preprocessing_config: Mapping[str, Any],
    population_model_config: Mapping[str, Any],
    random_seed: int,
    labels_sha256: str | None = None,
    implementation_version: str = NESTED_IMPL_VERSION,
) -> dict[str, Any]:
    """Build complete provenance metadata binding a nested inner-offset cache."""
    all_pred_idx = (
        np.sort(np.concatenate([sp.inner_pred_row_idx for sp in inner_specs]))
        if inner_specs
        else np.array([], dtype=np.int64)
    )
    prov: dict[str, Any] = {
        "cache_format_version": NESTED_CACHE_FORMAT_VERSION,
        "cache_source": NESTED_CACHE_SOURCE,
        "implementation_version": implementation_version,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "dev_partition_id": dev_partition_id,
        "partition_manifest_sha256": partition_manifest_sha256,
        "outer_fold_id": int(outer_fold_id),
        "n_inner_splits": len(inner_specs),
        "inner_fold_assignments": [
            {
                "inner_fold": sp.inner_fold,
                "train_users_hash": hash_sequence(sp.train_users),
                "val_users_hash": hash_sequence(sp.val_users),
                "train_sigs_hash": hash_sequence(sp.train_signatures),
                "val_sigs_hash": hash_sequence(sp.val_signatures),
                "train_idx_hash": hash_index_array(sp.inner_train_row_idx),
                "pred_idx_hash": hash_index_array(sp.inner_pred_row_idx),
                "n_train_rows": len(sp.inner_train_row_idx),
                "n_pred_rows": len(sp.inner_pred_row_idx),
            }
            for sp in inner_specs
        ],
        "train_index_hash": hash_index_array(outer_train_row_idx),
        "prediction_index_hash": hash_index_array(all_pred_idx),
        "participant_assignment_hash": hash_mapping(
            {
                "train_users": sorted(int(u) for u in outer_train_users),
                "val_users": sorted(int(u) for u in outer_val_users),
            }
        ),
        "game_group_assignment_hash": hash_mapping(
            {
                "train_signatures": sorted(str(s) for s in outer_train_signatures),
                "val_signatures": sorted(str(s) for s in outer_val_signatures),
            }
        ),
        "feature_schema_hash": feature_schema_hash,
        "preprocessing_config": dict(preprocessing_config),
        "population_model_config": dict(population_model_config),
        "random_seed": int(random_seed),
    }
    if labels_sha256 is not None:
        prov["labels_sha256"] = labels_sha256
    return prov


def validate_nested_offset_bundle(
    bundle: NestedOffsetBundle,
    *,
    expected_outer_fold: int,
    expected_n_rows: int,
    expected_outer_train_idx: np.ndarray,
    expected_provenance: Mapping[str, Any],
    expected_inner_specs: Sequence[NestedInnerFoldSpec] | None = None,
) -> None:
    """Fail closed if a nested-offset bundle has any provenance, fold, mask, or probability defect."""
    prov = bundle.provenance
    if prov.get("cache_source") != NESTED_CACHE_SOURCE:
        raise NestedOffsetError(
            f"Invalid cache_source {prov.get('cache_source')!r}; "
            f"expected {NESTED_CACHE_SOURCE!r} (Protocol A substitution forbidden!)."
        )
    if prov.get("cache_format_version") != NESTED_CACHE_FORMAT_VERSION:
        raise NestedOffsetError(
            f"Incompatible cache_format_version: {prov.get('cache_format_version')!r}"
        )
    if int(bundle.outer_fold) != int(expected_outer_fold) or int(
        prov.get("outer_fold_id", -1)
    ) != int(expected_outer_fold):
        raise NestedOffsetError(
            f"Cross-fold cache reuse rejected: bundle fold={bundle.outer_fold}, expected={expected_outer_fold}."
        )

    required_exact_keys = (
        "dataset_id",
        "dataset_sha256",
        "dev_partition_id",
        "partition_manifest_sha256",
        "train_index_hash",
        "prediction_index_hash",
        "participant_assignment_hash",
        "game_group_assignment_hash",
        "feature_schema_hash",
        "preprocessing_config",
        "population_model_config",
        "random_seed",
        "n_inner_splits",
        "inner_fold_assignments",
        "implementation_version",
    )
    for key in required_exact_keys:
        if key not in prov:
            raise NestedOffsetError(f"Missing provenance field: {key!r}")
        if key in expected_provenance and prov[key] != expected_provenance[key]:
            raise NestedOffsetError(
                f"Provenance mismatch for {key!r}: cache value does not match expected contract."
            )
    if (
        "labels_sha256" in expected_provenance
        and prov.get("labels_sha256") != expected_provenance["labels_sha256"]
    ):
        raise NestedOffsetError(
            "Provenance mismatch for 'labels_sha256': training labels changed."
        )

    exp_tr = np.sort(np.asarray(expected_outer_train_idx, dtype=np.int64))
    got_tr = np.sort(np.asarray(bundle.outer_train_row_idx, dtype=np.int64))
    if not np.array_equal(got_tr, exp_tr):
        raise NestedOffsetError("outer_train_row_idx does not match expected indices.")

    p = np.asarray(bundle.nested_p_pop, dtype=np.float64)
    fid = np.asarray(bundle.inner_fold_id, dtype=np.int8)
    if p.shape != (expected_n_rows,) or fid.shape != (expected_n_rows,):
        raise NestedOffsetError(
            f"Row alignment shape mismatch: p={p.shape}, fid={fid.shape}, expected=({expected_n_rows},)."
        )

    exp_mask = np.zeros(expected_n_rows, dtype=bool)
    exp_mask[exp_tr] = True
    if not bool(np.isnan(p[~exp_mask]).all()):
        raise NestedOffsetError(
            "nested_p_pop contains non-NaN entries outside outer_train_row_idx!"
        )
    if not bool((fid[~exp_mask] == -1).all()):
        raise NestedOffsetError(
            "inner_fold_id contains assigned entries outside outer_train_row_idx!"
        )

    in_vals = p[exp_mask]
    if not bool(np.all(np.isfinite(in_vals))):
        raise NestedOffsetError(
            "nested_p_pop contains missing or non-finite predictions inside outer_train_row_idx!"
        )
    if bool((in_vals < 0.0).any()) or bool((in_vals > 1.0).any()):
        raise NestedOffsetError(
            "nested_p_pop contains out-of-range probabilities outside [0, 1]!"
        )
    if bool((fid[exp_mask] < 0).any()):
        raise NestedOffsetError(
            "inner_fold_id contains unassigned (-1) entries inside outer_train_row_idx!"
        )
    if expected_inner_specs is not None:
        for sp in expected_inner_specs:
            if not bool((fid[sp.inner_pred_row_idx] == sp.inner_fold).all()):
                raise NestedOffsetError(
                    f"Inner fold ID payload mismatch for outer={expected_outer_fold}, inner={sp.inner_fold}."
                )


def save_nested_offset_cache(
    cache_dir: Path, bundle: NestedOffsetBundle
) -> tuple[Path, Path]:
    """Atomically save a validated nested-offset bundle without overwriting existing caches."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"outer_f{bundle.outer_fold}_nested_offsets.npz"
    meta_path = cache_dir / f"outer_f{bundle.outer_fold}_nested_offsets.meta.json"
    if npz_path.exists() or meta_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing nested-offset cache for fold {bundle.outer_fold} in {cache_dir}."
        )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache_dir), prefix=f".tmp_f{bundle.outer_fold}_", suffix=".npz"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as fh:
            np.savez_compressed(
                fh,
                outer_train_row_idx=bundle.outer_train_row_idx.astype(np.int64),
                nested_p_pop=bundle.nested_p_pop.astype(np.float64),
                inner_fold_id=bundle.inner_fold_id.astype(np.int8),
            )
        os.replace(tmp_path, npz_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    meta = dict(bundle.provenance)
    meta["npz_filename"] = npz_path.name
    meta["npz_sha256"] = sha256_file(npz_path)
    atomic_write_json(meta_path, meta, keep_backup=False)
    return npz_path, meta_path


def load_nested_offset_cache(
    cache_dir: Path,
    *,
    expected_outer_fold: int,
    expected_n_rows: int,
    expected_outer_train_idx: np.ndarray,
    expected_provenance: Mapping[str, Any],
    expected_inner_specs: Sequence[NestedInnerFoldSpec] | None = None,
) -> NestedOffsetBundle:
    """Load and strictly validate a versioned nested-offset cache (zero Protocol A fallback)."""
    npz_path = cache_dir / f"outer_f{expected_outer_fold}_nested_offsets.npz"
    meta_path = cache_dir / f"outer_f{expected_outer_fold}_nested_offsets.meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise NestedOffsetError(
            f"Missing nested-offset cache for outer fold {expected_outer_fold} in {cache_dir}."
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NestedOffsetError(f"Corrupt nested-offset metadata: {exc}") from exc

    expected_sha = meta.get("npz_sha256")
    if not expected_sha or sha256_file(npz_path) != expected_sha:
        raise NestedOffsetError(
            f"Nested-offset cache SHA-256 mismatch for outer fold {expected_outer_fold}."
        )

    try:
        loaded = np.load(npz_path)
        bundle = NestedOffsetBundle(
            outer_fold=int(expected_outer_fold),
            outer_train_row_idx=np.asarray(
                loaded["outer_train_row_idx"], dtype=np.int64
            ),
            nested_p_pop=np.asarray(loaded["nested_p_pop"], dtype=np.float64),
            inner_fold_id=np.asarray(loaded["inner_fold_id"], dtype=np.int8),
            provenance=meta,
        )
    except (OSError, KeyError, ValueError) as exc:
        raise NestedOffsetError(f"Corrupt nested-offset cache archive: {exc}") from exc

    validate_nested_offset_bundle(
        bundle,
        expected_outer_fold=expected_outer_fold,
        expected_n_rows=expected_n_rows,
        expected_outer_train_idx=expected_outer_train_idx,
        expected_provenance=expected_provenance,
        expected_inner_specs=expected_inner_specs,
    )
    return bundle


def generate_nested_inner_offsets(
    *,
    ordered_df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    is_pg0: np.ndarray,
    outer_fold: Any,
    expected_provenance_kwargs: Mapping[str, Any],
    fit_predict_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, NestedInnerFoldSpec], np.ndarray
    ],
    authorization: Any,
    task_name: str = DEFAULT_NESTED_TASK_NAME,
    preprocess_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    | None = None,
    n_inner_splits: int = DEFAULT_INNER_SPLITS,
    seed: int = 42,
) -> NestedOffsetBundle:
    """Generate strictly isolated nested inner OOF predictions (requires explicit authorization).

    Fits optional `preprocess_fn` and `fit_predict_fn` EXCLUSIVELY on
    `inner_train_row_idx[is_pg0]`, predicting ALL outer-training rows of each inner
    fold's validation users without ever seeing outer validation participants, outer
    validation games, or a participant's own data.
    """
    require_training_authorization(task_name, authorization)
    outer_train_idx, specs = build_outer_train_inner_splits(
        ordered_df, outer_fold, n_inner_splits=n_inner_splits, seed=seed
    )
    n_rows = len(ordered_df)
    nested_p = np.full(n_rows, np.nan, dtype=np.float64)
    inner_fid = np.full(n_rows, -1, dtype=np.int8)

    for sp in specs:
        fit_idx = sp.inner_train_row_idx[is_pg0[sp.inner_train_row_idx]]
        pred_idx = sp.inner_pred_row_idx
        if len(fit_idx) == 0:
            raise NestedOffsetError(
                f"Empty inner training fit slice (pg==0) in outer={sp.outer_fold} inner={sp.inner_fold}."
            )
        if np.any(inner_fid[pred_idx] != -1):
            raise NestedOffsetError(
                f"Duplicate inner prediction assignment detected in outer={sp.outer_fold} inner={sp.inner_fold}."
            )
        X_tr, X_pr = X[fit_idx], X[pred_idx]
        if preprocess_fn is not None:
            X_tr, X_pr = preprocess_fn(X_tr, X_pr)
        preds = np.asarray(fit_predict_fn(X_tr, y[fit_idx], X_pr, sp), dtype=np.float64)
        if preds.shape != (len(pred_idx),):
            raise NestedOffsetError(
                f"fit_predict_fn returned shape {preds.shape}, expected {(len(pred_idx),)}."
            )
        nested_p[pred_idx] = preds
        inner_fid[pred_idx] = np.int8(sp.inner_fold)

    prov_kw = dict(expected_provenance_kwargs)
    prov_kw.setdefault("labels_sha256", hash_array_values(y[outer_train_idx]))
    provenance = build_nested_cache_provenance(
        outer_fold_id=int(outer_fold.fold),
        outer_train_users=[int(u) for u in outer_fold.train_users],
        outer_val_users=[int(u) for u in outer_fold.val_users],
        outer_train_signatures=list(outer_fold.train_signatures),
        outer_val_signatures=list(outer_fold.val_signatures),
        outer_train_row_idx=outer_train_idx,
        inner_specs=specs,
        random_seed=seed,
        **prov_kw,
    )
    bundle = NestedOffsetBundle(
        outer_fold=int(outer_fold.fold),
        outer_train_row_idx=outer_train_idx,
        nested_p_pop=nested_p,
        inner_fold_id=inner_fid,
        provenance=provenance,
    )
    validate_nested_offset_bundle(
        bundle,
        expected_outer_fold=int(outer_fold.fold),
        expected_n_rows=n_rows,
        expected_outer_train_idx=outer_train_idx,
        expected_provenance=provenance,
        expected_inner_specs=specs,
    )
    return bundle


def tune_protocol_c_inner_params(
    *,
    outer_fold: Any,
    inner_specs: Sequence[NestedInnerFoldSpec],
    nested_bundle: NestedOffsetBundle,
    expected_provenance: Mapping[str, Any],
    ordered_sigs: np.ndarray,
    chrono_steps: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    pg: np.ndarray,
    ps: np.ndarray,
    user_idx_map: Mapping[int, np.ndarray],
    prior_var_grid: Sequence[float],
    delta_group_map: Mapping[str, Sequence[int]],
    sd_scale_fn: Callable[[np.ndarray], np.ndarray],
    scale_diff_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    delta_fit_fn: Callable[..., np.ndarray],
    delta_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    prob_eps: float = 1e-7,
    seed: int = 42,
    sample_users_n: int = 40,
    recency_half_life: float = DEFAULT_RECENCY_HALF_LIFE,
    eb_fit_prior_var: float = 0.05,
    eb_var_bounds: tuple[float, float] = (0.0005, 0.15),
    eb_scale_factor: float = 1.5,
    min_eb_history: int = 20,
) -> dict[str, Any]:
    """Select isotropic prior, independent recency prior, and EB variances with strict inner isolation.

    Enforces ALL four isolation invariants:
        1. Validates `nested_bundle` including `inner_fold_id` payload alignment.
        2. Fits `sd_scale_fn` strictly per inner fold on `sp.inner_train_row_idx`
           (zero outer-val AND zero inner-val feature statistics!).
        3. Restricts inner prior/recency validation TARGETS strictly to
           `sp.val_signatures` (unseen participant x unseen game, matching Protocol C!).
           Historical offsets (`hist`) retain all strictly earlier chronological rows
           of `su` inside `outer_fold.protocol_c_train_idx`.
        4. Selects `hist` by EXPLICIT chronology (`chrono_steps[hist] < chrono_steps[ri]`),
           never assuming row-index ordering equals time order, and rejecting duplicate
           or non-finite chronology values.
    """
    outer_tr_idx = np.sort(np.asarray(outer_fold.protocol_c_train_idx, dtype=np.int64))
    validate_nested_offset_bundle(
        nested_bundle,
        expected_outer_fold=int(outer_fold.fold),
        expected_n_rows=len(y),
        expected_outer_train_idx=outer_tr_idx,
        expected_provenance=expected_provenance,
        expected_inner_specs=inner_specs,
    )
    chrono = np.asarray(chrono_steps, dtype=np.float64)
    if chrono.shape != (len(y),) or not bool(np.all(np.isfinite(chrono))):
        raise NestedOffsetError("chrono_steps must be finite with shape (len(y),).")
    if len(ordered_sigs) != len(y):
        raise NestedOffsetError("ordered_sigs length must match len(y).")

    outer_tr_mask = np.zeros(len(y), dtype=bool)
    outer_tr_mask[outer_tr_idx] = True
    p_nested = nested_bundle.nested_p_pop

    # Map every outer-train user to their unique inner fold spec & precompute inner-train-only Z scaling
    user_to_spec: dict[int, NestedInnerFoldSpec] = {}
    spec_zs: dict[int, np.ndarray] = {}
    spec_val_sigs: dict[int, set[str]] = {}
    for sp in inner_specs:
        stds_in = sd_scale_fn(Z[sp.inner_train_row_idx])
        spec_zs[sp.inner_fold] = scale_diff_fn(Z, stds_in)
        spec_val_sigs[sp.inner_fold] = set(sp.val_signatures)
        for vu in sp.val_users:
            if int(vu) in user_to_spec:
                raise NestedOffsetError(
                    f"User {vu} assigned to multiple inner folds in outer={outer_fold.fold}."
                )
            user_to_spec[int(vu)] = sp

    rng_in = np.random.default_rng(int(seed) + int(outer_fold.fold))
    tr_u_list = sorted(int(u) for u in outer_fold.train_users)
    samp_u = rng_in.choice(
        tr_u_list, size=min(int(sample_users_n), len(tr_u_list)), replace=False
    )

    # Precompute strictly-chronological inner-val targets & past-only history for each sampled user
    user_eval_items: list[tuple[int, int, np.ndarray]] = []
    user_eb_items: list[tuple[int, np.ndarray]] = []
    for su in samp_u:
        sui = int(su)
        if sui not in user_to_spec:
            raise NestedOffsetError(f"Sampled user {sui} missing from inner specs.")
        sp = user_to_spec[sui]
        idx_u = np.asarray(user_idx_map[sui], dtype=np.int64)
        idx_u_tr = idx_u[outer_tr_mask[idx_u]]
        if len(idx_u_tr) == 0:
            continue
        c_u = chrono[idx_u_tr]
        if len(np.unique(c_u)) != len(c_u):
            raise NestedOffsetError(
                f"Equal/duplicate chronology key detected for user {sui}."
            )
        # Sort explicitly by chronology (never trust raw row index order!)
        order = np.argsort(c_u, kind="mergesort")
        idx_u_sorted = idx_u_tr[order]
        c_sorted = c_u[order]

        if len(idx_u_sorted) >= int(min_eb_history):
            user_eb_items.append((sp.inner_fold, idx_u_sorted))

        # INNER TARGET ELIGIBILITY: unseen game signatures (`sp.val_signatures`) ONLY!
        in_vs = np.array(
            [
                ordered_sigs[int(r)] in spec_val_sigs[sp.inner_fold]
                for r in idx_u_sorted
            ],
            dtype=bool,
        )
        tgts = idx_u_sorted[in_vs & (pg[idx_u_sorted] == 0) & (ps[idx_u_sorted] > 0)]
        for ri in tgts:
            ri_i = int(ri)
            hist = idx_u_sorted[c_sorted < chrono[ri_i]]
            if len(hist) > 0:
                user_eval_items.append((sp.inner_fold, ri_i, hist))

    def _grid_select(*, weighted_recency: bool) -> tuple[float, float]:
        best_pv = float(prior_var_grid[0])
        best_ll = float("inf")
        for pv in prior_var_grid:
            pvf = float(pv)
            lls: list[float] = []
            for inf_id, ri_i, hist in user_eval_items:
                Zs_in = spec_zs[inf_id]
                w_rec = None
                if weighted_recency:
                    ages = np.arange(len(hist), 0, -1, dtype=np.float64)
                    w_rec = np.exp(-math.log(2.0) * ages / float(recency_half_life))
                d = delta_fit_fn(
                    Zs_in[hist],
                    y[hist],
                    p_nested[hist],
                    prior_var=pvf,
                    sample_weight=w_rec,
                )
                pr = float(
                    np.clip(
                        delta_predict_fn(
                            Zs_in[ri_i : ri_i + 1], np.array([p_nested[ri_i]]), d
                        )[0],
                        prob_eps,
                        1.0 - prob_eps,
                    )
                )
                yt = float(y[ri_i])
                lls.append(-(yt * math.log(pr) + (1.0 - yt) * math.log(1.0 - pr)))
            mll = float(np.mean(lls)) if lls else float("inf")
            if mll < best_ll:
                best_ll = mll
                best_pv = pvf
        return best_pv, best_ll

    best_pv_iso, best_ll_iso = _grid_select(weighted_recency=False)
    best_pv_rec, best_ll_rec = _grid_select(weighted_recency=True)

    deltas_tr: list[np.ndarray] = []
    for inf_id, idx_u_sorted in user_eb_items:
        Zs_in = spec_zs[inf_id]
        deltas_tr.append(
            delta_fit_fn(
                Zs_in[idx_u_sorted],
                y[idx_u_sorted],
                p_nested[idx_u_sorted],
                prior_var=float(eb_fit_prior_var),
            )
        )
    d_mat = np.vstack(deltas_tr) if deltas_tr else np.zeros((1, Z.shape[1]))
    gv_map: dict[str, float] = {}
    sinv_eb = np.empty(Z.shape[1], dtype=np.float64)
    lo_b, hi_b = eb_var_bounds
    for gn, g_idxs in delta_group_map.items():
        v_est = float(
            np.clip(
                np.mean(d_mat[:, list(g_idxs)] ** 2) * float(eb_scale_factor),
                float(lo_b),
                float(hi_b),
            )
        )
        gv_map[gn] = round(v_est, 6)
        for gi in g_idxs:
            sinv_eb[gi] = 1.0 / v_est

    return {
        "outer_fold": int(outer_fold.fold),
        "best_prior_var_iso": best_pv_iso,
        "best_inner_ll_iso": (
            round(best_ll_iso, 6) if math.isfinite(best_ll_iso) else None
        ),
        "best_prior_var_recency": best_pv_rec,
        "best_inner_ll_recency": (
            round(best_ll_rec, 6) if math.isfinite(best_ll_rec) else None
        ),
        "eb_group_vars": gv_map,
        "eb_sigma_inv": sinv_eb,
        "n_inner_eval_targets": len(user_eval_items),
        "n_eb_users": len(user_eb_items),
        "sampled_users": [int(u) for u in samp_u],
        "offset_source": NESTED_CACHE_SOURCE,
        "inner_target_policy": "inner_val_signatures_only_pg0_ps_gt_0",
        "inner_scaler_policy": "per_inner_fold_inner_train_row_idx_only",
    }

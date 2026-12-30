"""Deterministic, group-aware train/test splitting and GroupKFold generation.

Groups repeated, equivalent, and A/B-reversed gamble pairs under the same
canonical scenario fingerprint so zero structural leakage crosses splits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.features.risk_features import consolidate_distribution
from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write_json, utc_now_iso

logger = get_logger("human_exe_ml.split")


def canonical_gamble_signature(
    dist: list[list[float]], decimals: int = 6
) -> tuple[tuple[float, float], ...]:
    """Return a canonical sorted tuple of (outcome, probability) after consolidating duplicates."""
    outcomes, probs = consolidate_distribution(dist, decimals=decimals)
    pairs = sorted(
        (round(float(x), decimals), round(float(p), decimals))
        for x, p in zip(outcomes, probs)
    )
    return tuple(pairs)


def compute_scenario_group_id(
    dist_a: list[list[float]],
    dist_b: list[list[float]],
    decimals: int = 6,
) -> str:
    """Compute a deterministic symmetric fingerprint for a gamble pair (A, B) == (B, A)."""
    sig_a = canonical_gamble_signature(dist_a, decimals=decimals)
    sig_b = canonical_gamble_signature(dist_b, decimals=decimals)
    # Order-invariant pair so reversed A/B versions share the exact same group_id
    ordered_pair = sorted([sig_a, sig_b])
    payload = json.dumps(ordered_pair, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def create_group_splits(
    df: pd.DataFrame,
    problems_json: dict[str, Any],
    training_config_path: str | Path = "configs/training.yaml",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign group_id, train/test split, and 5-fold GroupKFold inside train."""
    cfg = load_yaml(training_config_path)
    seed = int(cfg["seed"])
    test_size = float(cfg["test_size"])
    cv_folds = int(cfg["cv_folds"])

    out = df.copy()
    group_ids = []
    for ridx in out["csv_row_index"].astype(int).tolist():
        entry = problems_json[str(ridx)]
        gid = compute_scenario_group_id(entry["A"], entry["B"])
        group_ids.append(gid)
    out["group_id"] = group_ids

    # Holdout split (approx 80/20 by unique group_id)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    _train_idx, test_idx = next(gss.split(out, groups=out["group_id"]))

    out["split"] = "train"
    out.iloc[test_idx, out.columns.get_loc("split")] = "test"
    out["cv_fold"] = -1

    # Verify zero group overlap between train and test
    train_groups = set(out.loc[out["split"] == "train", "group_id"])
    test_groups = set(out.loc[out["split"] == "test", "group_id"])
    overlap = train_groups & test_groups
    if overlap:
        raise RuntimeError(
            f"Group leakage detected between train and test: {len(overlap)} overlapping groups!"
        )

    # Grouped K-Fold strictly inside train
    train_mask = out["split"] == "train"
    train_sub = out.loc[train_mask]
    gkf = GroupKFold(n_splits=cv_folds)
    fold_assignments = np.full(len(train_sub), -1, dtype=int)
    for fold, (_, val_pos) in enumerate(
        gkf.split(train_sub, groups=train_sub["group_id"])
    ):
        fold_assignments[val_pos] = fold
    out.loc[train_mask, "cv_fold"] = fold_assignments

    # Verify zero group overlap across folds
    for f1 in range(cv_folds):
        g1 = set(out.loc[out["cv_fold"] == f1, "group_id"])
        for f2 in range(f1 + 1, cv_folds):
            g2 = set(out.loc[out["cv_fold"] == f2, "group_id"])
            if g1 & g2:
                raise RuntimeError(
                    f"Group leakage detected between fold {f1} and fold {f2}!"
                )

    splits_dir = resolve_path("data/splits")
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_cols = ["csv_row_index", "problem", "group_id", "split", "cv_fold"]
    split_df = out[[c for c in split_cols if c in out.columns]].copy()
    split_df.to_csv(splits_dir / "split_assignments.csv", index=False)

    manifest = {
        "created_at_utc": utc_now_iso(),
        "seed": seed,
        "test_size_requested": test_size,
        "cv_folds": cv_folds,
        "total_rows": len(out),
        "total_unique_groups": int(out["group_id"].nunique()),
        "train_rows": int((out["split"] == "train").sum()),
        "test_rows": int((out["split"] == "test").sum()),
        "train_unique_groups": len(train_groups),
        "test_unique_groups": len(test_groups),
        "train_test_group_overlap": 0,
        "fold_sizes": {
            str(f): int((out["cv_fold"] == f).sum()) for f in range(cv_folds)
        },
    }
    atomic_write_json(splits_dir / "split_manifest.json", manifest)
    logger.info(
        "Group split complete: train=%d (%d groups), test=%d (%d groups), overlap=0",
        manifest["train_rows"],
        manifest["train_unique_groups"],
        manifest["test_rows"],
        manifest["test_unique_groups"],
    )
    return out, manifest

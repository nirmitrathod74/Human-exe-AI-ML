"""Deterministic temporal feature pipeline for future CPC18 individual risky-choice modelling.

Official experimental chronology verified against `cpc18_dictionary.pdf` and Erev, Ert,
& Plonsky (CPC15/CPC18) protocol:
    - ByProb (all CPC18 Sets 6-9, plus half of CPC15 Sets 1-5):
          Each participant plays all 25 trials of problem `Order = k`
          (trials 1..5 without feedback, trials 6..25 with full feedback)
          before moving to problem `Order = k+1`.
          Chronological key: `(SubjID, 0, Order, Trial)`.
    - ByFB (CPC15 Sets 1-5 only):
          Each participant FIRST completes all 30 problems' no-feedback phase
          (`Feedback == 0`, trials 1..5 = 150 trials) in problem `Order = 1..30`,
          and THEN completes all 30 problems' full-feedback phase
          (`Feedback == 1`, trials 6..25 = 600 trials) in the same problem `Order`.
          Chronological key: `(SubjID, Feedback, Order, Trial)`.

Leakage guarantees:
    1. All target-dependent and outcome-dependent features are strictly shifted by 1
       within their scope BEFORE expanding/rolling aggregations.
    2. Outcomes (`Payoff`, `Forgone`) from trials where `Feedback == 0` (hidden to
       participants) are masked to `NaN` BEFORE shifting, so hidden outcomes never enter
       historical or rolling reward features.
    3. Within-game `(SubjID, GameID)` and across-game `(SubjID)` histories are computed
       separately and strictly reset at participant boundaries.
    4. Default predictive matrix excludes current-trial forbidden columns
       (`B, Button, Payoff, Forgone, RT, Apay, Bpay`) and identifiers
       (`SubjID, GameID, Set`). Identifiers are returned only in separate audit metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PARTITION_MANIFEST = (
    ML_ROOT / "reports" / "datasets" / "CPC18_PARTITION_MANIFEST.csv"
)

HISTORY_WINDOWS: tuple[int, ...] = (3, 5, 10, 20)
VALID_CONDITIONS: tuple[str, ...] = ("ByProb", "ByFB")

FORBIDDEN_CURRENT_TRIAL_COLS: tuple[str, ...] = (
    "B",
    "Button",
    "Payoff",
    "Forgone",
    "RT",
    "Apay",
    "Bpay",
)
IDENTIFIER_COLS: tuple[str, ...] = ("SubjID", "GameID", "Set")
OPTIONAL_PREDECISION_CONTEXT_COLS: tuple[str, ...] = (
    "Condition",
    "Location",
    "Gender",
    "Age",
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
)

EXPECTED_PARTITION_COUNTS: dict[str, int] = {
    "train": 648,
    "val": 139,
    "test": 139,
}


class TemporalPipelineError(ValueError):
    """Raised when CPC18 chronology, partition isolation, or leakage checks fail."""


@dataclass
class CPC18TemporalResult:
    features: pd.DataFrame
    audit_metadata: pd.DataFrame
    feature_columns: list[str]
    history_windows: tuple[int, ...]
    partition_filter: str | None = None


def assign_chronology(df: pd.DataFrame) -> pd.DataFrame:
    """Assign condition-aware chronological ordering and `chrono_step` per participant.

    Verifies:
        - Required columns exist.
        - `Condition` contains only valid CPC15/18 values (`ByProb`, `ByFB`).
        - `Feedback` is binary {0, 1}.
        - No duplicate `(SubjID, chrono_phase, Order, Trial)` keys exist.
    """
    required = ("SubjID", "GameID", "Condition", "Order", "Trial", "Feedback", "block")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise TemporalPipelineError(f"Missing required chronology columns: {missing}")

    out = df.copy()
    cond_vals = set(out["Condition"].dropna().astype(str).unique())
    invalid_conds = cond_vals - set(VALID_CONDITIONS)
    if invalid_conds or out["Condition"].isna().any():
        raise TemporalPipelineError(
            f"Invalid or missing Condition values: {sorted(invalid_conds)}"
        )

    fb_vals = set(pd.to_numeric(out["Feedback"], errors="coerce").dropna().unique())
    if not fb_vals.issubset({0, 1}) or out["Feedback"].isna().any():
        raise TemporalPipelineError(
            f"Feedback must be binary {{0, 1}}, found {sorted(fb_vals)}"
        )

    # Condition-specific experimental sequence phase
    out["chrono_phase"] = np.where(
        out["Condition"].astype(str) == "ByFB",
        out["Feedback"].astype(np.int8),
        np.int8(0),
    )

    key_cols = ["SubjID", "chrono_phase", "Order", "Trial"]
    if out.duplicated(subset=key_cols).any():
        n_dup = int(out.duplicated(subset=key_cols).sum())
        raise TemporalPipelineError(
            f"Detected {n_dup} duplicate chronology keys on {key_cols}"
        )

    out = out.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
    out["chrono_step"] = (
        out.groupby("SubjID", sort=False).cumcount().astype(np.int32) + 1
    )
    return out


def validate_partition_manifest(
    manifest_df: pd.DataFrame,
    enforce_official_counts: bool = False,
) -> None:
    """Verify zero participant overlap across train/val/test partitions."""
    required = ("SubjID", "partition")
    missing = [c for c in required if c not in manifest_df.columns]
    if missing:
        raise TemporalPipelineError(f"Partition manifest missing columns: {missing}")

    if manifest_df["SubjID"].duplicated().any():
        raise TemporalPipelineError("Duplicate SubjID detected in partition manifest")

    parts = set(manifest_df["partition"].unique())
    invalid = parts - set(EXPECTED_PARTITION_COUNTS.keys())
    if invalid:
        raise TemporalPipelineError(f"Unexpected partition label(s): {sorted(invalid)}")

    if enforce_official_counts:
        counts = manifest_df["partition"].value_counts().to_dict()
        for name, expected in EXPECTED_PARTITION_COUNTS.items():
            actual = int(counts.get(name, 0))
            if actual != expected:
                raise TemporalPipelineError(
                    f"Expected {expected} participants in '{name}' partition, got {actual}"
                )


def filter_by_partition(
    df: pd.DataFrame,
    partition: Literal["train", "val", "test"],
    manifest_path: Path | None = None,
    manifest_df: pd.DataFrame | None = None,
    enforce_official_counts: bool = True,
) -> pd.DataFrame:
    """Restrict CPC18 rows strictly to a single participant partition (`train`/`val`/`test`)."""
    if manifest_df is None:
        mpath = manifest_path or DEFAULT_PARTITION_MANIFEST
        manifest_df = pd.read_csv(mpath)
    validate_partition_manifest(
        manifest_df, enforce_official_counts=enforce_official_counts
    )

    allowed = set(
        manifest_df.loc[manifest_df["partition"] == partition, "SubjID"].tolist()
    )
    return df[df["SubjID"].isin(allowed)].copy()


def _compute_scope_history(
    ordered: pd.DataFrame,
    group_cols: list[str],
    scope: str,
    windows: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Compute strictly shifted historical & rolling features inside `group_cols`."""
    n = len(ordered)
    grp = ordered.groupby(group_cols, sort=False)

    # Prior trial count (0 on first trial in scope, strictly < current position)
    prior_count = grp.cumcount().to_numpy(dtype=np.float64)

    # Shift choice and feedback by 1 within scope (NEVER current trial!)
    prev_b = grp["B"].shift(1).astype(np.float64)
    prev_b2 = grp["B"].shift(2).astype(np.float64)
    prev_fb = grp["Feedback"].shift(1).astype(np.float64)

    # Mask hidden payoffs/forgone BEFORE shifting so Feedback==0 outcomes are NEVER revealed
    disp_payoff = (
        ordered["Payoff"].astype(np.float64).where(ordered["Feedback"] == 1, np.nan)
    )
    disp_forgone = (
        ordered["Forgone"].astype(np.float64).where(ordered["Feedback"] == 1, np.nan)
    )
    disp_loss = (
        (ordered["Payoff"].astype(np.float64) < 0.0)
        .astype(np.float64)
        .where(ordered["Feedback"] == 1, np.nan)
    )

    tmp = ordered[group_cols].copy()
    tmp["_prev_b"] = prev_b
    tmp["_prev_disp_payoff"] = disp_payoff.groupby(
        [ordered[c] for c in group_cols], sort=False
    ).shift(1)
    tmp["_prev_disp_forgone"] = disp_forgone.groupby(
        [ordered[c] for c in group_cols], sort=False
    ).shift(1)
    tmp["_prev_disp_loss"] = disp_loss.groupby(
        [ordered[c] for c in group_cols], sort=False
    ).shift(1)

    # Previous switch compares choice(t-1) vs choice(t-2); NaN when fewer than 2 prior trials exist
    valid_pair = prev_b.notna() & prev_b2.notna()
    tmp["_prev_switch"] = np.where(
        valid_pair, (prev_b != prev_b2).astype(np.float64), np.nan
    )

    tgrp = tmp.groupby(group_cols, sort=False)

    drop_levels = list(range(len(group_cols)))

    def _aligned_expanding_mean(col: str) -> np.ndarray:
        return (
            tgrp[col]
            .expanding(min_periods=1)
            .mean()
            .reset_index(level=drop_levels, drop=True)
            .reindex(tmp.index)
            .to_numpy(dtype=np.float64)
        )

    def _aligned_rolling_mean(col: str, w: int) -> np.ndarray:
        return (
            tgrp[col]
            .rolling(window=w, min_periods=1)
            .mean()
            .reset_index(level=drop_levels, drop=True)
            .reindex(tmp.index)
            .to_numpy(dtype=np.float64)
        )

    feats: dict[str, np.ndarray] = {
        f"prior_trial_count_{scope}": prior_count,
        f"prev_choice_b_{scope}": tmp["_prev_b"].to_numpy(dtype=np.float64),
        f"prev_feedback_{scope}": prev_fb.to_numpy(dtype=np.float64),
        f"prev_displayed_payoff_{scope}": tmp["_prev_disp_payoff"].to_numpy(
            dtype=np.float64
        ),
        f"prev_displayed_forgone_{scope}": tmp["_prev_disp_forgone"].to_numpy(
            dtype=np.float64
        ),
        f"prev_displayed_loss_{scope}": tmp["_prev_disp_loss"].to_numpy(
            dtype=np.float64
        ),
        # Expanding (full prior history) averages computed on already-shifted series,
        # reindexed to tmp.index so interleaved ByFB game groups never misalign.
        f"hist_choice_b_rate_{scope}": _aligned_expanding_mean("_prev_b"),
        f"hist_displayed_payoff_mean_{scope}": _aligned_expanding_mean(
            "_prev_disp_payoff"
        ),
        f"hist_choice_switch_rate_{scope}": _aligned_expanding_mean("_prev_switch"),
    }

    for w in windows:
        feats[f"roll{w}_choice_b_rate_{scope}"] = _aligned_rolling_mean("_prev_b", w)
        feats[f"roll{w}_displayed_payoff_mean_{scope}"] = _aligned_rolling_mean(
            "_prev_disp_payoff", w
        )
        feats[f"roll{w}_choice_switch_rate_{scope}"] = _aligned_rolling_mean(
            "_prev_switch", w
        )

    for k, arr in feats.items():
        if len(arr) != n:
            raise TemporalPipelineError(
                f"Temporal feature '{k}' length mismatch: {len(arr)} != {n}"
            )
    return feats


def build_cpc18_temporal_features(
    df: pd.DataFrame,
    windows: Sequence[int] = HISTORY_WINDOWS,
    include_predecision_context: bool = False,
) -> CPC18TemporalResult:
    """Build deterministic, leakage-free CPC18 temporal features.

    Note:
        Input `df` MUST contain `B`, `Payoff`, `Forgone`, `Feedback`, `Order`, `Trial`,
        `block`, `Condition`, `SubjID`, and `GameID` to construct shifted history features.
        The returned `features` DataFrame strictly EXCLUDES current-trial forbidden columns
        (`B, Button, Payoff, Forgone, RT, Apay, Bpay`) and identifiers (`SubjID, GameID, Set`).
    """
    required = (
        "SubjID",
        "GameID",
        "Condition",
        "Order",
        "Trial",
        "block",
        "Feedback",
        "B",
        "Payoff",
        "Forgone",
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise TemporalPipelineError(f"Missing required CPC18 columns: {missing}")

    win_tuple = tuple(int(w) for w in windows)
    if not win_tuple or any(w <= 0 for w in win_tuple):
        raise TemporalPipelineError(
            f"History windows must be positive integers, got {windows}"
        )

    ordered = assign_chronology(df)

    # Validate B is binary {0, 1} without NaNs
    b_vals = set(pd.to_numeric(ordered["B"], errors="coerce").dropna().unique())
    if not b_vals.issubset({0, 1}) or ordered["B"].isna().any():
        raise TemporalPipelineError(
            f"Target column B must be binary {{0, 1}}, found {sorted(b_vals)}"
        )

    # Compute separate within-game and across-game histories (both reset at SubjID boundaries)
    within_feats = _compute_scope_history(
        ordered, ["SubjID", "GameID"], "game", win_tuple
    )
    across_feats = _compute_scope_history(ordered, ["SubjID"], "subj", win_tuple)

    # Pre-decision positional / experimental features (always safe before current decision)
    base_cols: dict[str, np.ndarray] = {
        "trial_position": ordered["Trial"].to_numpy(dtype=np.float64),
        "game_order": ordered["Order"].to_numpy(dtype=np.float64),
        "experimental_block": ordered["block"].to_numpy(dtype=np.float64),
        "feedback_available": ordered["Feedback"].to_numpy(dtype=np.float64),
        "chrono_phase": ordered["chrono_phase"].to_numpy(dtype=np.float64),
        "chrono_step": ordered["chrono_step"].to_numpy(dtype=np.float64),
    }

    combined: dict[str, object] = {}
    combined.update(base_cols)
    combined.update(within_feats)
    combined.update(across_feats)

    if include_predecision_context:
        for col in OPTIONAL_PREDECISION_CONTEXT_COLS:
            if col in ordered.columns:
                combined[col] = ordered[col].to_numpy()

    features_df = pd.DataFrame(combined)

    # Final defensive assertion: ZERO forbidden current-trial or ID columns in predictive output
    leaked = set(features_df.columns) & (
        set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)
    )
    if leaked:
        raise TemporalPipelineError(
            f"Forbidden column(s) leaked into feature matrix: {sorted(leaked)}"
        )

    audit_cols = [
        c
        for c in (
            "SubjID",
            "GameID",
            "Set",
            "Condition",
            "chrono_phase",
            "chrono_step",
            "Order",
            "Trial",
            "block",
            "Feedback",
            "B",
        )
        if c in ordered.columns
    ]
    audit_df = ordered[audit_cols].copy()

    return CPC18TemporalResult(
        features=features_df,
        audit_metadata=audit_df,
        feature_columns=list(features_df.columns),
        history_windows=win_tuple,
    )


# ---------------------------------------------------------------------------
# Phase 01.4.8 — Deterministic semantic gamble grouping & Protocol A/B/C splits
# (Strictly non-training, zero label access, zero effect on TEMPORAL_IMPL_VERSION)
# ---------------------------------------------------------------------------

CPC18_GAMBLE_SIGNATURE_COLS: tuple[str, ...] = (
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
)


def _format_signature_value(value: object) -> str:
    """Format a gamble-definition cell deterministically so 1 and 1.0 collide."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return f"{float(int(value)):.12g}"
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            raise TemporalPipelineError(
                f"Non-finite numeric value in gamble definition: {value!r}"
            )
        if fval == 0.0:
            fval = 0.0  # Normalize -0.0 to 0.0
        return f"{fval:.12g}"
    text = str(value).strip()
    try:
        parsed = float(text)
    except ValueError:
        return text
    if np.isfinite(parsed):
        if parsed == 0.0:
            parsed = 0.0
        return f"{parsed:.12g}"
    return text


def build_gamble_signatures(
    df: pd.DataFrame,
    *,
    signature_cols: Sequence[str] = CPC18_GAMBLE_SIGNATURE_COLS,
) -> pd.Series:
    """Build canonical gamble-definition signatures so duplicate GameIDs stay grouped.

    This key is **orientation-preserving**: it distinguishes which option is displayed
    as A vs B and preserves `Amb` (probability visibility). Use it for displayed-B
    prediction lookup, `CrossedFoldSplit.train_signatures`/`val_signatures`, and
    target matching. Never infer that swapping A/B preserves a choice label.

    In CPC18, GameID pairs [12, 13] and [19, 20] share identical 12-column gamble
    definitions (270 GameIDs -> 268 unique signatures). Grouping by this signature
    prevents semantic duplicate gambles from splitting across train/eval folds.
    """
    missing = [c for c in signature_cols if c not in df.columns]
    if missing:
        raise TemporalPipelineError(
            f"Missing gamble-definition column(s) for signature grouping: {missing}"
        )
    if df.empty:
        return pd.Series([], index=df.index, dtype="object", name="gamble_signature")

    formatted_cols = [df[col].map(_format_signature_value) for col in signature_cols]
    joined = formatted_cols[0].copy()
    for part in formatted_cols[1:]:
        joined = joined + "|" + part
    joined.name = "gamble_signature"
    return joined


@dataclass(frozen=True)
class CrossedFoldSplit:
    """One deterministic fold covering Protocols A, B, and C without leakage."""

    fold: int
    train_users: tuple[object, ...]
    val_users: tuple[object, ...]
    train_signatures: tuple[str, ...]
    val_signatures: tuple[str, ...]
    protocol_a_train_idx: np.ndarray
    protocol_a_eval_idx: np.ndarray
    protocol_b_train_idx: np.ndarray
    protocol_b_eval_idx: np.ndarray
    protocol_c_train_idx: np.ndarray
    protocol_c_eval_idx: np.ndarray


def build_crossed_participant_game_splits(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
    user_col: str = "SubjID",
    game_col: str = "GameID",
    signature_cols: Sequence[str] = CPC18_GAMBLE_SIGNATURE_COLS,
) -> tuple[list[CrossedFoldSplit], dict[str, list[object]]]:
    """Create deterministic participant x gamble-signature folds for Protocols A/B/C.

    - Protocol A: unseen participants, all gamble signatures (current V2 regime).
    - Protocol B: familiar participants (`train_users`), unseen gamble signatures.
    - Protocol C: unseen participants (`val_users`), unseen gamble signatures
      (cross-terms excluded from both train and eval).

    Never reads target labels (`B`) or outcomes (`Payoff`, `Forgone`).
    Returns `(folds, duplicate_game_id_groups)` where `duplicate_game_id_groups`
    maps each colliding signature to its sorted GameID list.
    """
    if n_splits < 2:
        raise TemporalPipelineError(f"n_splits must be >= 2, got {n_splits}")
    if user_col not in df.columns:
        raise TemporalPipelineError(f"Missing user column: {user_col!r}")

    signatures = build_gamble_signatures(df, signature_cols=signature_cols)
    users_series = df[user_col]
    if users_series.isna().any():
        raise TemporalPipelineError(f"User column {user_col!r} contains missing values")

    unique_users = sorted(users_series.unique().tolist(), key=lambda x: str(x))
    unique_sigs = sorted(signatures.unique().tolist())

    # Group reversed A<->B symmetric-visibility (Amb==0) gambles together for split
    # isolation, while keeping CrossedFoldSplit.*_signatures ORIENTATION-PRESERVING.
    # Keying each equivalence group by its lexicographically smallest *present* ordered
    # signature guarantees bit-for-bit identical splits when no reversed pairs exist.
    ab_pairs = (
        ("Ha", "Hb"),
        ("pHa", "pHb"),
        ("La", "Lb"),
        ("LotShapeA", "LotShapeB"),
        ("LotNumA", "LotNumB"),
    )
    sig_to_group: dict[str, str] = {s: s for s in unique_sigs}
    if all(a in signature_cols and b in signature_cols for a, b in ab_pairs):
        rev_df = df.copy()
        for a_col, b_col in ab_pairs:
            rev_df[a_col] = df[b_col]
            rev_df[b_col] = df[a_col]
        rev_signatures = build_gamble_signatures(rev_df, signature_cols=signature_cols)
        if "Amb" in df.columns:
            can_swap = (pd.to_numeric(df["Amb"], errors="coerce") == 0).to_numpy(
                dtype=bool
            )
        else:
            can_swap = np.ones(len(df), dtype=bool)
        present_set = set(unique_sigs)
        pair_df = pd.DataFrame(
            {
                "fwd": signatures.to_numpy(dtype=object),
                "rev": rev_signatures.to_numpy(dtype=object),
                "swap": can_swap,
            }
        ).drop_duplicates()
        for _, prow in pair_df.iterrows():
            if not prow["swap"]:
                continue
            fs, rs = str(prow["fwd"]), str(prow["rev"])
            if rs in present_set and rs != fs:
                rep = min(rs, fs)
                sig_to_group[fs] = rep
                sig_to_group[rs] = rep

    unique_groups = sorted(set(sig_to_group.values()))
    if len(unique_users) < n_splits:
        raise TemporalPipelineError(
            f"Need at least n_splits={n_splits} unique users, got {len(unique_users)}"
        )
    if len(unique_groups) < n_splits:
        raise TemporalPipelineError(
            f"Need at least n_splits={n_splits} unique gamble signature groups, got {len(unique_groups)}"
        )

    rng = np.random.default_rng(seed)
    user_perm = [unique_users[i] for i in rng.permutation(len(unique_users))]
    grp_perm = [unique_groups[i] for i in rng.permutation(len(unique_groups))]
    user_chunks = [
        list(c) for c in np.array_split(np.array(user_perm, dtype=object), n_splits)
    ]
    grp_chunks = [
        list(c) for c in np.array_split(np.array(grp_perm, dtype=object), n_splits)
    ]
    group_to_members: dict[str, list[str]] = {}
    for s_key, g_key in sig_to_group.items():
        group_to_members.setdefault(g_key, []).append(s_key)
    sig_chunks = [
        [s_key for g_key in chunk for s_key in group_to_members[str(g_key)]]
        for chunk in grp_chunks
    ]

    user_arr = users_series.to_numpy(dtype=object)
    sig_arr = signatures.to_numpy(dtype=object)
    positions = np.arange(len(df), dtype=np.int64)

    duplicate_game_id_groups: dict[str, list[object]] = {}
    if game_col in df.columns:
        grouped = (
            pd.DataFrame({"sig": sig_arr, "gid": df[game_col].to_numpy(dtype=object)})
            .drop_duplicates()
            .groupby("sig")["gid"]
            .apply(lambda s: sorted(s.tolist(), key=lambda x: str(x)))
        )
        for sig_key, gids in grouped.items():
            if len(gids) > 1:
                duplicate_game_id_groups[str(sig_key)] = gids

    folds: list[CrossedFoldSplit] = []
    for k in range(n_splits):
        val_u_set = set(user_chunks[k])
        train_u_set = set(unique_users) - val_u_set
        val_s_set = set(sig_chunks[k])
        train_s_set = set(unique_sigs) - val_s_set

        in_train_u = np.isin(user_arr, list(train_u_set))
        in_val_u = np.isin(user_arr, list(val_u_set))
        in_train_s = np.isin(sig_arr, list(train_s_set))
        in_val_s = np.isin(sig_arr, list(val_s_set))

        a_train = positions[in_train_u]
        a_eval = positions[in_val_u]
        b_train = positions[in_train_u & in_train_s]
        b_eval = positions[in_train_u & in_val_s]
        c_train = positions[in_train_u & in_train_s]
        c_eval = positions[in_val_u & in_val_s]

        # Defensive zero-leakage assertions
        if not set(user_arr[a_train]).isdisjoint(set(user_arr[a_eval])):
            raise TemporalPipelineError(f"Protocol A user leakage in fold {k}")
        if not set(sig_arr[b_train]).isdisjoint(set(sig_arr[b_eval])):
            raise TemporalPipelineError(f"Protocol B signature leakage in fold {k}")
        if not set(user_arr[b_eval]).issubset(train_u_set):
            raise TemporalPipelineError(f"Protocol B unexpected user in fold {k}")
        if not set(user_arr[c_train]).isdisjoint(set(user_arr[c_eval])):
            raise TemporalPipelineError(f"Protocol C user leakage in fold {k}")
        if not set(sig_arr[c_train]).isdisjoint(set(sig_arr[c_eval])):
            raise TemporalPipelineError(f"Protocol C signature leakage in fold {k}")

        folds.append(
            CrossedFoldSplit(
                fold=k,
                train_users=tuple(sorted(train_u_set, key=lambda x: str(x))),
                val_users=tuple(sorted(val_u_set, key=lambda x: str(x))),
                train_signatures=tuple(sorted(train_s_set)),
                val_signatures=tuple(sorted(val_s_set)),
                protocol_a_train_idx=a_train,
                protocol_a_eval_idx=a_eval,
                protocol_b_train_idx=b_train,
                protocol_b_eval_idx=b_eval,
                protocol_c_train_idx=c_train,
                protocol_c_eval_idx=c_eval,
            )
        )

    return folds, duplicate_game_id_groups

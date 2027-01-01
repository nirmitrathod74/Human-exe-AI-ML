"""Separated CPC18 K_TRIALS and K_DISTINCT onboarding & few-shot protocols.

Strictly zero estimator fitting and zero leakage from repeated trials, reversed-option
duplicates, future trials, or unavailable feedback outcomes.

Key invariants:
    - `K_TRIALS`: K previous eligible chronological decisions (repeated games allowed).
    - `K_DISTINCT`: K previous genuinely distinct canonical (unordered A<->B) gamble
      definitions, using ONLY the FIRST eligible response of each selected gamble.
    - True first-ever cold-start (`ps == 0`), masked `K = 0` on subsequent paired targets,
      `K_TRIALS`, `K_DISTINCT`, and full-history personalization are NEVER merged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.features.cpc18_combined import (
    EXTENDED_DEDUP_138_SCHEMA_VERSION,
    build_cpc18_dedup_138_features,
)
from src.features.cpc18_temporal import (
    TemporalPipelineError,
    assign_chronology,
    build_gamble_signatures,
)

KProtocol = Literal["K_TRIALS", "K_DISTINCT"]
DEFAULT_K_VALUES: tuple[int, ...] = (0, 1, 3, 5, 10)
CPC18_GAMES_PER_USER_MAX = 30


def _swap_ab_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with A and B lottery definition columns swapped (leaves Amb/Corr intact)."""
    rev_df = df.copy()
    for a_col, b_col in (
        ("Ha", "Hb"),
        ("pHa", "pHb"),
        ("La", "Lb"),
        ("LotShapeA", "LotShapeB"),
        ("LotNumA", "LotNumB"),
    ):
        if a_col in df.columns and b_col in df.columns:
            rev_df[a_col] = df[b_col]
            rev_df[b_col] = df[a_col]
    return rev_df


def build_canonical_unordered_signature(df: pd.DataFrame) -> pd.Series:
    """Build split/dedup equivalence signature without altering `Amb==1` visibility semantics.

    Distinguishes "same gamble for split/dedup grouping" from "which displayed option
    was B for this prediction" (`build_gamble_signatures`).

    Rules:
        - When `Amb == 0` (symmetric probability visibility), forward and A<->B swapped
          definitions share `min(fwd, rev)` so mirror duplicates stay grouped for
          `K_DISTINCT` deduplication and split isolation.
        - When `Amb == 1` (asymmetric visibility: Option A probabilities are visible
          while Option B probabilities are hidden) or `Amb` is missing/non-zero, the
          forward orientation is preserved verbatim so asymmetric visibility is NEVER
          collapsed with a reversed gamble or an `Amb == 0` gamble.
        - Never use this key to pool or flip displayed-option-B choice labels or to
          join against ordered `CrossedFoldSplit.val_signatures`.
    """
    fwd = build_gamble_signatures(df).astype(str)
    if df.empty:
        return pd.Series([], index=df.index, dtype="object", name="canon_sig")

    rev = build_gamble_signatures(_swap_ab_columns(df)).astype(str)
    if "Amb" in df.columns:
        amb_num = pd.to_numeric(df["Amb"], errors="coerce")
        can_swap = (amb_num == 0).to_numpy(dtype=bool)
    else:
        can_swap = np.ones(len(df), dtype=bool)
    canon = np.where(
        can_swap & (rev.to_numpy() < fwd.to_numpy()), rev.to_numpy(), fwd.to_numpy()
    )
    return pd.Series(canon, index=df.index, name="canon_sig")


def select_protocol_c_targets_and_history(
    ordered_df: pd.DataFrame,
    fold: Any,
    *,
    ordered_sigs: np.ndarray,
    user_idx_map: dict[int, np.ndarray],
    pg: np.ndarray,
    ps: np.ndarray,
    allow_duplicate_ordered_sig: bool = True,
) -> tuple[list[tuple[int, int, np.ndarray]], dict[str, Any]]:
    """Select exact Protocol C evaluation targets and strictly-prior history indices.

    Uses **ordered**, orientation-preserving `ordered_sigs` (matching
    `CrossedFoldSplit.val_signatures`) and enforces:
        - Disjoint train vs val users and disjoint train vs val ordered signatures.
        - Exact target set equality with `fold.protocol_c_eval_idx[(pg == 0) & (ps > 0)]`
          (zero missing, zero extra, zero duplicate row indices).
        - Strict official chronology: every history row index is strictly earlier
          than its target AND precedes it in `chrono_step` (when present) or
          `(Order, Trial)`.
    """
    tr_u_set = {int(u) for u in fold.train_users}
    val_u_set = {int(u) for u in fold.val_users}
    if not tr_u_set.isdisjoint(val_u_set):
        raise TemporalPipelineError(f"Protocol C user leakage in fold {fold.fold}")
    tr_s_set = set(fold.train_signatures)
    val_s_set = set(fold.val_signatures)
    if not tr_s_set.isdisjoint(val_s_set):
        raise TemporalPipelineError(f"Protocol C signature leakage in fold {fold.fold}")

    if len(ordered_sigs) != len(ordered_df):
        raise TemporalPipelineError(
            "ordered_sigs length does not match ordered_df length."
        )
    if not ordered_df.index.is_unique or not np.array_equal(
        ordered_df.index.to_numpy(), np.arange(len(ordered_df))
    ):
        raise TemporalPipelineError(
            "ordered_df must have a contiguous unique RangeIndex (0..N-1)."
        )

    has_step = "chrono_step" in ordered_df.columns
    has_ot = "Order" in ordered_df.columns and "Trial" in ordered_df.columns
    steps = ordered_df["chrono_step"].to_numpy() if has_step else None
    orders = ordered_df["Order"].to_numpy() if has_ot else None
    trials = ordered_df["Trial"].to_numpy() if has_ot else None
    subj_arr = ordered_df["SubjID"].to_numpy(dtype=np.int64)

    eval_idx = np.asarray(fold.protocol_c_eval_idx, dtype=np.int64)
    eligible_idx = eval_idx[(pg[eval_idx] == 0) & (ps[eval_idx] > 0)]
    eligible_set = {int(r) for r in eligible_idx}
    if len(eligible_set) != len(eligible_idx):
        raise TemporalPipelineError(
            f"Duplicate row indices in fold {fold.fold} protocol_c_eval_idx."
        )

    records: list[tuple[int, int, np.ndarray]] = []
    matched_list: list[int] = []
    ambiguous_ord_per_user = 0
    history_refs = 0
    chrono_violations = 0

    for vu in sorted(val_u_set):
        idx_u = np.asarray(user_idx_map[vu], dtype=np.int64)
        in_vs = np.array([ordered_sigs[r] in val_s_set for r in idx_u], dtype=bool)
        tgts = idx_u[in_vs & (pg[idx_u] == 0) & (ps[idx_u] > 0)]
        if len(tgts) == 0:
            continue

        # Track colliding ordered signatures per participant (e.g., CPC18 GameID pairs [12, 13] / [19, 20])
        tgt_sigs = [str(ordered_sigs[int(r)]) for r in tgts]
        n_dup_ord = len(tgt_sigs) - len(set(tgt_sigs))
        if n_dup_ord > 0:
            if not allow_duplicate_ordered_sig:
                raise TemporalPipelineError(
                    f"Duplicate ordered_sig target(s) for user {vu} in fold {fold.fold}: {n_dup_ord}"
                )
            ambiguous_ord_per_user += n_dup_ord

        for r in tgts:
            ri = int(r)
            if int(subj_arr[ri]) != vu:
                raise TemporalPipelineError(
                    f"Target row {ri} belongs to user {subj_arr[ri]}, expected {vu}."
                )
            # Strictly prior positions within this participant's chronological slice
            hist = idx_u[idx_u < ri]
            if len(hist) > 0:
                if not bool((subj_arr[hist] == vu).all()):
                    raise TemporalPipelineError(
                        f"Cross-user history leakage detected for target row {ri}."
                    )
                if steps is not None:
                    bad = steps[hist] >= steps[ri]
                    chrono_violations += int(bad.sum())
                elif orders is not None and trials is not None:
                    bad = (orders[hist] > orders[ri]) | (
                        (orders[hist] == orders[ri]) & (trials[hist] >= trials[ri])
                    )
                    chrono_violations += int(bad.sum())
                if chrono_violations > 0:
                    raise TemporalPipelineError(
                        f"Future/self history row detected for target row {ri} in fold {fold.fold}."
                    )
            history_refs += len(hist)
            matched_list.append(ri)
            records.append((vu, ri, hist))

    if len(matched_list) != len(set(matched_list)):
        raise TemporalPipelineError(
            f"Duplicate matched target rows in fold {fold.fold}."
        )
    matched_set = set(matched_list)
    missing = len(eligible_set - matched_set)
    extra = len(matched_set - eligible_set)
    if missing > 0 or extra > 0:
        raise TemporalPipelineError(
            f"Protocol C target mismatch in fold {fold.fold}: "
            f"eligible={len(eligible_set)}, matched={len(matched_set)}, "
            f"missing={missing}, extra={extra}."
        )

    audit = {
        "fold": int(fold.fold),
        "eligible_targets": len(eligible_set),
        "matched_targets": len(matched_set),
        "missing_targets": missing,
        "extra_targets": extra,
        "duplicate_target_rows": len(matched_list) - len(matched_set),
        "ambiguous_ordered_sig_per_user": ambiguous_ord_per_user,
        "unique_users": len({vu for vu, _, _ in records}),
        "history_refs": history_refs,
        "chrono_violations": chrono_violations,
    }
    return records, audit


def compute_k_protocol_summary(
    raw_df: pd.DataFrame,
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    max_games_per_user: int = CPC18_GAMES_PER_USER_MAX,
) -> dict[str, Any]:
    """Compute separated `K_TRIALS` and `K_DISTINCT` eligibility tables & exclusion audits."""
    ordered = assign_chronology(raw_df).reset_index(drop=True)
    ordered["canon_sig"] = build_canonical_unordered_signature(ordered)
    ordered["prior_trials"] = (
        ordered.groupby("SubjID", sort=False).cumcount().astype(np.int32)
    )
    ordered["is_first_game_id"] = ~ordered.duplicated(
        subset=["SubjID", "GameID"], keep="first"
    )
    ordered["is_first_canon"] = ~ordered.duplicated(
        subset=["SubjID", "canon_sig"], keep="first"
    )
    cum_dc = (
        ordered.groupby("SubjID", sort=False)["is_first_canon"]
        .cumsum()
        .astype(np.int32)
    )
    ordered["prior_distinct_canon"] = (
        cum_dc - ordered["is_first_canon"].astype(np.int32)
    ).astype(np.int32)

    n_users = int(ordered["SubjID"].nunique())
    eq_or_rev_dups = int(
        (ordered["is_first_game_id"] & ~ordered["is_first_canon"]).sum()
    )
    first_c = ordered["is_first_canon"].to_numpy(dtype=bool)
    p_tr = ordered["prior_trials"].to_numpy(dtype=np.int32)
    p_dc = ordered["prior_distinct_canon"].to_numpy(dtype=np.int32)
    u_arr = ordered["SubjID"].to_numpy()
    cs_arr = ordered["canon_sig"].to_numpy()

    def _stats(mask: np.ndarray, avail: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {
                "eligible_targets": 0,
                "eligible_users": 0,
                "eligible_canon_gambles": 0,
                "avail_min": None,
                "avail_median": None,
                "avail_max": None,
            }
        av = avail[mask]
        return {
            "eligible_targets": cnt,
            "eligible_users": len(np.unique(u_arr[mask])),
            "eligible_canon_gambles": len(np.unique(cs_arr[mask])),
            "avail_min": int(av.min()),
            "avail_median": float(np.median(av)),
            "avail_max": int(av.max()),
        }

    k_max = max(int(k) for k in k_values)
    k_trials_table = {}
    k_distinct_table = {}
    for k in k_values:
        ki = int(k)
        k_trials_table[str(ki)] = {
            "exact": _stats(first_c & (p_tr == ki), p_tr),
            "at_least": _stats(first_c & (p_tr >= ki), p_tr),
        }
        k_distinct_table[str(ki)] = {
            "exact": _stats(first_c & (p_dc == ki), p_dc),
            "at_least": _stats(first_c & (p_dc >= ki), p_dc),
        }

    common_k_distinct = first_c & (p_dc >= k_max)
    common_k_trials_first = first_c & (p_tr >= k_max)
    theoretical_max = n_users * max(0, max_games_per_user - k_max)
    actual_common_dc = int(common_k_distinct.sum())
    if actual_common_dc > theoretical_max:
        raise TemporalPipelineError(
            f"K_DISTINCT paired count {actual_common_dc} exceeds theoretical max "
            f"{n_users} * ({max_games_per_user} - {k_max}) = {theoretical_max}."
        )

    return {
        "total_rows": len(ordered),
        "total_users": n_users,
        "unique_game_ids": int(ordered["GameID"].nunique()),
        "unique_canonical_gambles": int(ordered["canon_sig"].nunique()),
        "equivalent_or_reversed_first_game_exclusions": eq_or_rev_dups,
        "true_cold_start_targets": int((first_c & (p_dc == 0)).sum()),
        "K_TRIALS": {
            "table": k_trials_table,
            "common_paired_targets_first_canon": int(common_k_trials_first.sum()),
            "common_paired_targets_all_trials": int((p_tr >= k_max).sum()),
            "exclusions": {
                "repeat_canon_exposure": int((~first_c).sum()),
                "insufficient_prior_trials": int((first_c & (p_tr < k_max)).sum()),
            },
        },
        "K_DISTINCT": {
            "table": k_distinct_table,
            "common_paired_targets": actual_common_dc,
            "theoretical_max_bound": theoretical_max,
            "within_theoretical_bound": actual_common_dc <= theoretical_max,
            "exclusions": {
                "repeat_canon_exposure": int((~first_c).sum()),
                "equivalent_or_reversed_first_game": eq_or_rev_dups,
                "insufficient_distinct_prior_gambles": int(
                    (first_c & (p_dc < k_max)).sum()
                ),
            },
        },
    }


def select_k_distinct_evidence(
    user_events_df: pd.DataFrame,
    target_row_df: pd.DataFrame,
    *,
    k_budget: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select ONLY the FIRST eligible response from each of K distinct prior canonical gambles.

    Strictly rejects:
        - Target gamble itself, equivalent definitions, and reversed-option duplicates.
        - Repeated responses of any already-selected gamble (cannot fill K with repeats!).
        - Future trials (`chrono_step >= target` when present, or rows after target).
        - Non-first exposures inside the onboarding set.
    """
    if k_budget < 0:
        raise TemporalPipelineError(f"k_budget must be >= 0, got {k_budget}")
    if len(target_row_df) != 1:
        raise TemporalPipelineError("target_row_df must contain exactly 1 row.")

    audit = {
        "scanned": len(user_events_df),
        "selected": 0,
        "excluded_target_or_equivalent_or_reversed": 0,
        "excluded_repeated_evidence_gamble": 0,
        "excluded_other_user": 0,
        "excluded_future_or_self": 0,
    }
    if k_budget == 0 or user_events_df.empty:
        return user_events_df.iloc[0:0].copy(), audit

    tgt_u = target_row_df["SubjID"].iloc[0]
    tgt_canon = str(build_canonical_unordered_signature(target_row_df).iloc[0])
    ordered = assign_chronology(user_events_df).reset_index(drop=True)
    ordered["_canon_sig"] = build_canonical_unordered_signature(ordered).to_numpy()
    has_step = (
        "chrono_step" in ordered.columns and "chrono_step" in target_row_df.columns
    )
    tgt_step = float(target_row_df["chrono_step"].iloc[0]) if has_step else None
    tgt_ord = (
        int(target_row_df["Order"].iloc[0])
        if "Order" in target_row_df.columns
        else None
    )
    tgt_tri = (
        int(target_row_df["Trial"].iloc[0])
        if "Trial" in target_row_df.columns
        else None
    )

    seen_canons: set[str] = set()
    kept_indices: list[int] = []
    # Walk chronologically keeping ONLY the FIRST eligible exposure of each distinct canonical gamble
    for idx, row in ordered.iterrows():
        if row["SubjID"] != tgt_u:
            audit["excluded_other_user"] += 1
            continue
        if has_step and tgt_step is not None and float(row["chrono_step"]) >= tgt_step:
            audit["excluded_future_or_self"] += 1
            continue
        if (
            not has_step
            and tgt_ord is not None
            and tgt_tri is not None
            and (int(row["Order"]), int(row["Trial"])) >= (tgt_ord, tgt_tri)
        ):
            audit["excluded_future_or_self"] += 1
            continue
        cs = str(row["_canon_sig"])
        if cs == tgt_canon:
            audit["excluded_target_or_equivalent_or_reversed"] += 1
            continue
        if cs in seen_canons:
            audit["excluded_repeated_evidence_gamble"] += 1
            continue
        seen_canons.add(cs)
        kept_indices.append(int(idx))
    # For exact-K distinct onboarding, take the K most recent eligible distinct first-exposures
    selected_indices = kept_indices[-int(k_budget) :]
    audit["selected"] = len(selected_indices)
    out = ordered.iloc[selected_indices].drop(columns=["_canon_sig"]).copy()
    return out.reset_index(drop=True), audit


def build_k_distinct_feature_row(
    user_events_df: pd.DataFrame,
    target_row_df: pd.DataFrame,
    *,
    k_budget: int,
    require_exact_k: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build 138-feature row for `target_row_df` strictly from K distinct first-exposure events.

    Prevents any indirect leakage from repeated-game accumulated feedback or unselected trials.
    """
    selected_df, audit = select_k_distinct_evidence(
        user_events_df, target_row_df, k_budget=k_budget
    )
    if require_exact_k and audit["selected"] != int(k_budget):
        raise TemporalPipelineError(
            f"Insufficient distinct prior canonical gambles: required exact K={k_budget}, "
            f"available={audit['selected']}."
        )
    if selected_df.empty:
        subset = target_row_df.copy().reset_index(drop=True)
    else:
        subset = pd.concat([selected_df, target_row_df], ignore_index=True)
    # Strip any unavailable feedback outcomes before computing temporal features
    if "Feedback" in subset.columns:
        fb0 = subset["Feedback"] == 0
        for col in ("Payoff", "Forgone"):
            if col in subset.columns and fb0.any():
                subset.loc[fb0, col] = np.nan
    res = build_cpc18_dedup_138_features(subset)
    assert res.schema_version == EXTENDED_DEDUP_138_SCHEMA_VERSION
    return res.features.iloc[[-1]].reset_index(drop=True), audit

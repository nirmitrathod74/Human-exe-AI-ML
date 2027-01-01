"""Combined CPC18 feature builder supporting CONTEXT_ONLY, HISTORY_ONLY, CONTEXT_PLUS_HISTORY.

Combines:
    A. Participant-visible decision context (`cpc18_context.py`, 41 features)
    B. Shifted temporal & behavioural history (`cpc18_temporal.py`, 48 features)
    C. Explicit cold-start / prior-observation presence indicators (`4` flags) so
       zero historical observations are NEVER confused with an observed 0.0 value.

Strictly enforces:
    - Condition-aware chronology (`ByProb` vs `ByFB`).
    - Participant and game boundaries.
    - No current-label, future-trial, or hidden-feedback leakage.
    - Zero forbidden current-trial columns (`B, Button, Payoff, Forgone, RT, Apay, Bpay`)
      and zero identifiers (`SubjID, GameID, Set`) in the predictive matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.features.cpc18_context import (
    build_cpc18_context_features,
)
from src.features.cpc18_temporal import (
    FORBIDDEN_CURRENT_TRIAL_COLS,
    HISTORY_WINDOWS,
    IDENTIFIER_COLS,
    TemporalPipelineError,
    assign_chronology,
    build_cpc18_temporal_features,
)

COMBINED_SCHEMA_VERSION = "cpc18_combined_v1.0.0"
TEMPORAL_IMPL_VERSION = "cpc18_temporal_v2.0.0_reindexed"
CHRONOLOGY_RULES_VERSION = "cpc18_chrono_v1.0.0_byprob_byfb"
MISSINGNESS_HANDLING_VERSION = "cpc18_missing_v1.0.0_structural_nan"
FEATURE_CACHE_VERSION = "v2"
FeatureMode = Literal["CONTEXT_ONLY", "HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"]
VALID_FEATURE_MODES: tuple[FeatureMode, ...] = (
    "CONTEXT_ONLY",
    "HISTORY_ONLY",
    "CONTEXT_PLUS_HISTORY",
)

COLD_START_INDICATOR_COLUMNS: tuple[str, ...] = (
    "has_prior_game_obs",
    "has_prior_subj_obs",
    "has_prior_game_feedback",
    "has_prior_subj_feedback",
)


def compute_semantic_feature_identity(
    *,
    feature_columns: Sequence[str],
    dataset_sha256: str,
    partition_manifest_sha256: str,
    windows: Sequence[int] = HISTORY_WINDOWS,
    alpha: float = 1.0,
    beta: float = 1.0,
    schema_version: str = COMBINED_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build deterministic semantic cache fingerprint so corrupted V1 caches are never reused."""
    import hashlib
    import json

    payload = {
        "cache_version": FEATURE_CACHE_VERSION,
        "schema_version": schema_version,
        "temporal_impl_version": TEMPORAL_IMPL_VERSION,
        "chronology_rules_version": CHRONOLOGY_RULES_VERSION,
        "missingness_handling_version": MISSINGNESS_HANDLING_VERSION,
        "ordered_feature_columns": list(feature_columns),
        "n_features": len(feature_columns),
        "history_windows": [int(w) for w in windows],
        "beta_prior": {"alpha": float(alpha), "beta": float(beta)},
        "dataset_sha256": str(dataset_sha256),
        "partition_manifest_sha256": str(partition_manifest_sha256),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"semantic_fingerprint": digest, **payload}


def validate_cache_compatibility(
    cache_meta: dict[str, Any] | None,
    expected_identity: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Strictly verify cached feature metadata against expected semantic identity."""
    if not isinstance(cache_meta, dict):
        return False, ["Cache metadata is missing or invalid."]
    reasons: list[str] = []
    for key in (
        "semantic_fingerprint",
        "temporal_impl_version",
        "schema_version",
        "chronology_rules_version",
        "missingness_handling_version",
        "dataset_sha256",
        "partition_manifest_sha256",
    ):
        if key not in cache_meta:
            reasons.append(f"Missing required cache metadata field: {key}")
        elif cache_meta[key] != expected_identity.get(key):
            reasons.append(
                f"Incompatible cache {key}: found {cache_meta[key]!r}, expected {expected_identity.get(key)!r}"
            )
    if cache_meta.get("ordered_feature_columns") != expected_identity.get(
        "ordered_feature_columns"
    ):
        reasons.append("Ordered feature definitions do not match expected schema.")
    if cache_meta.get("history_windows") != expected_identity.get("history_windows"):
        reasons.append("History window configuration mismatch.")
    if cache_meta.get("beta_prior") != expected_identity.get("beta_prior"):
        reasons.append("Smoothing prior configuration mismatch.")
    return (len(reasons) == 0), reasons


@dataclass
class CPC18CombinedResult:
    mode: FeatureMode
    schema_version: str
    features: pd.DataFrame
    audit_metadata: pd.DataFrame
    feature_columns: list[str]
    context_columns: list[str]
    history_columns: list[str]
    cold_start_columns: list[str]


def build_cpc18_combined_features(
    df: pd.DataFrame,
    mode: FeatureMode = "CONTEXT_PLUS_HISTORY",
    windows: Sequence[int] = HISTORY_WINDOWS,
) -> CPC18CombinedResult:
    """Build combined CPC18 feature matrix for a given ablation mode."""
    if mode not in VALID_FEATURE_MODES:
        raise TemporalPipelineError(
            f"Invalid feature mode {mode!r}; expected one of {VALID_FEATURE_MODES}"
        )

    # Single canonical condition-aware chronological ordering shared across context & history
    ordered = assign_chronology(df)

    context_df = pd.DataFrame(index=ordered.index)
    history_df = pd.DataFrame(index=ordered.index)
    cold_df = pd.DataFrame(index=ordered.index)
    audit_df: pd.DataFrame

    if mode in ("CONTEXT_ONLY", "CONTEXT_PLUS_HISTORY"):
        context_df = build_cpc18_context_features(ordered).reset_index(drop=True)

    if mode in ("HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"):
        temp_res = build_cpc18_temporal_features(
            ordered, windows=windows, include_predecision_context=False
        )
        history_df = temp_res.features.reset_index(drop=True)
        audit_df = temp_res.audit_metadata.reset_index(drop=True)

        # Explicit presence indicators distinguishing "no prior observations" from "observed 0.0"
        cold_df = pd.DataFrame(
            {
                "has_prior_game_obs": (
                    history_df["prior_trial_count_game"] > 0.0
                ).astype(np.float64),
                "has_prior_subj_obs": (
                    history_df["prior_trial_count_subj"] > 0.0
                ).astype(np.float64),
                "has_prior_game_feedback": history_df["hist_displayed_payoff_mean_game"]
                .notna()
                .astype(np.float64),
                "has_prior_subj_feedback": history_df["hist_displayed_payoff_mean_subj"]
                .notna()
                .astype(np.float64),
            }
        )
    else:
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
        audit_df = ordered[audit_cols].reset_index(drop=True)

    parts: list[pd.DataFrame] = []
    if mode in ("CONTEXT_ONLY", "CONTEXT_PLUS_HISTORY"):
        parts.append(context_df)
    if mode in ("HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"):
        parts.append(history_df)
        parts.append(cold_df)

    combined = pd.concat(parts, axis=1)

    leaked = set(combined.columns) & (
        set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)
    )
    if leaked:
        raise TemporalPipelineError(
            f"Forbidden column(s) leaked into combined matrix: {sorted(leaked)}"
        )

    return CPC18CombinedResult(
        mode=mode,
        schema_version=COMBINED_SCHEMA_VERSION,
        features=combined,
        audit_metadata=audit_df,
        feature_columns=list(combined.columns),
        context_columns=list(context_df.columns),
        history_columns=list(history_df.columns),
        cold_start_columns=list(cold_df.columns),
    )


# ---------------------------------------------------------------------------
# Phase 01.5.0.3A.2 — Experimental DEDUP_106 + BEH_ECON_32 = 138 Schema
# (Preserves V1/V2/110 schemas completely untouched!)
# ---------------------------------------------------------------------------

CPC18_DUP_PAIRS_IN_EXTENDED_110: tuple[tuple[str, str], ...] = (
    ("amb", "b_probs_hidden"),
    ("ctx_block", "experimental_block"),
    ("ctx_feedback", "feedback_available"),
    ("hist_displayed_payoff_mean_game", "roll20_displayed_payoff_mean_game"),
)
CPC18_DROPPED_DUP_COLS_106: tuple[str, ...] = tuple(
    pair[1] for pair in CPC18_DUP_PAIRS_IN_EXTENDED_110
)
EXTENDED_DEDUP_138_SCHEMA_VERSION = "cpc18_combined_v3_dedup_138"


def build_cpc18_dedup_138_features(df: pd.DataFrame) -> CPC18CombinedResult:
    """Build exact 138-feature schema (`EXTENDED_DEDUP_106 + BEH_ECON_32`).

    Guarantees:
        - Drops only the 4 verified mathematically redundant columns from EXTENDED_110:
            1. `b_probs_hidden` == `amb`
            2. `experimental_block` == `ctx_block`
            3. `feedback_available` == `ctx_feedback`
            4. `roll20_displayed_payoff_mean_game` == `hist_displayed_payoff_mean_game`
               (since CPC18 has <= 20 feedback trials per game!)
        - Preserves structural missing `RT` untouched (excluded as predictor).
        - Deterministic feature ordering + SHA-256 schema fingerprint.
        - Original 93/110 V1/V2 schemas remain untouched.
    """
    from src.features.cpc18_behavioral import compute_cpc18_extended_features
    from src.features.cpc18_behavioral_econ import build_cpc18_beh_econ_features

    ordered = assign_chronology(df).reset_index(drop=True)
    comb = build_cpc18_combined_features(ordered, mode="CONTEXT_PLUS_HISTORY")
    ctx_df = comb.features[comb.context_columns].reset_index(drop=True)
    beh_ext = compute_cpc18_extended_features(ordered, ctx_df).reset_index(drop=True)
    beh_econ = build_cpc18_beh_econ_features(ordered).reset_index(drop=True)

    full_110 = pd.concat([comb.features.reset_index(drop=True), beh_ext], axis=1)
    keep_106 = [c for c in full_110.columns if c not in CPC18_DROPPED_DUP_COLS_106]
    if len(keep_106) != 106:
        raise TemporalPipelineError(
            f"Expected 106 deduped features, got {len(keep_106)}"
        )
    combined_138 = pd.concat([full_110[keep_106], beh_econ], axis=1)
    if combined_138.shape[1] != 138:
        raise TemporalPipelineError(
            f"Expected 138 features, got {combined_138.shape[1]}"
        )

    leaked = set(combined_138.columns) & (
        set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)
    )
    if leaked:
        raise TemporalPipelineError(
            f"Forbidden column(s) leaked into 138-feature matrix: {sorted(leaked)}"
        )

    return CPC18CombinedResult(
        mode="CONTEXT_PLUS_HISTORY",
        schema_version=EXTENDED_DEDUP_138_SCHEMA_VERSION,
        features=combined_138,
        audit_metadata=comb.audit_metadata.reset_index(drop=True),
        feature_columns=list(combined_138.columns),
        context_columns=list(comb.context_columns),
        history_columns=list(comb.history_columns),
        cold_start_columns=list(comb.cold_start_columns),
    )


def build_k_budget_features_from_scratch(
    user_events_df: pd.DataFrame,
    target_row_df: pd.DataFrame,
    *,
    k_budget: int,
) -> pd.DataFrame:
    """Recompute 138 features for a single target row using strictly <= K earlier events.

    Prevents any leakage from excluded historical evidence, cached aggregates, rolling
    windows, or future trials. For `k_budget == 0`, builds target row with zero history.
    """
    if k_budget < 0:
        raise TemporalPipelineError(f"k_budget must be >= 0, got {k_budget}")
    if len(target_row_df) != 1:
        raise TemporalPipelineError("target_row_df must contain exactly 1 row.")
    if k_budget == 0 or user_events_df.empty:
        subset = target_row_df.copy().reset_index(drop=True)
    else:
        hist = assign_chronology(user_events_df).tail(int(k_budget))
        subset = pd.concat([hist, target_row_df], ignore_index=True)
    res = build_cpc18_dedup_138_features(subset)
    return res.features.iloc[[-1]].reset_index(drop=True)
